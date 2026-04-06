"""
dashboard.py
============
Streamlit interactive dashboard.

Run order:
  1. python eda_llm_questions.py        → creates processed_questions.csv
  2. python semantic_validation.py      → creates enriched CSV + semantic CSVs
  3. streamlit run dashboard.py         → opens http://localhost:8501

The dashboard works after step 1 alone.
Tabs "Semantic" and "Validation" activate automatically once step 2 is done.
"""

import os, re, string, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st

# ── PAGE CONFIG ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="LLM Questions — EDA Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

OUTPUT_DIR   = "eda_outputs"
PALETTE      = {"data": "#4C72B0", "prompt1": "#DD8452", "prompt2": "#55A868"}
SOURCE_ORDER = ["data", "prompt1", "prompt2"]

try:
    from nltk.corpus import stopwords as nltk_sw
    STOPWORDS = set(nltk_sw.words("english"))
except Exception:
    STOPWORDS = set(
        "i me my we our you your he him his she her it its they them "
        "their what which who this that these those am is are was were be "
        "been being have has had do does did a an the and but if or because "
        "as while of at by for with about between into through during before "
        "after above below to from up down in out on off over under again "
        "then once here there when where why how all both each few more most "
        "other some such no nor not only same so than too very can will just "
        "don should now".split()
    )

def tokenise(text):
    return text.lower().translate(str.maketrans("", "", string.punctuation)).split()

def remove_stopwords(tokens):
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


# ── DATA LOADING ──────────────────────────────────────────────────────────────
@st.cache_data
def load_base():
    path = os.path.join(OUTPUT_DIR, "processed_questions.csv")
    return pd.read_csv(path) if os.path.exists(path) else None

@st.cache_data
def load_enriched():
    path = os.path.join(OUTPUT_DIR, "processed_questions_enriched.csv")
    return pd.read_csv(path) if os.path.exists(path) else None

@st.cache_data
def load_pairs():
    path = os.path.join(OUTPUT_DIR, "semantic_similarity_pairs.csv")
    return pd.read_csv(path) if os.path.exists(path) else None

@st.cache_data
def load_validation():
    path = os.path.join(OUTPUT_DIR, "validation_results.csv")
    return pd.read_csv(path) if os.path.exists(path) else None

@st.cache_data
def load_wrong():
    path = os.path.join(OUTPUT_DIR, "validation_wrong_answers.csv")
    return pd.read_csv(path) if os.path.exists(path) else None

@st.cache_data
def compute_nlp(df_hashable):
    try:
        # Convert hashable structure back to DataFrame
        df = pd.DataFrame(df_hashable)
    except (ValueError, TypeError, AttributeError):
        return {
            "top_unigrams": [],
            "top_bigrams": [],
            "top_trigrams": [],
        }
    
    if df.empty or "llm_question" not in df.columns:
        return {
            "top_unigrams": [],
            "top_bigrams": [],
            "top_trigrams": [],
        }
        
    all_clean, bigrams, trigrams = [], [], []
    for text in df["llm_question"]:
        clean = remove_stopwords(tokenise(str(text)))
        all_clean.extend(clean)
        bigrams.extend([tuple(clean[i:i+2]) for i in range(len(clean)-1)])
        trigrams.extend([tuple(clean[i:i+3]) for i in range(len(clean)-2)])
    return {
        "top_unigrams": Counter(all_clean).most_common(20),
        "top_bigrams":  Counter(bigrams).most_common(15),
        "top_trigrams": Counter(trigrams).most_common(15),
    }

@st.cache_data
def compute_tfidf_sim(df_json):
    try:
        from io import StringIO
        df = pd.read_json(StringIO(df_json), orient="split")
    except (ValueError, TypeError, AttributeError):
        return np.zeros((0, 0))
    
    # Handle empty DataFrame or missing column
    if df.empty or "llm_question" not in df.columns:
        return np.zeros((0, 0))
    
    texts = df["llm_question"].fillna("").astype(str)
    # If no valid text content
    if texts.str.strip().eq("").all():
        return np.zeros((len(df), len(df)))
        
    matrix = TfidfVectorizer(stop_words="english", max_features=5000,
                              ngram_range=(1,2)).fit_transform(texts)
    sim = cosine_similarity(matrix)
    np.fill_diagonal(sim, 0)
    return sim


# ── CHECK BASE FILE ───────────────────────────────────────────────────────────
df_raw = load_base()
if df_raw is None:
    st.error(
        "**`eda_outputs/processed_questions.csv` not found.**\n\n"
        "Run `eda_llm_questions.py` first, then relaunch this dashboard."
    )
    st.stop()

# enriched file (optional — needed for semantic + validation tabs)
df_enriched  = load_enriched()
df_pairs     = load_pairs()
df_val       = load_validation()
df_wrong     = load_wrong()
has_semantic = df_enriched is not None and "semantic_max_sim" in df_enriched.columns
has_val      = df_val is not None and "is_correct" in df_val.columns


# ── SIDEBAR ───────────────────────────────────────────────────────────────────
st.sidebar.title("Filters")

sources   = st.sidebar.multiselect("Source",       sorted(df_raw["source"].unique()),       default=sorted(df_raw["source"].unique()))
topics    = st.sidebar.multiselect("Topic",         sorted(df_raw["topic"].unique()),         default=sorted(df_raw["topic"].unique()))
templates = st.sidebar.multiselect("Template type", sorted(df_raw["template_type"].unique()), default=sorted(df_raw["template_type"].unique()))
formats   = st.sidebar.multiselect("Answer format", sorted(df_raw["answer_format"].unique()), default=sorted(df_raw["answer_format"].unique()))

wc_min = int(df_raw["word_count"].min())
wc_max = int(df_raw["word_count"].max())
wc_range = st.sidebar.slider("Word count", wc_min, wc_max, (wc_min, wc_max))

df = df_raw[
    df_raw["source"].isin(sources) &
    df_raw["topic"].isin(topics) &
    df_raw["template_type"].isin(templates) &
    df_raw["answer_format"].isin(formats) &
    df_raw["word_count"].between(wc_range[0], wc_range[1])
].copy().reset_index(drop=True)

st.sidebar.markdown("---")
st.sidebar.metric("Filtered",  len(df))
st.sidebar.metric("Total",     len(df_raw))

if has_semantic:
    st.sidebar.success("Semantic analysis: ready")
else:
    st.sidebar.warning("Semantic analysis: run semantic_validation.py")

if has_val:
    st.sidebar.success("Validation: ready")
else:
    st.sidebar.warning("Validation: run semantic_validation.py")

if df.empty:
    st.warning("No data matches current filters.")
    st.stop()


# ── HEADER ────────────────────────────────────────────────────────────────────
st.title("📊 LLM Questions — EDA Dashboard")
st.caption("All charts update live when sidebar filters change.")

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Questions",        len(df))
c2.metric("Avg word count",   f"{df['word_count'].mean():.1f}")
c3.metric("Templates",        df["template_type"].nunique())
c4.metric("Topics",           df["topic"].nunique())
near = int(df["is_near_duplicate"].sum()) if "is_near_duplicate" in df.columns else "—"
c5.metric("TF-IDF near-dups", near)

st.markdown("---")


# ── TABS ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "📈 Distributions",
    "🏷️ Categories",
    "📝 NLP & N-Grams",
    "🔁 TF-IDF Similarity",
    "🧠 Semantic Analysis",
    "✅ Validation",
    "🔍 Data Explorer",
])


# ════════════════════════════════════════════════════════════════════════════
# TAB 1 — DISTRIBUTIONS
# ════════════════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Word count distribution")
    col1, col2 = st.columns(2)

    with col1:
        fig = px.histogram(df, x="word_count", color="source",
                           color_discrete_map=PALETTE, barmode="overlay",
                           opacity=0.75, nbins=40,
                           labels={"word_count":"Word count"},
                           title="Histogram by source")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig2 = go.Figure()
        for src in SOURCE_ORDER:
            sub = df[df["source"]==src]["word_count"]
            if sub.empty: continue
            fig2.add_trace(go.Violin(
                x=[src]*len(sub), y=sub, name=src,
                fillcolor=PALETTE[src], opacity=0.7,
                line_color=PALETTE[src], box_visible=True, meanline_visible=True,
            ))
        fig2.update_layout(title="Violin by source", violinmode="group",
                           xaxis_title="Source", yaxis_title="Word count")
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Text feature boxplots")
    feat_options = [c for c in ["word_count","char_count","sentence_count","avg_word_length"] if c in df.columns]
    feat_sel = st.selectbox("Feature", feat_options)
    fig3 = px.box(df, x="source", y=feat_sel, color="source",
                  color_discrete_map=PALETTE, points="outliers",
                  category_orders={"source": SOURCE_ORDER},
                  notched=True, title=f"{feat_sel.replace('_',' ').title()} by source")
    st.plotly_chart(fig3, use_container_width=True)

    st.subheader("Answer format distribution")
    vc = df["answer_format"].value_counts().reset_index()
    vc.columns = ["answer_format","count"]
    fig4 = px.bar(vc, x="answer_format", y="count", text="count",
                  color="answer_format", title="Answer format counts")
    fig4.update_traces(textposition="outside")
    fig4.update_layout(showlegend=False, xaxis_tickangle=-45)
    st.plotly_chart(fig4, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB 2 — CATEGORIES
# ════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Template type by source")
    ct_tmpl = df.groupby(["source","template_type"]).size().reset_index(name="count")
    fig5 = px.bar(ct_tmpl, x="source", y="count", color="template_type",
                  barmode="stack", category_orders={"source": SOURCE_ORDER},
                  title="Template type distribution")
    st.plotly_chart(fig5, use_container_width=True)

    st.subheader("Topic by source")
    ct_topic = df.groupby(["topic","source"]).size().reset_index(name="count")
    fig6 = px.bar(ct_topic, x="count", y="topic", color="source",
                  color_discrete_map=PALETTE, barmode="group", orientation="h",
                  title="Topic distribution", category_orders={"source": SOURCE_ORDER})
    st.plotly_chart(fig6, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("MCQ options count")
        mcq_df = df[df["answer_format"].str.contains("mcq|multiple|option", case=False, na=False)]
        if not mcq_df.empty and "options_count" in mcq_df.columns:
            fig7 = px.histogram(mcq_df, x="options_count", color="source",
                                color_discrete_map=PALETTE, barmode="overlay",
                                nbins=10, title="MCQ options count")
            st.plotly_chart(fig7, use_container_width=True)
        else:
            st.info("No MCQ questions in current filter.")

    with col2:
        st.subheader("Hint count distribution")
        if "hint_count" in df.columns:
            fig8 = px.histogram(df, x="hint_count", color="source",
                                color_discrete_map=PALETTE, barmode="overlay",
                                nbins=10, title="Hint count")
            st.plotly_chart(fig8, use_container_width=True)

    st.subheader("Top 20 correct answers")
    vc_ans = df["correct_answer"].value_counts().head(20).reset_index()
    vc_ans.columns = ["correct_answer","count"]
    fig9 = px.bar(vc_ans, x="count", y="correct_answer", orientation="h",
                  text="count", title="Most frequent correct answers")
    fig9.update_layout(yaxis=dict(autorange="reversed"))
    fig9.update_traces(textposition="outside")
    st.plotly_chart(fig9, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB 3 — NLP
# ════════════════════════════════════════════════════════════════════════════
with tab3:
    with st.spinner("Computing NLP stats..."):
        # Convert to hashable structure for st.cache_data
        nlp = compute_nlp(df.to_dict("list"))

    st.subheader("Type-token ratio (TTR) by source")
    ttr_rows = []
    for src in SOURCE_ORDER:
        sub_df = df[df["source"]==src]
        if sub_df.empty: continue
        toks = [t for text in sub_df["llm_question"]
                for t in remove_stopwords(tokenise(str(text)))]
        ttr_rows.append({"source": src,
                         "questions": len(sub_df),
                         "vocab size": len(set(toks)),
                         "TTR": round(len(set(toks))/max(1,len(toks)), 4)})
    st.dataframe(pd.DataFrame(ttr_rows), use_container_width=True, hide_index=True)

    st.subheader("Top N-Grams")
    ngram_choice = st.radio("N-gram type", ["Unigrams","Bigrams","Trigrams"], horizontal=True)
    key_map = {"Unigrams":"top_unigrams","Bigrams":"top_bigrams","Trigrams":"top_trigrams"}
    items   = nlp[key_map[ngram_choice]]
    labels  = [" ".join(k) if isinstance(k,tuple) else k for k,_ in items]
    counts  = [v for _,v in items]
    fig10 = px.bar(x=counts[::-1], y=labels[::-1], orientation="h",
                   text=counts[::-1],
                   title=f"Top {ngram_choice} (stopwords removed)",
                   labels={"x":"Frequency","y":""})
    fig10.update_traces(textposition="outside", marker_color="#4C72B0")
    fig10.update_layout(height=max(400, len(labels)*28))
    st.plotly_chart(fig10, use_container_width=True)

    st.subheader("Prompt comparison — violin plots")
    p_df = df[df["source"].isin(["prompt1","prompt2"])].copy()
    if not p_df.empty:
        feat_list = [c for c in ["word_count","char_count","avg_word_length","unique_word_ratio"] if c in p_df.columns]
        sel = st.multiselect("Features", feat_list, default=feat_list)
        if sel:
            ncols = 2
            nrows = -(-len(sel)//ncols)
            figV  = make_subplots(rows=nrows, cols=ncols,
                                  subplot_titles=[f.replace("_"," ").title() for f in sel])
            for i, feat in enumerate(sel):
                r, c = divmod(i, ncols)
                for src in ["prompt1","prompt2"]:
                    sub = p_df[p_df["source"]==src][feat]
                    figV.add_trace(go.Violin(
                        x=[src]*len(sub), y=sub, name=src,
                        fillcolor=PALETTE[src], opacity=0.7,
                        line_color=PALETTE[src],
                        box_visible=True, meanline_visible=True,
                        showlegend=(i==0),
                    ), row=r+1, col=c+1)
            figV.update_layout(violinmode="group", height=350*nrows)
            st.plotly_chart(figV, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB 4 — TF-IDF SIMILARITY
# ════════════════════════════════════════════════════════════════════════════
with tab4:
    threshold = st.slider("TF-IDF similarity threshold", 0.5, 1.0, 0.85, 0.01, key="tfidf_thresh")

    with st.spinner("Computing TF-IDF similarity matrix..."):
        sim_matrix = compute_tfidf_sim(df.to_json(orient="split"))

    srcs = [s for s in SOURCE_ORDER if s in df["source"].unique()]

    st.subheader("Mean cosine similarity heatmap (TF-IDF)")
    mat = {}
    src_positions = {s: np.where(df["source"].values == s)[0] for s in srcs}
    for s1 in srcs:
        mat[s1] = {}
        i1 = src_positions[s1]
        for s2 in srcs:
            if s1==s2:
                mat[s1][s2] = 1.0
            else:
                i2 = src_positions[s2]
                mat[s1][s2] = round(float(sim_matrix[np.ix_(i1,i2)].mean()), 3) if i1.size and i2.size else 0.0
    mat_df = pd.DataFrame(mat).loc[srcs, srcs]
    fig11 = px.imshow(mat_df, text_auto=True, color_continuous_scale="YlOrRd",
                      zmin=0, zmax=1, title="TF-IDF cosine similarity between sources")
    st.plotly_chart(fig11, use_container_width=True)

    st.subheader(f"Near-duplicate rate (threshold ≥ {threshold})")
    df_tmp = df.copy()
    if sim_matrix.size == 0:
        df_tmp["nd"] = False
    else:
        max_sim_row  = sim_matrix.max(axis=1)
        df_tmp["nd"] = max_sim_row[:len(df_tmp)] >= threshold
    rates = (df_tmp.groupby("source")["nd"].mean()*100).reindex(SOURCE_ORDER).dropna().reset_index()
    rates.columns = ["source","rate"]
    fig12 = px.bar(rates, x="source", y="rate", color="source",
                   color_discrete_map=PALETTE, text=rates["rate"].round(1),
                   title=f"Near-dup rate at threshold {threshold}",
                   labels={"rate":"% near-duplicate"})
    fig12.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    _ymax12 = rates["rate"].max() * 1.5 + 5 if not rates.empty else 10
    fig12.update_layout(showlegend=False, yaxis_range=[0, _ymax12])
    st.plotly_chart(fig12, use_container_width=True)

    st.subheader("Near-duplicate pairs")
    rows2, cols2 = np.where(sim_matrix >= threshold)
    pairs_live = [
        {"similarity": round(float(sim_matrix[i,j]),3),
         "source_a": df.iloc[i]["source"], "source_b": df.iloc[j]["source"],
         "question_a": str(df.iloc[i]["llm_question"])[:90]+"...",
         "question_b": str(df.iloc[j]["llm_question"])[:90]+"..."}
        for i,j in zip(rows2, cols2) if i < j
    ]
    if pairs_live:
        st.dataframe(pd.DataFrame(pairs_live).sort_values("similarity", ascending=False),
                     use_container_width=True, hide_index=True)
    else:
        st.info(f"No pairs found above threshold {threshold}.")


# ════════════════════════════════════════════════════════════════════════════
# TAB 5 — SEMANTIC ANALYSIS
# ════════════════════════════════════════════════════════════════════════════
with tab5:
    if not has_semantic:
        st.info(
            "**Semantic analysis not yet run.**\n\n"
            "Run `python semantic_validation.py` to generate sentence embeddings "
            "using `all-MiniLM-L6-v2`. This tab will activate automatically."
        )
    else:
        # apply same sidebar filters to enriched df
        df_sem = df_enriched[
            df_enriched["source"].isin(sources) &
            df_enriched["topic"].isin(topics) &
            df_enriched["template_type"].isin(templates) &
            df_enriched["answer_format"].isin(formats) &
            df_enriched["word_count"].between(wc_range[0], wc_range[1])
        ].copy().reset_index(drop=True)

        # ── metric cards ─────────────────────────────────────────────────
        sem_dups = int(df_sem["is_semantic_near_dup"].sum())
        sem_rate = round(df_sem["is_semantic_near_dup"].mean() * 100, 1)
        avg_sim  = round(df_sem["semantic_max_sim"].mean(), 3)

        m1, m2, m3 = st.columns(3)
        m1.metric("Semantic near-dups",       sem_dups)
        m2.metric("Near-dup rate (%)",         f"{sem_rate}%")
        m3.metric("Avg max similarity",        avg_sim)

        st.markdown("---")

        # ── heatmap ───────────────────────────────────────────────────────
        st.subheader("Similarity heatmap — sentence embeddings vs TF-IDF")
        col1, col2 = st.columns(2)

        with col1:
            if df_pairs is not None:
                srcs2 = [s for s in SOURCE_ORDER if s in df_sem["source"].unique()]
                mat2  = {}
                for s1 in srcs2:
                    mat2[s1] = {}
                    for s2 in srcs2:
                        if s1==s2:
                            mat2[s1][s2] = 1.0
                        else:
                            sub = df_pairs[
                                ((df_pairs["source_a"]==s1)&(df_pairs["source_b"]==s2)) |
                                ((df_pairs["source_a"]==s2)&(df_pairs["source_b"]==s1))
                            ]
                            mat2[s1][s2] = round(sub["similarity"].mean(), 3) if not sub.empty else 0.0
                mat2_df = pd.DataFrame(mat2).loc[srcs2, srcs2]
                fig_sem = px.imshow(mat2_df, text_auto=True, color_continuous_scale="YlOrRd",
                                    zmin=0, zmax=1, title="Semantic (embeddings)")
                st.plotly_chart(fig_sem, use_container_width=True)

        with col2:
            rates_sem = (df_sem.groupby("source")["is_semantic_near_dup"].mean()*100
                         ).reindex(SOURCE_ORDER).dropna().reset_index()
            rates_sem.columns = ["source","rate"]
            fig_rate = px.bar(rates_sem, x="source", y="rate", color="source",
                              color_discrete_map=PALETTE, text=rates_sem["rate"].round(1),
                              title="Semantic near-dup rate by source",
                              labels={"rate":"% near-duplicate"})
            fig_rate.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            _ymax_sem = rates_sem["rate"].max() * 1.5 + 5 if not rates_sem.empty else 10
            fig_rate.update_layout(showlegend=False,
                                   yaxis_range=[0, _ymax_sem])
            st.plotly_chart(fig_rate, use_container_width=True)

        # ── max similarity distribution ───────────────────────────────────
        st.subheader("Max semantic similarity distribution per question")
        fig_dist = px.histogram(df_sem, x="semantic_max_sim", color="source",
                                color_discrete_map=PALETTE, barmode="overlay",
                                opacity=0.75, nbins=40,
                                title="Distribution of max cosine similarity (semantic)",
                                labels={"semantic_max_sim":"Max cosine similarity"})
        fig_dist.add_vline(x=0.85, line_dash="dash", line_color="red",
                           annotation_text="threshold 0.85")
        st.plotly_chart(fig_dist, use_container_width=True)

        # ── near-duplicate pairs table ────────────────────────────────────
        st.subheader("Semantic near-duplicate pairs")
        if df_pairs is not None and not df_pairs.empty:
            sem_thresh = st.slider("Semantic threshold", 0.5, 1.0, 0.85, 0.01, key="sem_thresh")
            show_pairs = df_pairs[df_pairs["similarity"] >= sem_thresh].copy()
            show_pairs["question_a"] = show_pairs["question_a"].str[:90] + "..."
            show_pairs["question_b"] = show_pairs["question_b"].str[:90] + "..."
            st.caption(f"{len(show_pairs)} pairs above threshold {sem_thresh}")
            st.dataframe(show_pairs[["similarity","source_a","source_b","question_a","question_b"]],
                         use_container_width=True, hide_index=True)
        else:
            st.info("No semantic pairs file found. Run semantic_validation.py.")


# ════════════════════════════════════════════════════════════════════════════
# TAB 6 — VALIDATION
# ════════════════════════════════════════════════════════════════════════════
with tab6:
    if not has_val:
        st.info(
            "**Ground truth validation not yet run.**\n\n"
            "Make sure Ollama is running (`ollama serve`) and the model is pulled "
            "(`ollama pull llama3.2`), then run `python semantic_validation.py`. "
            "This tab will activate automatically once the validation CSV is generated."
        )
    else:
        mask_v = df_val["source"].isin(sources)
        if "topic" in df_val.columns:
            mask_v &= df_val["topic"].isin(topics)
        if "template_type" in df_val.columns:
            mask_v &= df_val["template_type"].isin(templates)
        if "answer_format" in df_val.columns:
            mask_v &= df_val["answer_format"].isin(formats)
        df_v = df_val[mask_v].copy().reset_index(drop=True)

        # ── metric cards ─────────────────────────────────────────────────
        overall_acc = round(df_v["is_correct"].mean() * 100, 1)
        n_correct   = int(df_v["is_correct"].sum())
        n_wrong     = len(df_v) - n_correct
        avg_fuzzy   = round(df_v["fuzzy_score"].mean(), 1)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Overall accuracy",  f"{overall_acc}%")
        m2.metric("Correct",           n_correct)
        m3.metric("Incorrect",         n_wrong)
        m4.metric("Avg fuzzy score",   avg_fuzzy)

        st.markdown("---")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Accuracy by source")
            acc_src = (df_v.groupby("source")["is_correct"].mean()*100
                       ).reindex(SOURCE_ORDER).dropna().reset_index()
            acc_src.columns = ["source","accuracy"]
            fig_as = px.bar(acc_src, x="source", y="accuracy", color="source",
                            color_discrete_map=PALETTE, text=acc_src["accuracy"].round(1),
                            title="Accuracy (%) by source",
                            labels={"accuracy":"Accuracy (%)"})
            fig_as.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig_as.update_layout(showlegend=False, yaxis_range=[0, 115])
            st.plotly_chart(fig_as, use_container_width=True)

        with col2:
            st.subheader("Accuracy by template type")
            acc_tmpl = (df_v.groupby("template_type")["is_correct"].mean()*100
                        ).reset_index()
            acc_tmpl.columns = ["template_type","accuracy"]
            fig_at = px.bar(acc_tmpl.sort_values("accuracy"), x="accuracy", y="template_type",
                            orientation="h", text=acc_tmpl.sort_values("accuracy")["accuracy"].round(1),
                            title="Accuracy (%) by template type",
                            labels={"accuracy":"Accuracy (%)"})
            fig_at.update_traces(texttemplate="%{text:.1f}%", textposition="outside",
                                 marker_color="#4C72B0")
            fig_at.update_layout(xaxis_range=[0, 115])
            st.plotly_chart(fig_at, use_container_width=True)

        # ── fuzzy score distribution ──────────────────────────────────────
        st.subheader("Fuzzy match score distribution")
        fig_fz = px.histogram(df_v, x="fuzzy_score", color="source",
                              color_discrete_map=PALETTE, barmode="overlay",
                              opacity=0.75, nbins=25,
                              title="Fuzzy match score distribution",
                              labels={"fuzzy_score":"Fuzzy score (0–100)"})
        fig_fz.add_vline(x=80, line_dash="dash", line_color="red",
                         annotation_text="threshold 80")
        st.plotly_chart(fig_fz, use_container_width=True)

        # ── wrong answers ─────────────────────────────────────────────────
        st.subheader("Incorrect answers")
        if df_wrong is not None and not df_wrong.empty:
            wrong_filtered = df_wrong[df_wrong["source"].isin(sources)].reset_index(drop=True)
            src_filter = st.selectbox("Filter by source", ["All"] + SOURCE_ORDER, key="wrong_src")
            if src_filter != "All":
                wrong_filtered = wrong_filtered[wrong_filtered["source"]==src_filter]
            st.caption(f"{len(wrong_filtered)} incorrect questions")
            st.dataframe(wrong_filtered[["source","template_type","answer_format",
                                         "llm_question","correct_answer","llm_answer","fuzzy_score"]],
                         use_container_width=True, height=400, hide_index=True)
        else:
            st.info("No wrong-answers file found. Run semantic_validation.py.")


# ════════════════════════════════════════════════════════════════════════════
# TAB 7 — DATA EXPLORER
# ════════════════════════════════════════════════════════════════════════════
with tab7:
    st.subheader("Browse & search questions")

    search = st.text_input("Search question text",
                           placeholder="e.g. angle, probability, sequence...")
    show_df = df.copy()
    if search:
        show_df = show_df[show_df["llm_question"].str.contains(search, case=False, na=False)]

    st.caption(f"{len(show_df)} rows")

    display_cols = [c for c in ["source","topic","template_type","answer_format",
                                "llm_question","correct_answer","word_count",
                                "is_near_duplicate"] if c in show_df.columns]
    st.dataframe(show_df[display_cols].reset_index(drop=True),
                 use_container_width=True, height=500)

    st.download_button(
        label="Download filtered CSV",
        data=show_df.to_csv(index=False).encode("utf-8"),
        file_name="filtered_questions.csv",
        mime="text/csv",
    )
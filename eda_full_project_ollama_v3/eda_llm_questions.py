import os, re, json, glob, string, warnings
from collections import Counter

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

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

OUTPUT_DIR = "eda_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

PALETTE = {"data": "#4C72B0", "prompt1": "#DD8452", "prompt2": "#55A868"}
SOURCE_ORDER = ["data", "prompt1", "prompt2"]
sns.set_theme(style="whitegrid", font_scale=1.4)
plt.rcParams.update({"figure.dpi": 150, "savefig.bbox": "tight", "figure.facecolor": "white", "axes.facecolor": "white", "axes.grid": True, "grid.alpha": 0.3})


# ── 1. DATA LOADING ──────────────────────────────────────────────────────────

def parse_filename_meta(filepath):
    name = os.path.basename(filepath).lower()
    template_type = next((t.rstrip("s") for t in ("datatables","charts","angles") if t in name), "unknown")
    parts = re.findall(r"__([\w_]+)__", name)
    topic = parts[1] if len(parts) >= 2 else (parts[0] if parts else "unknown")
    return {"template_type": template_type, "topic": topic}

def load_json_file(filepath, source_label):
    try:
        with open(filepath, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
    except Exception as exc:
        print(f"  [WARN] {filepath}: {exc}"); return []

    questions_raw = raw.get("questions", []) if isinstance(raw, dict) else raw
    fm = parse_filename_meta(filepath)
    records = []
    for q in questions_raw:
        if not isinstance(q, dict): continue
        llm_q = q.get("llm_question", {})
        if not isinstance(llm_q, dict): continue
        meta = q.get("meta", {}); tmpl = q.get("template", {})
        options = llm_q.get("options", [])
        hints = llm_q.get("hints", [])
        records.append({
            "llm_question":   llm_q.get("question_text", ""),
            "source":         source_label,
            "template_type":  llm_q.get("template_type") or tmpl.get("template_type") or fm["template_type"],
            "topic":          meta.get("category") or fm["topic"],
            "question_id":    meta.get("id", ""),
            "answer_format":  llm_q.get("answer_format", ""),
            "correct_answer": str(llm_q.get("correct_answer", "")),
            "options_count":  len(options) if isinstance(options, list) else 0,
            "hint_count":     len(hints) if isinstance(hints, list) else 0,
            "file":           os.path.basename(filepath),
        })
    return records

def load_all_data(data_dir, prompt1_dir, prompt2_dir):
    all_records = []
    for label, directory in {"data": data_dir, "prompt1": prompt1_dir, "prompt2": prompt2_dir}.items():
        if not os.path.isdir(directory):
            print(f"  [WARN] Not found: {directory}"); continue
        files = [f for f in glob.glob(os.path.join(directory,"**","*.json"), recursive=True)
                 if "tokenusuage" not in f and "token_usage" not in f]
        print(f"  [{label}] {len(files)} file(s)")
        for fp in sorted(files):
            recs = load_json_file(fp, label)
            all_records.extend(recs)
            print(f"    {os.path.basename(fp)}: {len(recs)} questions")
    df = pd.DataFrame(all_records)
    print(f"\n  Total loaded: {len(df)} records")
    return df


# ── 2. INSPECTION ────────────────────────────────────────────────────────────

def inspect_data(df):
    print("\n── INSPECTION ──")
    print(f"Shape: {df.shape}")
    print(df[["source","template_type","topic","llm_question"]].head(3).to_string(index=False))
    print(df.info())
    print(df["source"].value_counts())


# ── 3. CLEANING ──────────────────────────────────────────────────────────────

def clean_data(df):
    print("\n── CLEANING ──")
    df["llm_question"] = df["llm_question"].astype(str).str.strip()
    mask_empty = df["llm_question"].isin(["","nan","None"])
    print(f"  Empty: {mask_empty.sum()}")
    df = df[~mask_empty].copy()
    df["is_exact_duplicate"] = df.duplicated(subset=["llm_question"], keep="first")
    print(f"  Exact duplicates: {df['is_exact_duplicate'].sum()}")
    df["is_short"] = df["llm_question"].str.split().str.len() < 5
    print(f"  Very short (<5 words): {df['is_short'].sum()}")
    return df.reset_index(drop=True)


# ── 4. FEATURE ENGINEERING ───────────────────────────────────────────────────

def engineer_features(df):
    print("\n── FEATURES ──")
    df["word_count"]        = df["llm_question"].str.split().str.len()
    df["char_count"]        = df["llm_question"].str.len()
    df["sentence_count"]    = df["llm_question"].apply(lambda x: max(1,len([s for s in re.split(r"[.!?]+", x.strip()) if s.strip()])))
    df["avg_word_length"]   = df["llm_question"].apply(lambda x: np.mean([len(w) for w in x.split()]) if x.split() else 0)
    df["unique_word_ratio"] = df["llm_question"].apply(lambda x: len(set(x.lower().split()))/max(1,len(x.split())))
    print(df[["word_count","char_count","sentence_count","avg_word_length","unique_word_ratio"]].describe().round(2))
    return df


# ── 5. DESCRIPTIVE STATS ─────────────────────────────────────────────────────

def descriptive_stats(df):
    print("\n── DESCRIPTIVE STATS ──")
    print(df.groupby("source")["word_count"].agg(["mean","median","std","min","max"]).round(2))


# ── 6. CATEGORICAL ANALYSIS ──────────────────────────────────────────────────

def categorical_analysis(df):
    print("\n── CATEGORICAL ANALYSIS ──")
    for col in ["template_type","topic","source","answer_format"]:
        print(f"\n{col}:\n{df[col].value_counts().to_string()}")


# ── 7. NLP ANALYSIS ──────────────────────────────────────────────────────────

def tokenise(text):
    return text.lower().translate(str.maketrans("","",string.punctuation)).split()

def remove_stopwords(tokens):
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]

def get_ngrams(tokens, n):
    return [tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)]

def nlp_analysis(df):
    print("\n── NLP ANALYSIS ──")
    all_clean, bigrams, trigrams = [], [], []
    for text in df["llm_question"]:
        clean = remove_stopwords(tokenise(text))
        all_clean.extend(clean)
        bigrams.extend(get_ngrams(clean, 2))
        trigrams.extend(get_ngrams(clean, 3))

    ttr = len(set(all_clean)) / max(1, len(all_clean))
    print(f"  Vocab: {len(set(all_clean))}  TTR: {ttr:.4f}")

    print("\n  Top 20 unigrams:")
    top_uni = Counter(all_clean).most_common(20)
    for w, c in top_uni: print(f"    {w:<25} {c}")

    print("\n  Top 10 bigrams:")
    for bg, c in Counter(bigrams).most_common(10): print(f"    {' '.join(bg):<30} {c}")

    print("\n  Top 10 trigrams:")
    for tg, c in Counter(trigrams).most_common(10): print(f"    {' '.join(tg):<40} {c}")

    print("\n  TTR by source:")
    for src in SOURCE_ORDER:
        toks = [t for text in df[df["source"]==src]["llm_question"] for t in remove_stopwords(tokenise(text))]
        print(f"    {src:<10} TTR={len(set(toks))/max(1,len(toks)):.4f}  vocab={len(set(toks))}")

    return {"top_unigrams": top_uni,
            "top_bigrams":  Counter(bigrams).most_common(15),
            "top_trigrams": Counter(trigrams).most_common(15)}


# ── 8. SIMILARITY DETECTION ──────────────────────────────────────────────────

def similarity_analysis(df):
    print("\n── SIMILARITY DETECTION ──")
    texts = df["llm_question"].tolist()
    matrix = TfidfVectorizer(stop_words="english", max_features=5000, ngram_range=(1,2)).fit_transform(texts)
    threshold, chunk, near_dup_pairs = 0.85, 50, []

    for i in range(0, len(texts), chunk):
        for ri, row in enumerate(cosine_similarity(matrix[i:i+chunk], matrix)):
            gi = i + ri
            for j, score in enumerate(row):
                if gi < j and score >= threshold:
                    near_dup_pairs.append((gi, j, score))

    print(f"  Near-duplicate pairs (>={threshold}): {len(near_dup_pairs)}")
    max_sim = np.zeros(len(texts))
    for i, j, s in near_dup_pairs:
        max_sim[i] = max(max_sim[i], s); max_sim[j] = max(max_sim[j], s)

    df = df.copy()
    df["max_cosine_sim"]    = max_sim
    df["is_near_duplicate"] = df["max_cosine_sim"] >= threshold
    print("\n  Near-dup rate (%) by source:")
    print((df.groupby("source")["is_near_duplicate"].mean()*100).round(2).to_string())
    return df


# ── 9. VISUALISATIONS ────────────────────────────────────────────────────────

def save_fig(fig, name):
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path); plt.close(fig)
    print(f"  Saved → {path}")

def plot_word_count_distribution(df):
    fig, axes = plt.subplots(1, 2, figsize=(16,6))
    fig.suptitle("Word-Count Distribution by Source", fontweight="bold", fontsize=16)
    for src in SOURCE_ORDER:
        sub = df[df["source"]==src]["word_count"]
        if sub.empty: continue
        axes[0].hist(sub, bins=30, alpha=0.75, label=src, color=PALETTE[src], edgecolor='black', linewidth=0.5)
        if len(sub) >= 2: sub.plot.kde(ax=axes[1], label=src, color=PALETTE[src], linewidth=2.5)
    axes[0].set(xlabel="Word Count", ylabel="Frequency", title="Histogram")
    axes[1].set(xlabel="Word Count", title="Density (KDE)")
    for ax in axes:
        ax.legend(fontsize=12)
        ax.tick_params(axis='both', labelsize=11)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    save_fig(fig, "01_word_count_distribution.png")

def plot_top_words(nlp_results):
    fig, axes = plt.subplots(1, 3, figsize=(20,7))
    fig.suptitle("Top N-Grams (stopwords removed)", fontweight="bold", fontsize=16)
    for ax, (key, title, colour) in zip(axes,[
        ("top_unigrams","Top 20 Unigrams","#4C72B0"),
        ("top_bigrams", "Top 15 Bigrams", "#DD8452"),
        ("top_trigrams","Top 15 Trigrams","#55A868"),
    ]):
        items  = nlp_results[key]
        labels = [" ".join(k) if isinstance(k,tuple) else k for k,_ in items]
        counts = [v for _,v in items]
        bars = ax.barh(labels[::-1], counts[::-1], color=colour, alpha=0.85, edgecolor='black', linewidth=0.5)
        ax.set(title=title, xlabel="Frequency")
        ax.tick_params(axis="y", labelsize=11)
        ax.tick_params(axis="x", labelsize=11)
        ax.grid(True, alpha=0.3, axis='x')
        # Add value labels on bars
        for bar, count in zip(bars, counts[::-1]):
            ax.text(bar.get_width() + max(counts)*0.01, bar.get_y() + bar.get_height()/2, 
                    f'{count}', va='center', fontsize=10)
    plt.tight_layout()
    save_fig(fig, "02_top_ngrams.png")

def plot_template_distribution(df):
    ct = df.groupby(["source", "template_type"]).size().unstack(fill_value=0)
    src_order = [s for s in SOURCE_ORDER if s in ct.index]

    fig, axes = plt.subplots(1, 2, figsize=(18, 6),
                             gridspec_kw={"width_ratios": [1, 2.5]})
    fig.suptitle("Template Type Distribution by Source", fontweight="bold", fontsize=16)

    colors = plt.cm.tab10.colors

    # ── LEFT: data source only (small scale) ──
    data_ct = ct.loc[["data"]] if "data" in ct.index else ct.iloc[:0]
    data_ct.plot(kind="bar", stacked=True, ax=axes[0],
                 color=colors[:len(ct.columns)], edgecolor="black", linewidth=0.5, legend=False)
    axes[0].set(title="data source (zoomed)", xlabel="Source", ylabel="Count")
    axes[0].tick_params(axis='both', labelsize=11)
    axes[0].grid(True, alpha=0.3, axis='y')
    axes[0].tick_params(axis='x', rotation=0)

    # Add count labels on each segment
    for bar_stack in axes[0].containers:
        axes[0].bar_label(bar_stack, label_type='center', fontsize=9,
                          fmt=lambda x: f'{int(x)}' if x > 0 else '')

    # ── RIGHT: prompt1 and prompt2 ──
    prompt_ct = ct.loc[[s for s in ["prompt1", "prompt2"] if s in ct.index]]
    prompt_ct.plot(kind="bar", stacked=True, ax=axes[1],
                   color=colors[:len(ct.columns)], edgecolor="black", linewidth=0.5)
    axes[1].set(title="prompt1 vs prompt2", xlabel="Source", ylabel="Count")
    axes[1].legend(title="Template Type", bbox_to_anchor=(1.02, 1),
                   loc="upper left", fontsize=10, title_fontsize=11)
    axes[1].tick_params(axis='both', labelsize=11)
    axes[1].grid(True, alpha=0.3, axis='y')
    axes[1].tick_params(axis='x', rotation=0)

    plt.tight_layout()
    save_fig(fig, "03_template_distribution.png")

def plot_topic_distribution(df):
    ct = df.groupby(["topic","source"]).size().unstack(fill_value=0)
    ct = ct[[c for c in SOURCE_ORDER if c in ct.columns]]
    fig, ax = plt.subplots(figsize=(14, max(5,len(ct)*0.7)))
    ct.plot(kind="barh", ax=ax, color=[PALETTE[s] for s in ct.columns], alpha=0.85, edgecolor="black", linewidth=0.5)
    ax.set(title="Topic Distribution by Source", xlabel="Count")
    ax.legend(title="Source", fontsize=11, title_fontsize=12)
    ax.tick_params(axis='both', labelsize=11)
    ax.grid(True, alpha=0.3, axis='x')
    plt.tight_layout()
    save_fig(fig, "04_topic_distribution.png")

def plot_feature_boxplots(df):
    features = ["word_count","char_count","sentence_count","avg_word_length"]
    fig, axes = plt.subplots(2, 2, figsize=(16,10))
    srcs = [s for s in SOURCE_ORDER if s in df["source"].unique()]
    colours = [PALETTE[s] for s in srcs]
    for ax, feat in zip(axes.flatten(), features):
        bp = ax.boxplot([df[df["source"]==src][feat].dropna().values for src in srcs],
                        patch_artist=True, notch=True, labels=srcs)
        for patch, colour in zip(bp["boxes"], colours):
            patch.set_facecolor(colour); patch.set_alpha(0.7)
        ax.set(title=feat.replace("_"," ").title(), ylabel=feat)
        ax.tick_params(axis='both', labelsize=11)
        ax.grid(True, alpha=0.3, axis='y')
    fig.suptitle("Text Feature Distributions by Source", fontweight="bold", fontsize=16)
    plt.tight_layout()
    save_fig(fig, "05_feature_boxplots.png")

def plot_similarity_heatmap(df):
    srcs = [s for s in SOURCE_ORDER if s in df["source"].unique()]
    if len(srcs) < 2: return
    
    # Create figure with 2 subplots: heatmap and duplicate rate
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Similarity Analysis", fontweight="bold", fontsize=16)
    
    # ── LEFT: Heatmap ──
    mat = pd.DataFrame(index=srcs, columns=srcs, dtype=float)
    for s1 in srcs:
        for s2 in srcs:
            if s1 == s2: mat.loc[s1,s2] = 1.0; continue
            combined = pd.concat([df[df["source"]==s1][["llm_question"]], df[df["source"]==s2][["llm_question"]]])
            try:
                m = TfidfVectorizer(stop_words="english", max_features=3000).fit_transform(combined["llm_question"])
                mat.loc[s1,s2] = float(cosine_similarity(m[:(df["source"]==s1).sum()], m[(df["source"]==s1).sum():]).mean())
            except Exception: mat.loc[s1,s2] = 0.0
    
    sns.heatmap(mat.astype(float), annot=True, fmt=".3f", cmap="YlOrRd", linewidths=1, 
                ax=axes[0], vmin=0, vmax=1, annot_kws={"size": 14, "fontweight": "bold"}, 
                cbar_kws={"label": "Cosine Similarity"})
    axes[0].set_title("Mean TF-IDF Cosine Similarity Between Source Pairs", fontweight="bold", fontsize=13)
    axes[0].tick_params(axis='both', labelsize=12)
    
    # ── RIGHT: Duplicate Rate Bar Chart ──
    if "is_near_duplicate" in df.columns:
        rates = (df.groupby("source")["is_near_duplicate"].mean()*100).reindex(SOURCE_ORDER).dropna()
        bars = axes[1].bar(rates.index, rates.values, color=[PALETTE.get(s) for s in rates.index], 
                          alpha=0.85, edgecolor="black", linewidth=0.5)
        axes[1].set(title="Near-Duplicate Rate by Source (cosine ≥ 0.85)", 
                   ylabel="% near-duplicate", ylim=(0,100))
        axes[1].tick_params(axis='both', labelsize=12)
        axes[1].grid(True, alpha=0.3, axis='y')
        
        # Add percentage labels on bars
        for i,(src,v) in enumerate(rates.items()): 
            axes[1].text(i, v+1.5, f"{v:.1f}%", ha="center", fontsize=12, fontweight='bold')
    else:
        axes[1].text(0.5, 0.5, "No duplicate data available", ha='center', va='center', 
                    transform=axes[1].transAxes, fontsize=12)
        axes[1].set_title("Near-Duplicate Rate", fontweight="bold", fontsize=13)
    
    plt.tight_layout()
    save_fig(fig, "06_similarity_heatmap.png")


def plot_prompt_comparison(df):
    p_df = df[df["source"].isin(["prompt1","prompt2"])].copy()
    if p_df.empty: return
    features = ["word_count","char_count","avg_word_length","unique_word_ratio"]
    fig, axes = plt.subplots(1, len(features), figsize=(18,6))
    fig.suptitle("Prompt1 vs Prompt2 — Text Feature Comparison", fontweight="bold", fontsize=16)
    for ax, feat in zip(axes, features):
        sns.violinplot(data=p_df, x="source", y=feat, order=["prompt1","prompt2"],
                       palette={"prompt1":PALETTE["prompt1"],"prompt2":PALETTE["prompt2"]},
                       ax=ax, inner="box", linewidth=1.5)
        ax.set(title=feat.replace("_"," ").title(), xlabel="")
        ax.tick_params(axis='both', labelsize=11)
        ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    save_fig(fig, "07_prompt_comparison_violin.png")

def plot_answer_format(df):
    vc = df["answer_format"].value_counts()
    if vc.empty: return

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.suptitle("Answer Format Distribution", fontweight="bold", fontsize=16)

    bars = ax.bar(vc.index, vc.values, color=sns.color_palette("tab10", len(vc)),
                  alpha=0.85, edgecolor='black', linewidth=0.5)
    ax.set(xlabel="Answer Format", ylabel="Count", title="Bar Chart")
    ax.tick_params(axis='both', labelsize=11)
    ax.grid(True, alpha=0.3, axis='y')
    ax.tick_params(axis='x', rotation=45)

    for bar, count in zip(bars, vc.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(vc.values) * 0.01,
                f'{count}', ha='center', va='bottom', fontsize=11, fontweight='bold')

    plt.tight_layout()
    save_fig(fig, "09_answer_format_bar.png")

def plot_mcq_options_count(df):
    """Distribution of MCQ options count"""
    if "options_count" not in df.columns: return
    mcq_df = df[df["answer_format"].str.contains("mcq|multiple|option", case=False, na=False)]
    if mcq_df.empty: return
    
    fig, axes = plt.subplots(1, 2, figsize=(14,5))
    fig.suptitle("MCQ Options Count Distribution", fontweight="bold", fontsize=16)
    
    # Histogram
    axes[0].hist(mcq_df["options_count"], bins=range(0, mcq_df["options_count"].max()+2), 
                 alpha=0.75, color="#4C72B0", edgecolor='black', linewidth=0.5)
    axes[0].set(xlabel="Number of Options", ylabel="Frequency", title="Histogram")
    axes[0].tick_params(axis='both', labelsize=11)
    axes[0].grid(True, alpha=0.3)
    
    # Bar chart by source
    ct = mcq_df.groupby(["source","options_count"]).size().unstack(fill_value=0)
    ct.loc[[s for s in SOURCE_ORDER if s in ct.index]].plot(kind="bar", ax=axes[1], colormap="tab10", edgecolor="black", linewidth=0.5)
    axes[1].set(xlabel="Source", ylabel="Count", title="By Source")
    axes[1].legend(title="Options Count", fontsize=10, title_fontsize=11)
    axes[1].tick_params(axis='both', labelsize=11)
    axes[1].grid(True, alpha=0.3, axis='y')
    plt.xticks(rotation=0)
    
    plt.tight_layout()
    save_fig(fig, "10_mcq_options_count.png")

def plot_correct_answer_distribution(df):
    """Distribution of correct answers to detect bias"""
    if "correct_answer" not in df.columns: return
    
    # Get top 20 most common correct answers
    vc = df["correct_answer"].value_counts().head(20)
    if vc.empty: return
    
    fig, axes = plt.subplots(1, 2, figsize=(16,6))
    fig.suptitle("Correct Answer Distribution (Top 20)", fontweight="bold", fontsize=16)
    
    # Overall distribution
    bars = axes[0].barh(vc.index[::-1], vc.values[::-1], color="#4C72B0", alpha=0.85, edgecolor='black', linewidth=0.5)
    axes[0].set(xlabel="Frequency", title="Overall")
    axes[0].tick_params(axis='both', labelsize=11)
    axes[0].grid(True, alpha=0.3, axis='x')
    
    # Add value labels
    for bar, count in zip(bars, vc.values[::-1]):
        axes[0].text(bar.get_width() + max(vc.values)*0.01, bar.get_y() + bar.get_height()/2, 
                    f'{count}', va='center', fontsize=10)
    
    # By source
    ct = df.groupby(["source","correct_answer"]).size().unstack(fill_value=0)
    top_answers = vc.index.tolist()
    ct = ct[top_answers]
    ct.loc[[s for s in SOURCE_ORDER if s in ct.index]].plot(kind="bar", ax=axes[1], colormap="tab10", edgecolor="black", linewidth=0.5)
    axes[1].set(xlabel="Source", ylabel="Count", title="By Source")
    axes[1].legend(title="Answer", bbox_to_anchor=(1.02,1), loc="upper left", fontsize=9, title_fontsize=10)
    axes[1].tick_params(axis='both', labelsize=11)
    axes[1].grid(True, alpha=0.3, axis='y')
    plt.xticks(rotation=0)
    
    plt.tight_layout()
    save_fig(fig, "11_correct_answer_distribution.png")

def plot_hint_count_distribution(df):
    """Distribution of hint counts"""
    if "hint_count" not in df.columns: return
    
    fig, axes = plt.subplots(1, 2, figsize=(14,5))
    fig.suptitle("Hint Count Distribution", fontweight="bold", fontsize=16)
    
    # Histogram
    axes[0].hist(df["hint_count"], bins=range(0, df["hint_count"].max()+2), 
                 alpha=0.75, color="#55A868", edgecolor='black', linewidth=0.5)
    axes[0].set(xlabel="Number of Hints", ylabel="Frequency", title="Histogram")
    axes[0].tick_params(axis='both', labelsize=11)
    axes[0].grid(True, alpha=0.3)
    
    # Bar chart by source
    ct = df.groupby(["source","hint_count"]).size().unstack(fill_value=0)
    ct.loc[[s for s in SOURCE_ORDER if s in ct.index]].plot(kind="bar", ax=axes[1], colormap="tab10", edgecolor="black", linewidth=0.5)
    axes[1].set(xlabel="Source", ylabel="Count", title="By Source")
    axes[1].legend(title="Hint Count", fontsize=10, title_fontsize=11)
    axes[1].tick_params(axis='both', labelsize=11)
    axes[1].grid(True, alpha=0.3, axis='y')
    plt.xticks(rotation=0)
    
    plt.tight_layout()
    save_fig(fig, "12_hint_count_distribution.png")

def plot_question_length_by_prompt(df):
    """Question length comparison across prompts using boxplot"""
    p_df = df[df["source"].isin(["prompt1","prompt2"])].copy()
    if p_df.empty: return
    
    features = ["word_count","char_count","sentence_count","avg_word_length"]
    fig, axes = plt.subplots(2, 2, figsize=(14,10))
    fig.suptitle("Question Length Comparison: Prompt1 vs Prompt2", fontweight="bold", fontsize=16)
    
    for ax, feat in zip(axes.flatten(), features):
        bp = ax.boxplot([p_df[p_df["source"]=="prompt1"][feat].dropna().values,
                        p_df[p_df["source"]=="prompt2"][feat].dropna().values],
                       patch_artist=True, notch=True, labels=["prompt1","prompt2"])
        for patch, colour in zip(bp["boxes"], [PALETTE["prompt1"], PALETTE["prompt2"]]):
            patch.set_facecolor(colour); patch.set_alpha(0.7)
        ax.set(title=feat.replace("_"," ").title(), ylabel=feat)
        ax.tick_params(axis='both', labelsize=11)
        ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    save_fig(fig, "13_question_length_by_prompt.png")

def plot_template_by_prompt_stacked(df):
    """Template distribution across prompts using stacked bar chart"""
    p_df = df[df["source"].isin(["prompt1","prompt2"])].copy()
    if p_df.empty: return
    
    ct = p_df.groupby(["source","template_type"]).size().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(10,6))
    ct.plot(kind="bar", stacked=True, ax=ax, colormap="tab10", edgecolor="black", linewidth=0.5)
    ax.set(title="Template Distribution Across Prompts", xlabel="Source", ylabel="Count")
    ax.legend(title="Template Type", bbox_to_anchor=(1.02,1), loc="upper left", fontsize=11, title_fontsize=12)
    ax.tick_params(axis='both', labelsize=12)
    ax.grid(True, alpha=0.3, axis='y')
    plt.xticks(rotation=0)
    plt.tight_layout()
    save_fig(fig, "14_template_by_prompt_stacked.png")


# ── 10. PROMPT EVALUATION ────────────────────────────────────────────────────

def prompt_evaluation(df):
    print("\n── PROMPT EVALUATION ──")
    p_df = df[df["source"].isin(["prompt1","prompt2"])].copy()
    if p_df.empty: return
    print(p_df.groupby("source")[["word_count","char_count"]].agg(["mean","std"]).round(2))
    for src in ["prompt1","prompt2"]:
        toks = [t for text in p_df[p_df["source"]==src]["llm_question"] for t in remove_stopwords(tokenise(text))]
        print(f"  {src} TTR: {len(set(toks))/max(1,len(toks)):.4f}")
    print(p_df.groupby("source")["unique_word_ratio"].agg(["mean","std"]).round(4))
    for src in ["prompt1","prompt2"]:
        topics = p_df[p_df["source"]==src]["topic"].unique()
        print(f"  {src}: {len(topics)} topics — {list(topics)}")
    if "is_near_duplicate" in p_df.columns:
        print((p_df.groupby("source")["is_near_duplicate"].mean()*100).round(2).to_string())
    print(p_df.groupby("source")["sentence_count"].mean().round(3).to_string())


# ── 11. INSIGHTS ─────────────────────────────────────────────────────────────

def insights_and_recommendations(df):
    exact = df["is_exact_duplicate"].sum() if "is_exact_duplicate" in df.columns else 0
    near  = df["is_near_duplicate"].sum()  if "is_near_duplicate"  in df.columns else 0
    print(f"""
── INSIGHTS & RECOMMENDATIONS ──
  Total: {len(df)}  |  Exact dups: {exact}  |  Near-dups: {near}

  1. DIVERSITY   — prompt2 TTR > prompt1 TTR = richer vocabulary, better quality.
  2. LENGTH      — Ideal 15–35 words for Year 10. Flag outliers from boxplots.
  3. TEMPLATES   — Verify charts/datatables/angles balanced across both prompts.
  4. DUPLICATION — >10% near-dup rate signals LLM recycling. Raise temperature
                   or inject diversity seeds.
  5. TOPICS      — Confirm all Year-10 strands appear across both prompts.

  RECOMMENDATIONS
  R1  Diversity-boosting prompt: include already-generated stems to avoid repeats.
  R2  Post-generation TF-IDF deduplication before committing to dataset.
  R3  Add word-count constraint in prompt ("15–30 words").
  R4  Monitor template/topic balance at generation time; re-run if imbalanced.
  R5  Diversify answer formats (MCQ, true/false, short answer).
""")


# ── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    # DATA_DIR    = r"C:\Users\DELL\OneDrive\Desktop\EDA (v1)\v1\data"
    # PROMPT1_DIR = r"C:\Users\DELL\OneDrive\Desktop\EDA (v1)\v1\prompt eval data\prompt1\questions"
    # PROMPT2_DIR = r"C:\Users\DELL\OneDrive\Desktop\EDA (v1)\v1\prompt eval data\prompt2\questions"
    Data1=r"C:\Users\DELL\OneDrive\Desktop\calismak\eda_full_project_ollama_v3\jsons"
    # df = load_all_data(DATA_DIR, PROMPT1_DIR, PROMPT2_DIR)
    df = load_all_data(Data1)
    inspect_data(df)
    df = clean_data(df)
    df = engineer_features(df)
    descriptive_stats(df)
    categorical_analysis(df)
    nlp_results = nlp_analysis(df)
    df = similarity_analysis(df)

    print("\n── VISUALISATIONS ──")
    plot_word_count_distribution(df)
    plot_top_words(nlp_results)
    plot_template_distribution(df)
    plot_topic_distribution(df)
    plot_feature_boxplots(df)
    plot_similarity_heatmap(df)
    plot_prompt_comparison(df)
    plot_answer_format(df)
    plot_mcq_options_count(df)
    plot_correct_answer_distribution(df)
    plot_hint_count_distribution(df)
    plot_question_length_by_prompt(df)
    plot_template_by_prompt_stacked(df)

    prompt_evaluation(df)
    insights_and_recommendations(df)

    df.to_csv(os.path.join(OUTPUT_DIR,"processed_questions.csv"), index=False)
    print(f"  Done — outputs in '{OUTPUT_DIR}/'")

if __name__ == "__main__":
    main()

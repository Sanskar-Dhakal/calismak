"""
semantic_validation.py
======================
Run AFTER eda_llm_questions.py has produced eda_outputs/processed_questions.csv

Two modules:|
  Module 1 — Semantic similarity  (sentence-transformers, all-MiniLM-L6-v2)
  Module 2 — Ground truth validation (Anthropic API + fuzzy matching)

Outputs saved to eda_outputs/:
  semantic_similarity_pairs.csv
  validation_results.csv
  validation_wrong_answers.csv
  processed_questions_enriched.csv
  15_semantic_heatmap.png
  16_semantic_dup_rate.png
  17_accuracy_by_source.png
  18_accuracy_by_template.png
  19_fuzzy_score_distribution.png
"""

import os, re, string, warnings, time
from concurrent.futures import ThreadPoolExecutor, as_completed
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from rapidfuzz import fuzz
import ollama


# ── CONFIG ────────────────────────────────────────────────────────────────────
OUTPUT_DIR      = "eda_outputs"
CSV_PATH        = os.path.join(OUTPUT_DIR, "processed_questions.csv")
EMBED_MODEL     = "all-MiniLM-L6-v2"
SIM_THRESHOLD   = 0.85
FUZZY_THRESHOLD = 75                        # 0-100 scale (relaxed for better recall)

# ── LOCAL OLLAMA CONFIGURATION ───────────────────────────────────────────────
# Best options ranked by accuracy for maths:
#   1. qwen2.5-math:7b   ← best maths accuracy, pull with: ollama pull qwen2.5-math:7b
#   2. mistral:7b        ← good all-rounder,    pull with: ollama pull mistral
#   3. llama3.2          ← fastest/smallest,    pull with: ollama pull llama3.2
OLLAMA_MODEL  = "llama3.2"   # ← change this to qwen2.5-math:7b for best accuracy

# Parallel workers — how many questions to send to Ollama simultaneously.
# Ollama processes them one at a time on CPU, but overlap reduces idle time.
# Start with 4; raise to 8 if your RAM > 16 GB.  Lower to 2 if you get errors.
PARALLEL_WORKERS = 4

PALETTE      = {"data": "#4C72B0", "prompt1": "#DD8452", "prompt2": "#55A868"}
SOURCE_ORDER = ["data", "prompt1", "prompt2"]

os.makedirs(OUTPUT_DIR, exist_ok=True)
sns.set_theme(style="whitegrid", font_scale=1.3)
plt.rcParams.update({"figure.dpi": 150, "savefig.bbox": "tight",
                     "figure.facecolor": "white", "axes.facecolor": "white"})


# ═════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═════════════════════════════════════════════════════════════════════════════

def _save(fig, name):
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved -> {path}")


def _normalise(text):
    """
    Aggressively normalise a maths answer string so surface differences
    don't cause false negatives in fuzzy matching.

    Handles:
      • LaTeX fragments:  \\frac{3}{4} → 3/4,  $42$ → 42
      • Unicode maths:   ½ → 1/2,  ² → ^2,  × → *
      • Degree symbols:  90° / 90 degrees → 90
      • Currency/units:  £42 → 42,  42cm → 42
      • Spacing in ops:  4n + 1 / 4n+1 / 4 n+1 → 4n+1 (after punct strip)
      • Trailing zeros:  3.50 → 3.5,  2.0 → 2
      • Leading zeros:   01 → 1
      • Fractions:       6/8 → 3/4  (auto-simplify)
    """
    from math import gcd

    text = str(text).strip()

    # ── LaTeX cleanup ─────────────────────────────────────────────────────
    text = re.sub(r"\$+", "", text)                        # remove $ delimiters
    text = re.sub(r"\\frac\{([^}]+)\}\{([^}]+)\}", r"\1/\2", text)  # \frac{a}{b}→a/b
    text = re.sub(r"\\left|\\right|\\cdot|\\times", " ", text)
    text = re.sub(r"\\[a-zA-Z]+", "", text)               # strip remaining \cmds

    # ── Unicode maths symbols ─────────────────────────────────────────────
    text = text.replace("½", "1/2").replace("⅓", "1/3").replace("⅔", "2/3")
    text = text.replace("¼", "1/4").replace("¾", "3/4")
    text = text.replace("²", "^2").replace("³", "^3")
    text = text.replace("×", "*").replace("÷", "/").replace("−", "-")

    # ── Degrees / angles ──────────────────────────────────────────────────
    text = re.sub(r"\s*°", "", text)
    text = re.sub(r"\b(degrees?|degree)\b", "", text, flags=re.IGNORECASE)

    # ── Currency & common unit suffixes ──────────────────────────────────
    text = re.sub(r"[£$€¥]", "", text)
    text = re.sub(r"\s*(cm²?|m²?|km|mm|kg|g|ml|l|mph|°C|°F)\b", "", text, flags=re.IGNORECASE)

    # ── Lower-case ────────────────────────────────────────────────────────
    text = text.lower().strip()

    # ── Strip all punctuation EXCEPT  /  .  -  ^  ────────────────────────
    keep = set("/.-^")
    text = "".join(c for c in text if c.isalnum() or c in keep or c == " ")

    # ── Normalise whitespace ──────────────────────────────────────────────
    text = re.sub(r"\s+", " ", text).strip()

    # ── Simplify plain integer fractions  e.g. 6/8 → 3/4 ────────────────
    frac_match = re.fullmatch(r"(-?\d+)\s*/\s*(-?\d+)", text)
    if frac_match:
        num, den = int(frac_match.group(1)), int(frac_match.group(2))
        if den != 0:
            g = gcd(abs(num), abs(den))
            text = f"{num//g}/{den//g}"

    # ── Normalise decimal trailing zeros  3.50 → 3.5,  2.0 → 2 ──────────
    dec_match = re.fullmatch(r"-?\d+\.\d+", text)
    if dec_match:
        text = str(float(text))          # Python drops trailing zeros
        if text.endswith(".0"):
            text = text[:-2]             # 2.0 → 2

    # ── Strip leading zeros from plain integers  01 → 1 ──────────────────
    int_match = re.fullmatch(r"-?0+(\d+)", text)
    if int_match:
        text = int_match.group(1)

    return text.strip()


def _fuzzy_match(pred, truth):
    """
    Returns (is_correct: bool, score: int 0-100).

    Strategy: try FOUR matching approaches and take the best score.
    This makes the matcher robust to:
      • word-order variation   (token_sort_ratio)
      • embedded answers       (partial_ratio  — model wrote "x = 42" vs "42")
      • multi-word vs compact  (token_set_ratio — "4 n 1" vs "4n1")
      • exact match after norm (ratio)

    We also try matching the *last token* of the prediction against the
    truth — catches cases where the model writes "The answer is 42" and
    the post-processing missed it.
    """
    pred_n  = _normalise(pred)
    truth_n = _normalise(truth)

    # Exact match (fastest path)
    if pred_n == truth_n:
        return True, 100

    if not pred_n or not truth_n:
        return False, 0

    # Four fuzzy strategies
    scores = [
        fuzz.ratio(pred_n, truth_n),
        fuzz.token_sort_ratio(pred_n, truth_n),
        fuzz.token_set_ratio(pred_n, truth_n),
        fuzz.partial_ratio(pred_n, truth_n),
    ]

    # Last-token strategy: if model leaked preamble, the answer is the last word
    last_token = pred_n.split()[-1] if pred_n.split() else pred_n
    scores.append(fuzz.ratio(last_token, truth_n))

    # First-token strategy (some models put answer first then explain)
    first_token = pred_n.split()[0] if pred_n.split() else pred_n
    scores.append(fuzz.ratio(first_token, truth_n))

    best = max(scores)
    return best >= FUZZY_THRESHOLD, best


# ═════════════════════════════════════════════════════════════════════════════
# MODULE 1 — SEMANTIC SIMILARITY
# ═════════════════════════════════════════════════════════════════════════════

def generate_embeddings(df):
    """
    Generate a 384-dimensional sentence embedding for every question
    using the all-MiniLM-L6-v2 model.
    Returns numpy array of shape (N, 384).
    """
    print(f"\n-- MODULE 1: SEMANTIC SIMILARITY --")
    print(f"  Model  : {EMBED_MODEL}")
    print(f"  Loading model ...")
    model = SentenceTransformer(EMBED_MODEL)

    questions = df["llm_question"].tolist()
    print(f"  Encoding {len(questions)} questions ...")
    embeddings = model.encode(
        questions,
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,   # unit vectors → dot product == cosine sim
    )
    print(f"  Embeddings shape : {embeddings.shape}")
    return embeddings


def semantic_similarity_analysis(df, embeddings):
    """
    1. Full pairwise cosine similarity matrix
    2. Near-duplicate pairs above SIM_THRESHOLD
    3. Per-source duplicate rate
    4. Save CSV + charts
    Returns enriched df, pairs_df, sim_matrix
    """
    print(f"\n  Computing {len(df)}×{len(df)} cosine similarity matrix ...")
    sim_matrix = cosine_similarity(embeddings)       # (N, N)
    np.fill_diagonal(sim_matrix, 0)                  # ignore self

    # ── near-duplicate pairs ──────────────────────────────────────────────
    rows, cols = np.where(sim_matrix >= SIM_THRESHOLD)
    pairs = [
        {
            "idx_a":       int(i),
            "idx_b":       int(j),
            "similarity":  round(float(sim_matrix[i, j]), 4),
            "source_a":    df.iloc[i]["source"],
            "source_b":    df.iloc[j]["source"],
            "question_a":  df.iloc[i]["llm_question"],
            "question_b":  df.iloc[j]["llm_question"],
        }
        for i, j in zip(rows, cols) if i < j
    ]
    print(f"  Near-duplicate pairs (>={SIM_THRESHOLD}): {len(pairs)}")

    pairs_df = (pd.DataFrame(pairs)
                  .sort_values("similarity", ascending=False)
                  .reset_index(drop=True))
    out_pairs = os.path.join(OUTPUT_DIR, "semantic_similarity_pairs.csv")
    pairs_df.to_csv(out_pairs, index=False)
    print(f"  Saved -> {out_pairs}")

    # ── per-question max similarity ───────────────────────────────────────
    max_sim = sim_matrix.max(axis=1)
    df = df.copy()
    df["semantic_max_sim"]     = max_sim
    df["is_semantic_near_dup"] = max_sim >= SIM_THRESHOLD

    # ── per-source rate ───────────────────────────────────────────────────
    print("\n  Near-dup rate (%) by source [semantic]:")
    rate = (df.groupby("source")["is_semantic_near_dup"].mean() * 100).round(2)
    print(rate.reindex(SOURCE_ORDER).dropna().to_string())

    # ── charts ────────────────────────────────────────────────────────────
    _plot_semantic_heatmap(df, sim_matrix)
    _plot_semantic_dup_rate(df)

    return df, pairs_df, sim_matrix


def _plot_semantic_heatmap(df, sim_matrix):
    """3×3 mean cosine similarity between each source pair."""
    srcs = [s for s in SOURCE_ORDER if s in df["source"].unique()]
    mat  = pd.DataFrame(index=srcs, columns=srcs, dtype=float)

    for s1 in srcs:
        i1 = df.index[df["source"] == s1].tolist()
        for s2 in srcs:
            if s1 == s2:
                mat.loc[s1, s2] = 1.0
            else:
                i2 = df.index[df["source"] == s2].tolist()
                mat.loc[s1, s2] = round(float(sim_matrix[np.ix_(i1, i2)].mean()), 3)

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(mat.astype(float), annot=True, fmt=".3f", cmap="YlOrRd",
                linewidths=1, ax=ax, vmin=0, vmax=1,
                annot_kws={"size": 14, "fontweight": "bold"},
                cbar_kws={"label": "Mean cosine similarity"})
    ax.set_title("Semantic similarity between sources\n(all-MiniLM-L6-v2)",
                 fontweight="bold", fontsize=13)
    plt.tight_layout()
    _save(fig, "15_semantic_heatmap.png")


def _plot_semantic_dup_rate(df):
    """Bar chart — semantic near-dup rate per source."""
    rate = (df.groupby("source")["is_semantic_near_dup"].mean() * 100
            ).reindex(SOURCE_ORDER).dropna()

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(rate.index, rate.values,
                  color=[PALETTE[s] for s in rate.index],
                  alpha=0.85, edgecolor="black", linewidth=0.5)
    for bar, v in zip(bars, rate.values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                v + 0.4, f"{v:.1f}%",
                ha="center", fontsize=12, fontweight="bold")
    top = max(rate.values) if len(rate) else 10
    ax.set(title=f"Semantic near-duplicate rate (threshold ≥ {SIM_THRESHOLD})",
           ylabel="% near-duplicate",
           ylim=(0, top * 1.5 + 5))
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    _save(fig, "16_semantic_dup_rate.png")


# ═════════════════════════════════════════════════════════════════════════════
# MODULE 2 — GROUND TRUTH VALIDATION
# ═════════════════════════════════════════════════════════════════════════════

def _build_system_prompt(answer_format):
    """Return a format-specific system prompt — the single biggest accuracy lever."""
    fmt = str(answer_format).lower().strip()
    if any(k in fmt for k in ("mcq", "multiple", "option", "letter")):
        return ("You are a multiple-choice answer extractor. "
                "Output ONLY the option letter: A, B, C, or D. Nothing else.\n"
                "Example output: C")
    if "fraction" in fmt:
        return ("You are a maths answer extractor. "
                "Output ONLY the simplified fraction (e.g. 3/4). No decimal. No words.\n"
                "Example output: 3/4")
    if "decimal" in fmt:
        return ("You are a maths answer extractor. "
                "Output ONLY the decimal number (e.g. 3.5). No units. No words.\n"
                "Example output: 3.5")
    if any(k in fmt for k in ("expression", "algebraic", "nth", "formula", "term")):
        return ("You are a maths answer extractor. "
                "Output ONLY the algebraic expression (e.g. 4n + 1). No prefix. No words.\n"
                "Example output: 4n + 1")
    if any(k in fmt for k in ("integer", "whole")):
        return ("You are a maths answer extractor. "
                "Output ONLY the integer (e.g. 42). No decimal. No units. No words.\n"
                "Example output: 42")
    return (f"You are a maths answer extractor. "
            f"Output ONLY the final answer. Format: {answer_format}. No explanation.\n"
            "Example output: [answer value only]")


def _clean_response(raw, answer_format):
    """Strip all preamble a model might add despite instructions."""
    raw = re.sub(r"^(?:the\s+)?answer(?:\s+is)?[:\s=]*", "", raw, flags=re.IGNORECASE).strip()
    raw = re.sub(r"^[=:]\s*", "", raw).strip()
    raw = re.sub(r"^therefore[,\s]+", "", raw, flags=re.IGNORECASE).strip()
    lines = [l.strip() for l in raw.splitlines() if l.strip()]
    raw = lines[0] if lines else raw
    raw = raw.rstrip(".,;:!?").strip()
    fmt = str(answer_format).lower()
    if any(k in fmt for k in ("mcq", "multiple", "option", "letter")):
        m = re.search(r"\b([A-Da-d])\b", raw)
        raw = m.group(1).upper() if m else raw
    return raw


def _ask_llm(question, answer_format):
    """
    Send one question to Ollama using generate() (faster than chat()).
    - format-specific system prompt  → higher accuracy
    - temperature=0, top_k=1        → greedy decode, fastest + deterministic
    - num_predict=20, stop tokens   → stops immediately after the answer
    """
    try:
        response = ollama.generate(
            model=OLLAMA_MODEL,
            system=_build_system_prompt(answer_format),
            prompt=question,
            options={
                "temperature": 0,
                "num_predict": 20,
                "top_k": 1,
                "top_p": 1.0,
                "repeat_penalty": 1.0,
                "stop": ["\n", "Because", "because", "Since", "since",
                         "Therefore", "therefore", "So ", "The "],
            },
            stream=False,
        )
        raw = response["response"].strip()
        return _clean_response(raw, answer_format)
    except Exception as e:
        print(f"  [WARN] Ollama error: {type(e).__name__}: {str(e)[:120]}")
        return "API_ERROR"


def _process_row(args):
    """Worker for ThreadPoolExecutor. Returns (original_index, pred, is_ok, score)."""
    idx, question, answer_format, correct_answer = args
    try:
        pred = _ask_llm(question, answer_format)
        is_ok, score = _fuzzy_match(pred, correct_answer)
    except Exception:
        pred, is_ok, score = "ERROR", False, 0
    return idx, pred, is_ok, score


def ground_truth_validation(df):
    """
    Validate every question against its ground truth using Ollama.
    Uses ThreadPoolExecutor for parallel calls — typically 3-4x faster
    than sequential on CPU-only Ollama.
    """
    print(f"\n── MODULE 2: GROUND TRUTH VALIDATION ──")
    print(f"  Model          : {OLLAMA_MODEL}")
    print(f"  Workers        : {PARALLEL_WORKERS}  (parallel threads)")
    print(f"  Questions      : {len(df)}")
    print(f"  Fuzzy threshold: {FUZZY_THRESHOLD}/100")

    try:
        ollama.list()
        print("  [OK] Ollama server is reachable.")
    except Exception as e:
        print(f"  [ERROR] Cannot reach Ollama: {e}")
        print("  Run \'ollama serve\' in a separate terminal, then retry.")
        raise SystemExit(1)

    tasks = [
        (i, row["llm_question"], row["answer_format"], row["correct_answer"])
        for i, row in df.iterrows()
    ]

    results = {}
    done_count = 0
    wrong_shown = 0
    t0 = time.time()

    print(f"  Starting {PARALLEL_WORKERS} parallel workers ...\n")

    with ThreadPoolExecutor(max_workers=PARALLEL_WORKERS) as pool:
        futures = {pool.submit(_process_row, t): t[0] for t in tasks}
        for future in as_completed(futures):
            idx, pred, is_ok, score = future.result()
            results[idx] = (pred, is_ok, score)
            done_count += 1

            if not is_ok and wrong_shown < 5:
                q   = df.loc[idx, "llm_question"]
                ans = df.loc[idx, "correct_answer"]
                print(f"  [WRONG #{wrong_shown+1}] Q   : {q[:65]}...")
                print(f"               Pred : {repr(pred[:60])}")
                print(f"               Truth: {repr(ans)}")
                print(f"               Score: {score}")
                wrong_shown += 1

            if done_count % 50 == 0:
                elapsed  = time.time() - t0
                rate     = done_count / max(elapsed, 0.001)
                eta_secs = (len(tasks) - done_count) / rate if rate > 0 else 0
                so_far   = [results[k][1] for k in results]
                acc      = sum(so_far) / len(so_far) * 100
                print(f"  [{done_count}/{len(df)}] acc: {acc:.1f}%  |  "
                      f"{rate:.1f} q/s  |  ETA {eta_secs/60:.1f} min")

    df = df.copy()
    df["llm_answer"]  = [results[i][0] for i in df.index]
    df["is_correct"]  = [results[i][1] for i in df.index]
    df["fuzzy_score"] = [results[i][2] for i in df.index]

    elapsed_total = time.time() - t0
    print(f"\n  Completed {len(df)} calls in {elapsed_total/60:.1f} min "
          f"({len(df)/elapsed_total:.1f} q/s average)")

    print("\n── VALIDATION RESULTS ──")
    overall = df["is_correct"].mean() * 100
    print(f"  Overall accuracy  : {overall:.1f}%  ({df['is_correct'].sum()}/{len(df)})")

    print("\n  Accuracy (%) by source:")
    acc_src = (df.groupby("source")["is_correct"].mean() * 100).round(1)
    print(acc_src.reindex(SOURCE_ORDER).dropna().to_string())

    print("\n  Accuracy (%) by template_type:")
    acc_tmpl = (df.groupby("template_type")["is_correct"].mean() * 100).round(1)
    print(acc_tmpl.sort_values(ascending=False).to_string())

    print("\n  Accuracy (%) by answer_format:")
    acc_fmt = (df.groupby("answer_format")["is_correct"].mean() * 100).round(1)
    print(acc_fmt.sort_values(ascending=False).to_string())

    wrong = df[~df["is_correct"]][[
        "source", "template_type", "answer_format",
        "llm_question", "correct_answer", "llm_answer", "fuzzy_score"
    ]].reset_index(drop=True)
    print(f"\n  Incorrect: {len(wrong)} / {len(df)}")

    out_val   = os.path.join(OUTPUT_DIR, "validation_results.csv")
    out_wrong = os.path.join(OUTPUT_DIR, "validation_wrong_answers.csv")
    df.to_csv(out_val,   index=False)
    wrong.to_csv(out_wrong, index=False)
    print(f"  Saved \u2192 {out_val}")
    print(f"  Saved \u2192 {out_wrong}")

    _plot_accuracy_by_source(acc_src)
    _plot_accuracy_by_template(acc_tmpl)
    _plot_fuzzy_distribution(df)

    return df, wrong

def _plot_accuracy_by_source(acc_src):
    fig, ax = plt.subplots(figsize=(8, 5))
    srcs   = [s for s in SOURCE_ORDER if s in acc_src.index]
    values = acc_src.reindex(srcs)
    bars   = ax.bar(srcs, values,
                    color=[PALETTE[s] for s in srcs],
                    alpha=0.85, edgecolor="black", linewidth=0.5)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                v + 0.8, f"{v:.1f}%",
                ha="center", fontsize=12, fontweight="bold")
    ax.axhline(values.mean(), color="red", linestyle="--",
               linewidth=1.3, label=f"Mean {values.mean():.1f}%")
    ax.set(title="LLM answer accuracy by source",
           ylabel="Accuracy (%)", ylim=(0, 115))
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    _save(fig, "17_accuracy_by_source.png")


def _plot_accuracy_by_template(acc_tmpl):
    acc_sorted = acc_tmpl.sort_values()
    fig, ax    = plt.subplots(figsize=(10, max(5, len(acc_sorted) * 0.55)))
    colors     = plt.cm.tab10.colors
    bars = ax.barh(acc_sorted.index, acc_sorted.values,
                   color=colors[:len(acc_sorted)],
                   alpha=0.85, edgecolor="black", linewidth=0.5)
    for bar, v in zip(bars, acc_sorted.values):
        ax.text(v + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{v:.1f}%", va="center", fontsize=11)
    ax.set(title="LLM answer accuracy by template type",
           xlabel="Accuracy (%)", xlim=(0, 115))
    ax.grid(True, alpha=0.3, axis="x")
    plt.tight_layout()
    _save(fig, "18_accuracy_by_template.png")


def _plot_fuzzy_distribution(df):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Fuzzy match score distribution", fontweight="bold", fontsize=14)

    # histogram
    axes[0].hist(df["fuzzy_score"], bins=20, color="#4C72B0",
                 alpha=0.8, edgecolor="black", linewidth=0.5)
    axes[0].axvline(FUZZY_THRESHOLD, color="red", linestyle="--",
                    linewidth=1.5, label=f"Threshold ({FUZZY_THRESHOLD})")
    axes[0].set(xlabel="Fuzzy score (0–100)", ylabel="Frequency", title="Overall")
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)

    # KDE by source - skip if all scores are identical
    unique_scores = df["fuzzy_score"].nunique()
    if unique_scores > 1:
        for src in SOURCE_ORDER:
            sub = df[df["source"] == src]["fuzzy_score"]
            if len(sub) < 2 or sub.nunique() <= 1: continue
            sub.plot.kde(ax=axes[1], label=src, color=PALETTE[src], linewidth=2.5)
    axes[1].axvline(FUZZY_THRESHOLD, color="red", linestyle="--", linewidth=1.5)
    axes[1].set(xlabel="Fuzzy score", title="KDE by source")
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    _save(fig, "19_fuzzy_score_distribution.png")


# ═════════════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════════════

def main():
    # ── load CSV produced by eda_llm_questions.py ─────────────────────────
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(
            f"\nCannot find '{CSV_PATH}'.\n"
            "Run eda_llm_questions.py first so it creates processed_questions.csv."
        )
    print(f"  Loading : {CSV_PATH}")
    df = pd.read_csv(CSV_PATH)
    print(f"  Shape   : {df.shape}")

    # ── Module 1 — semantic similarity ────────────────────────────────────
    embeddings = generate_embeddings(df)
    df, pairs_df, sim_matrix = semantic_similarity_analysis(df, embeddings)

    # ── Module 2 — ground truth validation ────────────────────────────────
    df, wrong_df = ground_truth_validation(df)

    # ── save enriched CSV ─────────────────────────────────────────────────
    out = os.path.join(OUTPUT_DIR, "processed_questions_enriched.csv")
    df.to_csv(out, index=False)
    print(f"\n  Enriched CSV → {out}")

    print("\n── DONE — new files in eda_outputs/ ──")
    for f in [
        "15_semantic_heatmap.png",
        "16_semantic_dup_rate.png",
        "17_accuracy_by_source.png",
        "18_accuracy_by_template.png",
        "19_fuzzy_score_distribution.png",
        "semantic_similarity_pairs.csv",
        "validation_results.csv",
        "validation_wrong_answers.csv",
        "processed_questions_enriched.csv",
    ]:
        print(f"    {f}")


if __name__ == "__main__":
    main()

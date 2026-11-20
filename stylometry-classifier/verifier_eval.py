"""
stylometry-classifier/verifier_eval.py — Binary Author Verifiers + Similarity
===============================================================================
Trains one Logistic Regression per author (authentic vs impersonator) and
computes a continuous similarity score for real, V1‑generated, and V2‑generated
poems — "how strongly does the verifier believe this poem is authentic?"

Outputs per language → outputs/{arabic,spanish,italian}/
  verifier_results.csv        per-author similarity means + pass rates
  verifier_plots.png          overlapping histograms (real / V1 / V2 / random)
"""

import os, sys, random
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from datasets import load_dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import preprocessor

HF_DS = {
    "arabic":  "zaghloul2012/poetry-stylometry-ar",
    "spanish": "zaghloul2012/poetry-stylometry-es",
    "italian": "zaghloul2012/poetry-stylometry-it",
}
PP = {"arabic": preprocessor.preprocess_arabic,
      "spanish": preprocessor.preprocess_spanish,
      "italian": preprocessor.preprocess_italian}
CHUNK_CFG = {"arabic": (125, 62, 50), "spanish": (150, None, 75), "italian": (150, None, 75)}

GEN_PATHS = {
    "Finetuned (Ours)": "synth_data/finetuned_llama_v1.csv",
    "Gemini":            "synth_data/gemini_merged.csv",
    "Llama 3.2 Instruct":    "synth_data/Llama-3.2-Instructed_merged.csv",
    "Llama 3.1 Base":    "synth_data/Llama-3.1-8B_merged.csv",
}

SEED = 42
random.seed(SEED); np.random.seed(SEED)


def chunk_text(text, sz, st, mw):
    """Split normalised text into overlapping word windows."""
    words = text.split()
    if len(words) < mw:
        return [" ".join(words)] if words else [""]
    chunks = []
    for i in range(0, len(words) - sz + 1, st):
        chunks.append(" ".join(words[i:i + sz]))
    return chunks or [" ".join(words)]


def poem_similarity(poem_text, pp, sz, st, mw, vecs, verifier):
    """Chunk a poem, transform through vectorisers, return mean verifier probability."""
    clean = pp(str(poem_text)) if poem_text and str(poem_text).strip() else ""
    if not clean:
        return 0.0
    chunks = chunk_text(clean, sz, st, mw)
    texts = [c for c in chunks if c.strip()]
    if not texts:
        return 0.0
    X = hstack([vecs["mfw"].transform(texts),
                vecs["char"].transform(texts),
                vecs["word"].transform(texts)])
    probs = verifier.predict_proba(X)[:, 1]
    return float(np.mean(probs))


def evaluate_language(lang):
    print(f"\n{'='*50}\n  {lang.upper()}\n{'='*50}")

    pp = PP[lang]
    sz, st, mw = CHUNK_CFG[lang]
    if st is None:
        st = sz

    # ── Load real train / test ────────────────────────────────────────
    ds = load_dataset(HF_DS[lang])
    def to_df(d):
        df = pd.DataFrame(d)
        if "author" not in df.columns and "label" in df.columns:
            df = df.rename(columns={"label": "author"})
        df = df[df["text"].notna()]
        df["text"] = df["text"].astype(str).str.strip()
        df = df[df["text"] != ""]
        df["author"] = df["author"].apply(lambda x: preprocessor.map_author(str(x).strip(), lang))
        df["clean"] = df["text"].apply(pp)
        df = df[df["clean"].astype(str).str.strip() != ""]
        return df

    df_train = to_df(ds["train"])
    df_test  = to_df(ds["test"])

    # Chunk for training
    tr_rows = []
    for _, row in df_train.iterrows():
        for ch in chunk_text(row["clean"], sz, st, mw):
            tr_rows.append({"author": row["author"], "text": ch})
    df_tr_c = pd.DataFrame(tr_rows)

    # ── TF‑IDF features ──────────────────────────────────────────────
    mfw  = TfidfVectorizer(analyzer="word", max_features=300, sublinear_tf=True)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=3000, sublinear_tf=True)
    word = TfidfVectorizer(analyzer="word", ngram_range=(1, 3), max_features=3000, sublinear_tf=True)
    X_tr = hstack([mfw.fit_transform(df_tr_c["text"]),
                   char.fit_transform(df_tr_c["text"]),
                   word.fit_transform(df_tr_c["text"])])
    vecs = {"mfw": mfw, "char": char, "word": word}
    authors = sorted(df_tr_c["author"].unique())
    print(f"  Authors: {authors}")

    # ── Main classifier (multi‑class) ─────────────────────────────────
    clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED, C=1.0)
    clf.fit(X_tr, df_tr_c["author"].values)
    # Real test accuracy (chunk level)
    te_rows = []
    for _, row in df_test.iterrows():
        for ch in chunk_text(row["clean"], sz, st, mw):
            te_rows.append({"author": row["author"], "text": ch})
    df_te_c = pd.DataFrame(te_rows)
    X_te = hstack([mfw.transform(df_te_c["text"]), char.transform(df_te_c["text"]), word.transform(df_te_c["text"])])
    acc = accuracy_score(df_te_c["author"], clf.predict(X_te))
    print(f"  Multi‑class accuracy (real test): {acc:.4f}")

    # ── Binary verifiers (one per author) ────────────────────────────
    verifiers = {}
    for author in authors:
        y_tr = (df_tr_c["author"] == author).astype(int).values
        v = LogisticRegression(max_iter=2000, random_state=SEED)
        v.fit(X_tr, y_tr)
        verifiers[author] = v
        # AUC on real test
        y_te = (df_te_c["author"] == author).astype(int).values
        auc = roc_auc_score(y_te, v.predict_proba(X_te)[:, 1])
        print(f"  Verifier {author:30s}  AUC = {auc:.4f}")

    # ── Score real test poems (poem level) ───────────────────────────
    def score_dataset(df, label, verifier_map):
        scores = []
        for _, row in df.iterrows():
            a = row["author"]
            if a not in verifier_map:
                scores.append(0.0)
                continue
            sim = poem_similarity(row["text"], pp, sz, st, mw, vecs, verifier_map[a])
            scores.append({"author": a, "set": label, "similarity": sim})
        return scores

    all_scores = []

    # Real test
    real_scores = score_dataset(df_test, "Real Test", verifiers)
    all_scores.extend(real_scores)

    # All synthetic sets
    gen_dfs = {}
    for name, path in GEN_PATHS.items():
        df = pd.read_csv(path)
        df = df[df["language"] == lang].copy()
        df = df[df["generated_text"].notna()]
        df["text"] = df["generated_text"].astype(str).str.strip()
        df = df[df["text"] != ""]
        df["author"] = df["author"].apply(lambda x: preprocessor.map_author(str(x).strip(), lang))
        gen_dfs[name] = df
        scores = score_dataset(df, name, verifiers)
        all_scores.extend(scores)
        print(f"  {name:20s}: {len(df)} poems → {len(scores)} scores")

    # Random baseline — shuffle labels of first available synth set
    rng = random.Random(SEED)
    first_synth = next(iter(gen_dfs.values()), pd.DataFrame())
    if not first_synth.empty:
        shuffled = first_synth.copy()
        shuffled["author"] = rng.sample(list(shuffled["author"]), len(shuffled))
        rnd_scores = score_dataset(shuffled, "Random Baseline", verifiers)
        all_scores.extend(rnd_scores)

    df_scores = pd.DataFrame(all_scores)

    # ── Per-author summary ───────────────────────────────────────────
    synth_names = list(GEN_PATHS.keys())
    all_set_names = ["Real Test"] + synth_names + ["Random Baseline"]

    results = []
    for author in authors:
        row = {"language": lang, "author": author}
        for sn in all_set_names:
            sub = df_scores[(df_scores["author"] == author) & (df_scores["set"] == sn)]
            row[sn] = round(sub["similarity"].mean(), 4) if not sub.empty else None
        # Gaps vs real
        real_mean = row.get("Real Test") or 0
        for sn in synth_names:
            gen_mean = row.get(sn)
            if gen_mean is not None and real_mean:
                row[f"gap_{sn}"] = round(real_mean - gen_mean, 4)
        # Pass rates
        real_sub = df_scores[(df_scores["author"] == author) & (df_scores["set"] == "Real Test")]
        if not real_sub.empty:
            real_med = real_sub["similarity"].median()
            for sn in synth_names:
                gen_sub = df_scores[(df_scores["author"] == author) & (df_scores["set"] == sn)]
                if not gen_sub.empty:
                    row[f"pass_{sn}"] = round((gen_sub["similarity"] >= real_med).mean(), 4)
        results.append(row)

    df_results = pd.DataFrame(results)

    # ── Plot: grouped bar chart of means ──────────────────────────────
    fig, ax = plt.subplots(figsize=(min(2.5 * len(all_set_names), 16), 5))
    sets = all_set_names
    colors = ["#2c7bb6"] + ["#d7191c", "#ff7f00", "#4daf4a", "#9467bd"][:len(synth_names)] + ["#999999"]
    n_sets = len(sets)
    w = min(0.8 / n_sets, 0.18)

    # Per-author bars + one extra column for language average
    n_cols = len(authors) + 1
    x = np.arange(n_cols)

    for j, (sn, color) in enumerate(zip(sets, colors)):
        vals = [df_scores[(df_scores["author"] == a) & (df_scores["set"] == sn)]["similarity"].mean()
                for a in authors]
        # Add language-wide average as last bar
        avg_val = df_scores[df_scores["set"] == sn]["similarity"].mean()
        vals.append(avg_val)
        offset = (j - (n_sets - 1) / 2) * w
        bars = ax.bar(x + offset, vals, w, color=color, edgecolor="white", label=sn)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.015,
                    f'{val:.2f}', ha='center', fontsize=5.5, fontweight='bold', color=color)

    labels = authors + ["AVERAGE"]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8, rotation=15, ha='right')
    # Style the AVERAGE label differently
    for label in ax.get_xticklabels():
        if label.get_text() == "AVERAGE":
            label.set_fontweight("bold")
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Mean Verifier Probability")
    ax.set_title(f"{lang.upper()} — Author Verifier Similarity", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(axis='y', alpha=0.3)

    out_dir = f"outputs/{lang}"
    os.makedirs(out_dir, exist_ok=True)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/verifier_plots.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → {out_dir}/verifier_plots.png")

    # ── Second figure: language average across authors ─────────────────
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    avg_vals = [df_scores[df_scores["set"] == sn]["similarity"].mean() for sn in all_set_names]
    bars2 = ax2.bar(range(len(all_set_names)), avg_vals, color=colors, edgecolor="white")
    for bar, val, color in zip(bars2, avg_vals, colors):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.015,
                f'{val:.3f}', ha='center', fontsize=10, fontweight='bold', color=color)
    ax2.set_xticks(range(len(all_set_names)))
    ax2.set_xticklabels([n.replace(" ", "\n") for n in all_set_names], fontsize=8)
    ax2.set_ylim(0, 1.1)
    ax2.set_ylabel("Mean Verifier Probability")
    ax2.set_title(f"{lang.upper()} — Average Similarity Across Authors", fontsize=11, fontweight="bold")
    ax2.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/verifier_avg.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → {out_dir}/verifier_avg.png")

    df_results.to_csv(f"{out_dir}/verifier_results.csv", index=False)
    print(f"  → {out_dir}/verifier_results.csv")
    return df_results, df_scores


# ══════════════════════════════════════════════════════════════════

all_results = []
for lang in ["arabic", "spanish", "italian"]:
    df_res, df_scores = evaluate_language(lang)
    all_results.append(df_res)

# ── Print summary ──────────────────────────────────────────────────
print(f"\n{'='*70}")
print("  VERIFIER SUMMARY — Mean Similarity (higher = more convincing)")
print(f"{'='*70}")
for lang, df_res in zip(["arabic", "spanish", "italian"], all_results):
    print(f"\n  --- {lang.upper()} ---")
    synth_names = list(GEN_PATHS.keys())
    for _, row in df_res.iterrows():
        real_m = row.get("Real Test", 0) or 0
        parts = [f"real={real_m:.3f}"]
        for sn in synth_names:
            gm = row.get(sn, 0) or 0
            gap = row.get(f"gap_{sn}", 0) or 0
            parts.append(f"{sn}={gm:.3f} (gap={gap:+.3f})")
        rnd_m = row.get("Random Baseline", 0) or 0
        parts.append(f"rnd={rnd_m:.3f}")
        print(f"  {row['author']:30s}  {'  '.join(parts)}")

print("\n✓ Done.")

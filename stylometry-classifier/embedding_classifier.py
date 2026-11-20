"""
stylometry-classifier/embedding_classifier.py — Embedding‑Based Stylometry
============================================================================
Uses sentence-transformers/all-MiniLM-L6-v2 to encode poems into 384‑dim
semantic embeddings, then trains an SVM on them.  Evaluates on real test
data and fine‑tuned generated poems.

Compares how well *semantic* features (embeddings) detect author style
versus the *surface‑level* TF‑IDF approach used in the main classifier.

Outputs:
  outputs/embedding_eval_summary.csv   accuracy table
  outputs/embedding_plots.png          confusion matrices
"""

import os, sys
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, confusion_matrix,
    precision_recall_fscore_support,
)
from sentence_transformers import SentenceTransformer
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

SYNTH_PATH = "synth_data/finetuned_llama_v1.csv"
SAVE_DIR = "outputs"
os.makedirs(SAVE_DIR, exist_ok=True)
SEED = 42
np.random.seed(SEED)

print("Loading embedding model …")
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
MAX_TOKENS = 450  # leave headroom for special tokens


def embed_text(text, pp):
    """Clean and embed one poem.  Truncates very long texts."""
    clean = pp(str(text))
    # Approximate truncation to MAX_TOKENS words (rough proxy for token count)
    words = clean.split()
    if len(words) > MAX_TOKENS:
        clean = " ".join(words[:MAX_TOKENS])
    return model.encode(clean, normalize_embeddings=True)


def evaluate_language(lang):
    print(f"\n{'='*50}\n  {lang.upper()}\n{'='*50}")

    pp = PP[lang]

    # ── Load data ──────────────────────────────────────────────────
    ds = load_dataset(HF_DS[lang])
    train_ds, val_ds, test_ds = ds["train"], ds["val"], ds["test"]

    def to_df(d):
        df = pd.DataFrame(d)
        if "author" not in df.columns and "label" in df.columns:
            df = df.rename(columns={"label": "author"})
        df = df[df["text"].notna()]
        df["text"] = df["text"].astype(str).str.strip()
        df = df[df["text"] != ""]
        df["author"] = df["author"].apply(lambda x: preprocessor.map_author(str(x).strip(), lang))
        return df

    df_train = to_df(train_ds)
    df_val   = to_df(val_ds)
    df_test  = to_df(test_ds)

    print(f"  Train: {len(df_train)}, Val: {len(df_val)}, Test: {len(df_test)}")

    # ── Embed ──────────────────────────────────────────────────────
    print("  Embedding …")
    X_train = np.vstack([embed_text(t, pp) for t in df_train["text"]])
    X_val   = np.vstack([embed_text(t, pp) for t in df_val["text"]])
    X_test  = np.vstack([embed_text(t, pp) for t in df_test["text"]])

    # ── Train SVM ──────────────────────────────────────────────────
    clf = LinearSVC(max_iter=5000, class_weight="balanced", random_state=SEED, C=1.0, dual=False)
    clf.fit(X_train, df_train["author"].values)
    print(f"  Classes: {list(clf.classes_)}")

    # ── Validate ───────────────────────────────────────────────────
    val_acc = accuracy_score(df_val["author"], clf.predict(X_val))
    test_acc = accuracy_score(df_test["author"], clf.predict(X_test))
    print(f"  Val: {val_acc:.4f}  Test (real): {test_acc:.4f}")

    # ── Generated test ─────────────────────────────────────────────
    df_gen = pd.read_csv(SYNTH_PATH)
    df_gen = df_gen[df_gen["language"] == lang].copy()
    df_gen = df_gen[df_gen["generated_text"].notna()]
    df_gen = df_gen.rename(columns={"generated_text": "text"})
    df_gen["author"] = df_gen["author"].apply(lambda x: preprocessor.map_author(str(x).strip(), lang))
    print(f"  Generated: {len(df_gen)}")

    X_gen = np.vstack([embed_text(t, pp) for t in df_gen["text"]])
    gen_acc = accuracy_score(df_gen["author"], clf.predict(X_gen))
    print(f"  Generated accuracy: {gen_acc:.4f}")

    # ── Per‑class metrics ──────────────────────────────────────────
    results = []
    for name, df, X in [("Real Test", df_test, X_test), ("Generated (Ours)", df_gen, X_gen)]:
        y_pred = clf.predict(X)
        cm = confusion_matrix(df["author"], y_pred, labels=clf.classes_)
        prec, rec, f1, _ = precision_recall_fscore_support(
            df["author"], y_pred, labels=clf.classes_, zero_division=0)
        results.append({
            "language": lang, "test_set": name,
            "accuracy": round(accuracy_score(df["author"], y_pred), 4),
            "n_samples": len(df),
        })
        for i, a in enumerate(clf.classes_):
            results.append({
                "language": lang, "test_set": name, "author": a,
                "precision": round(prec[i], 4), "recall": round(rec[i], 4),
                "f1": round(f1[i], 4),
            })
    return results, clf, X_test, X_gen, df_test, df_gen


# ══════════════════════════════════════════════════════════════════

all_results = []
for lang in ["arabic", "spanish", "italian"]:
    res, clf, X_test, X_gen, df_test, df_gen = evaluate_language(lang)
    all_results.extend(res)

df_results = pd.DataFrame(all_results)

# ── Print summary ──────────────────────────────────────────────────
print(f"\n{'='*60}")
print("  SUMMARY — Embedding‑Based Classifier (all‑MiniLM‑L6‑v2)")
print(f"{'='*60}")
accs = df_results[df_results["author"].isna()]  # rows with accuracy only
header = f"  {'Test Set':20s}"
for l in ["arabic", "spanish", "italian"]:
    header += f"  {l:>8s}"
print(header + "\n  " + "-"*50)
for sn in accs["test_set"].unique():
    row = f"  {sn:20s}"
    for l in ["arabic", "spanish", "italian"]:
        v = accs[(accs["language"] == l) & (accs["test_set"] == sn)]["accuracy"]
        row += f"  {v.values[0]:>8.4f}" if not v.empty else "       —"
    print(row)

accs.to_csv(f"{SAVE_DIR}/embedding_eval_summary.csv", index=False)
print(f"\nSaved → {SAVE_DIR}/embedding_eval_summary.csv")
print("\n✓ Done.")

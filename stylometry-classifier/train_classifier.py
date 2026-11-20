"""
train_classifier.py — Multilingual Stylometric Classifier (SVM)
=================================================================
Trains one LinearSVC per language (Arabic, Spanish, Italian) using
three TF-IDF feature sets:

  1. Most Frequent Words (top 300)
  2. Character n-grams  (3–5)
  3. Word n-grams       (1–3)

Adds external distractor authors from public poetry datasets to
make the stylometric task genuinely discriminative (6‑class).

Data: HuggingFace Hub  `zaghloul2012/poetry-stylometry-{ar,es,it}`
Preprocessing: imports from `preprocessor.py`
Extra authors:  imports from `add_authors.py`

Outputs per language:
  classifier_eval_results.csv    accuracy, per-class F1
  classifier_eval_plots.png      confusion matrices + F1 heatmaps
  models/{lang}_svm.joblib       saved SVM
  models/{lang}_vectorizers.joblib  saved vectorizers
"""

import csv
import os
import random

import joblib
import numpy as np
import pandas as pd
from datasets import Dataset, concatenate_datasets, load_dataset
from huggingface_hub import login
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.svm import LinearSVC

import preprocessor
import add_authors

# ═══════════════════════════════════════════════════════════════════════════
#  CONFIG
# ═══════════════════════════════════════════════════════════════════════════

DATASETS = {
    "arabic":  "zaghloul2012/poetry-stylometry-ar",
    "spanish": "zaghloul2012/poetry-stylometry-es",
    "italian": "zaghloul2012/poetry-stylometry-it",
}

PREPROCESSORS = {
    "arabic":  preprocessor.preprocess_arabic,
    "spanish": preprocessor.preprocess_spanish,
    "italian": preprocessor.preprocess_italian,
}

CHUNK_CONFIG = {
    "arabic":  {"chunk_size": 125, "stride": 62, "min_words": 50},
    "spanish": {"chunk_size": 150, "stride": None, "min_words": 75},
    "italian": {"chunk_size": 150, "stride": None, "min_words": 75},
}

FEATURE_CONFIG = {
    "mfw_top_n":      300,
    "char_ngrams":    (3, 5),
    "char_max_feat":  3000,
    "word_ngrams":    (1, 3),
    "word_max_feat":  3000,
    "mfw_max_feat":   300,
}

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

SAVE_DIR = "models"
RESULTS_DIR = "outputs"
os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

if os.environ.get("HF_TOKEN"):
    login(token=os.environ["HF_TOKEN"], add_to_git_credential=False)

# ═══════════════════════════════════════════════════════════════════════════
#  Helpers
# ═══════════════════════════════════════════════════════════════════════════

def chunk_dataset(df: pd.DataFrame, lang: str) -> pd.DataFrame:
    """Apply language-specific chunking to each row."""
    cfg = CHUNK_CONFIG[lang]
    chunked = []
    for _, row in df.iterrows():
        for chunk in preprocessor.chunk_text(row["clean"], **cfg):
            chunked.append({"author": row["author"], "text": chunk})
    return pd.DataFrame(chunked)


def prepare_features(train_texts, val_texts, test_texts):
    """Fit three TF-IDF vectorizers on train only, transform all splits."""
    fc = FEATURE_CONFIG

    mfw_vec = TfidfVectorizer(
        analyzer="word", max_features=fc["mfw_max_feat"],
        sublinear_tf=True,
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb", ngram_range=fc["char_ngrams"],
        max_features=fc["char_max_feat"], sublinear_tf=True,
    )
    word_vec = TfidfVectorizer(
        analyzer="word", ngram_range=fc["word_ngrams"],
        max_features=fc["word_max_feat"], sublinear_tf=True,
    )

    X_train_mfw  = mfw_vec.fit_transform(train_texts)
    X_train_char = char_vec.fit_transform(train_texts)
    X_train_word = word_vec.fit_transform(train_texts)
    X_train = hstack([X_train_mfw, X_train_char, X_train_word])

    X_val_mfw  = mfw_vec.transform(val_texts)
    X_val_char = char_vec.transform(val_texts)
    X_val_word = word_vec.transform(val_texts)
    X_val = hstack([X_val_mfw, X_val_char, X_val_word])

    X_test_mfw  = mfw_vec.transform(test_texts)
    X_test_char = char_vec.transform(test_texts)
    X_test_word = word_vec.transform(test_texts)
    X_test = hstack([X_test_mfw, X_test_char, X_test_word])

    vecs = {"mfw": mfw_vec, "char": char_vec, "word": word_vec}
    return X_train, X_val, X_test, vecs


# ═══════════════════════════════════════════════════════════════════════════
#  Train & evaluate one language
# ═══════════════════════════════════════════════════════════════════════════

def train_and_eval(lang: str):
    print(f"\n{'=' * 70}")
    print(f"  {lang.upper()}")
    print(f"{'=' * 70}")

    # ── 1. Load HF dataset ──────────────────────────────────────────
    ds = load_dataset(DATASETS[lang])
    train_ds = ds["train"]
    val_ds   = ds["val"]
    test_ds  = ds["test"]
    print(f"  Original — train: {len(train_ds):>4d}  val: {len(val_ds):>4d}  test: {len(test_ds):>4d}")

    # ── 2. Add external distractor authors (train only) ─────────────
    extra = add_authors.add_external_authors(lang)
    if extra is not None:
        train_ds = concatenate_datasets([train_ds, extra])
        print(f"  After merge — train: {len(train_ds)}")

    # ── 3. Convert to DataFrame for easier processing ───────────────
    df_train = pd.DataFrame(train_ds)
    df_val   = pd.DataFrame(val_ds)
    df_test  = pd.DataFrame(test_ds)

    # Ensure "author" column exists (Spanish HF used "label" originally)
    if "author" not in df_train.columns and "label" in df_train.columns:
        df_train = df_train.rename(columns={"label": "author"})
    if "author" not in df_val.columns and "label" in df_val.columns:
        df_val = df_val.rename(columns={"label": "author"})
    if "author" not in df_test.columns and "label" in df_test.columns:
        df_test = df_test.rename(columns={"label": "author"})

    # Map author names to canonical form
    df_train["author"] = df_train["author"].apply(
        lambda x: preprocessor.map_author(str(x), lang))
    df_val["author"] = df_val["author"].apply(
        lambda x: preprocessor.map_author(str(x), lang))
    df_test["author"] = df_test["author"].apply(
        lambda x: preprocessor.map_author(str(x), lang))

    print("\n  Train author distribution:")
    vc = df_train["author"].value_counts()
    for a, c in vc.items():
        print(f"    {a:30s}: {c:>4d}")

    # ── 4. Preprocess ──────────────────────────────────────────────
    pp = PREPROCESSORS[lang]
    df_train["clean"] = df_train["text"].apply(pp)
    df_val["clean"]   = df_val["text"].apply(pp)
    df_test["clean"]  = df_test["text"].apply(pp)

    # ── 5. Chunk ───────────────────────────────────────────────────
    df_train_c = chunk_dataset(df_train, lang)
    df_val_c   = chunk_dataset(df_val,   lang)
    df_test_c  = chunk_dataset(df_test,  lang)
    print(f"  After chunking — train: {len(df_train_c):>4d}  "
          f"val: {len(df_val_c):>4d}  test: {len(df_test_c):>4d}")

    # ── 6. Features ────────────────────────────────────────────────
    X_train, X_val, X_test, vectorizers = prepare_features(
        df_train_c["text"].values,
        df_val_c["text"].values,
        df_test_c["text"].values,
    )
    print(f"  Feature dim: {X_train.shape[1]}")

    # ── 7. Train SVM ──────────────────────────────────────────────
    clf = LinearSVC(
        max_iter=5000, class_weight="balanced", random_state=SEED,
        C=1.0, dual=False,
    )
    clf.fit(X_train, df_train_c["author"].values)
    print(f"  SVM fitted — {len(clf.classes_)} classes")

    # ── 8. Evaluate ────────────────────────────────────────────────
    y_val_pred  = clf.predict(X_val)
    y_test_pred = clf.predict(X_test)
    y_val_true  = df_val_c["author"].values
    y_test_true = df_test_c["author"].values

    val_acc  = accuracy_score(y_val_true,  y_val_pred)
    test_acc = accuracy_score(y_test_true, y_test_pred)

    print(f"\n  Val  accuracy: {val_acc:.4f}")
    print(f"  Test accuracy: {test_acc:.4f}")

    print(f"\n  ── Test Classification Report ──")
    print(classification_report(y_test_true, y_test_pred))

    # Per-class metrics for results table
    classes = sorted(set(y_test_true))
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_test_true, y_test_pred, labels=classes, zero_division=0)

    # ── 9. Save model ──────────────────────────────────────────────
    joblib.dump(clf, os.path.join(SAVE_DIR, f"{lang}_svm.joblib"))
    joblib.dump(vectorizers, os.path.join(SAVE_DIR, f"{lang}_vectorizers.joblib"))
    print(f"  Saved → {SAVE_DIR}/{lang}_svm.joblib, {lang}_vectorizers.joblib")

    # ── 10. Return results for summary ─────────────────────────────
    results = []
    for i, author in enumerate(classes):
        results.append({
            "language": lang,
            "author": author,
            "precision": round(prec[i], 4),
            "recall": round(rec[i], 4),
            "f1": round(f1[i], 4),
        })

    return {
        "language": lang,
        "val_accuracy": round(val_acc, 4),
        "test_accuracy": round(test_acc, 4),
        "n_classes": len(classes),
        "n_train": len(df_train_c),
        "n_val": len(df_val_c),
        "n_test": len(df_test_c),
        "feature_dim": X_train.shape[1],
        "per_class": results,
        "y_test_true": y_test_true,
        "y_test_pred": y_test_pred,
        "classes": classes,
        "y_val_true": y_val_true,
        "y_val_pred": y_val_pred,
    }


# ═══════════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════════

all_results = []
all_meta = []
for lang in ["arabic", "spanish", "italian"]:
    try:
        res = train_and_eval(lang)
        all_results.append(res)
        all_meta.extend(res["per_class"])
    except Exception as e:
        print(f"\n  ✗ {lang.upper()} FAILED: {e}")

# ── Summary ──────────────────────────────────────────────────────────

print(f"\n{'=' * 70}")
print("  SUMMARY — Test Accuracy")
print(f"{'=' * 70}")
print(f"  {'Language':<10s}  {'Val':>6s}  {'Test':>6s}  {'Classes':>7s}  {'Features':>8s}")
print(f"  {'-' * 45}")
for r in all_results:
    print(f"  {r['language']:<10s}  {r['val_accuracy']:>6.4f}  {r['test_accuracy']:>6.4f}  "
          f"{r['n_classes']:>7d}  {r['feature_dim']:>8d}")

# Save per-class results
df_per_class = pd.DataFrame(all_meta)
df_per_class.to_csv(os.path.join(RESULTS_DIR, "classifier_eval_results.csv"), index=False)
print(f"\nPer-class results saved → {RESULTS_DIR}/classifier_eval_results.csv")

# Save summary
pd.DataFrame([{
    "language": r["language"],
    "val_accuracy": r["val_accuracy"],
    "test_accuracy": r["test_accuracy"],
    "n_classes": r["n_classes"],
    "n_train_chunks": r["n_train"],
    "n_test_chunks": r["n_test"],
    "feature_dim": r["feature_dim"],
} for r in all_results]).to_csv(os.path.join(RESULTS_DIR, "classifier_summary.csv"), index=False)

# ═══════════════════════════════════════════════════════════════════════════
#  PLOTS
# ═══════════════════════════════════════════════════════════════════════════

import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Stylometric Classifier — SVM (LinearSVC)\nConfusion Matrices — Test Set",
             fontsize=13, fontweight="bold")

for idx, res in enumerate(all_results):
    ax = axes[idx]
    cm = confusion_matrix(res["y_test_true"], res["y_test_pred"], labels=res["classes"])
    short = [c.split()[-1] if len(c.split()) > 1 else c for c in res["classes"]]
    ax.imshow(cm, cmap="Blues", aspect="auto")
    for i in range(len(short)):
        for j in range(len(short)):
            val = cm[i, j]
            color = "white" if val > cm.max() / 2 else "black"
            ax.text(j, i, str(val), ha="center", va="center", fontsize=7, fontweight="bold", color=color)
    ax.set_xticks(range(len(short)))
    ax.set_xticklabels(short, fontsize=6, rotation=30, ha="right")
    ax.set_yticks(range(len(short)))
    ax.set_yticklabels(short, fontsize=6)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{res['language'].upper()} (acc={res['test_accuracy']:.3f})", fontsize=10)

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "classifier_eval_plots.png"), dpi=150, bbox_inches="tight")
print(f"Plots saved → {RESULTS_DIR}/classifier_eval_plots.png")
print("\nDone.")

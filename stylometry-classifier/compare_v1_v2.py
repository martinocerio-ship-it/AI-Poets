"""
stylometry-classifier/compare_v1_v2.py — V1 vs V2 Mimicry Comparison
=======================================================================
Trains a 3‑class SVM per language and evaluates on three test sets:
  • Real Test      — baseline (HF dataset)
  • V1 Generated   — old fine‑tuned model (overfit, 02_train_peft.py)
  • V2 Generated   — new fine‑tuned model (regularised)

Side‑by‑side accuracy comparison shows whether the anti‑overfitting
measures (r=8, dropout=0.1, lr=1e-4, 2 epochs) improved or hurt
stylometric mimicry.

Outputs:
  outputs/v1_v2_summary.csv
  outputs/v1_v2_plots.png
"""

import os, sys
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, confusion_matrix,
    precision_recall_fscore_support,
)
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

TEST_SETS = {
    "V1 Generated": "finetune_res_v1/generated_poems.csv",
    "V2 Generated": "finetune_res_v2/generated_poems.csv",
}
SAVE_DIR = "outputs"
os.makedirs(SAVE_DIR, exist_ok=True)
SEED = 42
np.random.seed(SEED)


def chunk_and_vec(df, lang, vecs):
    """Preprocess, chunk, and transform through fitted vectorisers."""
    sz, st, mw = CHUNK_CFG[lang]
    if st is None:
        st = sz
    pp = PP[lang]
    chunks = []
    for _, row in df.iterrows():
        clean = pp(str(row["text"]))
        words = clean.split()
        if len(words) < mw:
            chunks.append(" ".join(words))
        else:
            for i in range(0, len(words) - sz + 1, st):
                chunks.append(" ".join(words[i:i + sz]))
            if (len(words) - sz) % st != 0 and (len(words) - sz) // st <= 0:
                chunks.append(" ".join(words))
    texts = [c for c in chunks if c.strip()]
    X = hstack([vecs["mfw"].transform(texts),
                vecs["char"].transform(texts),
                vecs["word"].transform(texts)])
    return X


def evaluate_language(lang):
    print(f"\n{'='*50}\n  {lang.upper()}\n{'='*50}")

    pp = PP[lang]

    # ── Load train / val / real test ────────────────────────────────
    ds = load_dataset(HF_DS[lang])
    train_ds, val_ds, test_ds = ds["train"], ds["val"], ds["test"]

    def to_df(d):
        df = pd.DataFrame(d)
        if "author" not in df.columns and "label" in df.columns:
            df = df.rename(columns={"label": "author"})
        df = df[df["text"].notna()]
        df = df[df["text"].astype(str).str.strip() != ""]
        df["author"] = df["author"].apply(lambda x: preprocessor.map_author(str(x).strip(), lang))
        df["clean"] = df["text"].apply(pp)
        df = df[df["clean"].astype(str).str.strip() != ""]
        return df

    df_train = to_df(train_ds)
    df_val   = to_df(val_ds)
    df_test  = to_df(test_ds)

    # Chunk train/val/test
    sz, st, mw = CHUNK_CFG[lang]
    if st is None:
        st = sz

    def chunk_df(df):
        chunks = []
        for _, row in df.iterrows():
            words = row["clean"].split()
            if len(words) < mw:
                chunks.append({"author": row["author"], "text": " ".join(words)})
            else:
                for i in range(0, len(words) - sz + 1, st):
                    chunks.append({"author": row["author"], "text": " ".join(words[i:i + sz])})
        return pd.DataFrame(chunks)

    tr_c = chunk_df(df_train)
    va_c = chunk_df(df_val)
    te_c = chunk_df(df_test)
    print(f"  Chunks — train: {len(tr_c)}, val: {len(va_c)}, test: {len(te_c)}")

    # ── Features + train ────────────────────────────────────────────
    mfw  = TfidfVectorizer(analyzer="word", max_features=300, sublinear_tf=True)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=3000, sublinear_tf=True)
    word = TfidfVectorizer(analyzer="word", ngram_range=(1, 3), max_features=3000, sublinear_tf=True)

    X_tr = hstack([mfw.fit_transform(tr_c["text"]), char.fit_transform(tr_c["text"]), word.fit_transform(tr_c["text"])])
    clf = LinearSVC(max_iter=5000, class_weight="balanced", random_state=SEED, C=1.0, dual=False)
    clf.fit(X_tr, tr_c["author"])
    vecs = {"mfw": mfw, "char": char, "word": word}

    val_acc = accuracy_score(va_c["author"], clf.predict(
        hstack([mfw.transform(va_c["text"]), char.transform(va_c["text"]), word.transform(va_c["text"])])))
    test_acc = accuracy_score(te_c["author"], clf.predict(
        hstack([mfw.transform(te_c["text"]), char.transform(te_c["text"]), word.transform(te_c["text"])])))
    print(f"  Val: {val_acc:.4f}  Test (real): {test_acc:.4f}  Classes: {list(clf.classes_)}")

    # ── Load generated data ─────────────────────────────────────────
    results = []
    per_class = []

    # Real test
    for set_name, test_df in [("Real Test", te_c)]:
        X = hstack([mfw.transform(test_df["text"]), char.transform(test_df["text"]), word.transform(test_df["text"])])
        y_pred = clf.predict(X)
        acc = accuracy_score(test_df["author"], y_pred)
        prec, rec, f1, _ = precision_recall_fscore_support(
            test_df["author"], y_pred, labels=clf.classes_, zero_division=0)
        results.append({"language": lang, "test_set": set_name, "accuracy": round(acc, 4)})
        for i, a in enumerate(clf.classes_):
            per_class.append({"language": lang, "test_set": set_name, "author": a,
                              "precision": round(prec[i], 4), "recall": round(rec[i], 4), "f1": round(f1[i], 4)})
        print(f"  {set_name:20s}: {acc:.4f}")

    # V1 / V2 generated
    for set_name, path in TEST_SETS.items():
        df = pd.read_csv(path)
        df = df[df["language"] == lang].copy()
        df = df[df["generated_text"].notna()]
        df = df.rename(columns={"generated_text": "text"})
        df["author"] = df["author"].apply(lambda x: preprocessor.map_author(str(x).strip(), lang))
        df["clean"] = df["text"].apply(pp)
        df_c = chunk_df(df)
        if df_c.empty:
            print(f"  {set_name:20s}: EMPTY")
            continue
        X = hstack([mfw.transform(df_c["text"]), char.transform(df_c["text"]), word.transform(df_c["text"])])
        y_pred = clf.predict(X)
        acc = accuracy_score(df_c["author"], y_pred)
        prec, rec, f1, _ = precision_recall_fscore_support(
            df_c["author"], y_pred, labels=clf.classes_, zero_division=0)
        results.append({"language": lang, "test_set": set_name, "accuracy": round(acc, 4)})
        for i, a in enumerate(clf.classes_):
            per_class.append({"language": lang, "test_set": set_name, "author": a,
                              "precision": round(prec[i], 4), "recall": round(rec[i], 4), "f1": round(f1[i], 4)})
        print(f"  {set_name:20s}: {acc:.4f}  ({len(df_c)} chunks)")

    return results, per_class, clf, vecs


# ══════════════════════════════════════════════════════════════════

all_res, all_pc = [], []
lang_clf = {}

for lang in ["arabic", "spanish", "italian"]:
    res, pc, clf, vecs = evaluate_language(lang)
    all_res.extend(res)
    all_pc.extend(pc)
    lang_clf[lang] = (clf, vecs)

df_res = pd.DataFrame(all_res)
df_pc  = pd.DataFrame(all_pc)

# ── Print summary ──────────────────────────────────────────────────

print(f"\n{'='*70}")
print("  V1 vs V2 — Stylometric Mimicry Accuracy")
print(f"{'='*70}")
header = f"  {'Test Set':20s}"
for l in ["arabic", "spanish", "italian"]:
    header += f"  {l:>8s}"
print(header + "\n  " + "-"*50)
for sn in df_res["test_set"].unique():
    row = f"  {sn:20s}"
    for l in ["arabic", "spanish", "italian"]:
        v = df_res[(df_res["language"] == l) & (df_res["test_set"] == sn)]["accuracy"]
        row += f"  {v.values[0]:>8.4f}" if not v.empty else "       —"
    print(row)

# Show V2 vs V1 gap
print(f"\n  V2 − V1 Gap")
print(f"  {'Language':12s} {'V1':>8s} {'V2':>8s} {'Δ':>8s}")
print(f"  {'-'*38}")
for l in ["arabic", "spanish", "italian"]:
    v1 = df_res[(df_res["language"] == l) & (df_res["test_set"] == "V1 Generated")]["accuracy"].values[0]
    v2 = df_res[(df_res["language"] == l) & (df_res["test_set"] == "V2 Generated")]["accuracy"].values[0]
    print(f"  {l:12s} {v1:>8.4f} {v2:>8.4f} {v2-v1:>+8.4f}")

df_res.to_csv(f"{SAVE_DIR}/v1_v2_summary.csv", index=False)
print(f"\nSaved → {SAVE_DIR}/v1_v2_summary.csv")

# ── Plot ───────────────────────────────────────────────────────────

TEST_NAMES = ["Real Test", "V1 Generated", "V2 Generated"]
COLORS = ["#2c7bb6", "#d7191c", "#ff7f00"]

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("V1 vs V2 — Stylometric Mimicry Comparison\n"
             "V1 (overfit: r=16, lr=2e-4, 3 epochs)  vs  V2 (regularised: r=8, lr=1e-4, 2 epochs)",
             fontsize=12, fontweight="bold")

for idx, lang in enumerate(["arabic", "spanish", "italian"]):
    ax = axes[idx]
    accs = [df_res[(df_res["language"] == lang) & (df_res["test_set"] == n)]["accuracy"].values[0] for n in TEST_NAMES]
    bars = ax.bar(range(3), accs, color=COLORS, edgecolor="white")
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{acc:.3f}', ha='center', fontsize=10, fontweight='bold', color=bar.get_facecolor())
    ax.axhline(y=1/3, color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
    ax.text(2.3, 1/3 + 0.01, '33%', fontsize=7, color='gray')
    ax.set_xticks(range(3))
    ax.set_xticklabels([n.replace(" ", "\n") for n in TEST_NAMES], fontsize=8)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Accuracy")
    ax.set_title(f"{lang.upper()}", fontsize=11, fontweight="bold")
    ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(f"{SAVE_DIR}/v1_v2_plots.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"Plot → {SAVE_DIR}/v1_v2_plots.png")
print("\n✓ Done.")

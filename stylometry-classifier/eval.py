"""
stylometry-classifier/eval.py — Multilingual Mimicry Evaluation (Dual)
=========================================================================
For each language trains two LinearSVC classifiers:

  a) 3‑class  — original authors only  (no distractors)
  b) 6‑class  — original + 3 distractor authors

Both are evaluated on the same five test sets (real + 4 synthetic).
Three plots per language are saved (3‑class, 6‑class, combined).

Outputs:
  outputs/eval_summary.csv
  outputs/eval_results.csv
  outputs/{lang}/eval_plots_{lang}_3class.png
  outputs/{lang}/eval_plots_{lang}_6class.png
  outputs/{lang}/eval_plots_{lang}_combined.png
"""

import os
import sys
from collections import defaultdict, Counter

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from datasets import Dataset, concatenate_datasets, load_dataset
from scipy.sparse import hstack
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, confusion_matrix,
    precision_recall_fscore_support,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import preprocessor
import add_authors

# ═══════════════════════════════════════════════════════════════════════════
#  CONFIG
# ═══════════════════════════════════════════════════════════════════════════

HF_DATASETS = {
    "arabic":  "zaghloul2012/poetry-stylometry-ar",
    "spanish": "zaghloul2012/poetry-stylometry-es",
    "italian": "zaghloul2012/poetry-stylometry-it",
}

ORIGINAL_AUTHORS = {          # canonical names kept even when distractors present
    "arabic":  {"Hafez Ibrahim", "Nizar Qabbani", "Mahmoud Darwish"},
    "spanish": {"Antonio Machado", "Federico García Lorca", "Pedro Salinas"},
    "italian": {"Dante", "Ariosto", "Boiardo"},
}

PP = {
    "arabic":  preprocessor.preprocess_arabic,
    "spanish": preprocessor.preprocess_spanish,
    "italian": preprocessor.preprocess_italian,
}

CHUNK_CFG = {
    "arabic":  {"chunk_size": 125, "stride": 62,  "min_words": 50},
    "spanish": {"chunk_size": 150, "stride": None, "min_words": 75},
    "italian": {"chunk_size": 150, "stride": None, "min_words": 75},
}

SYNTH_FILES = [
    ("Finetuned (Ours)",  "synth_data/finetuned_llama_v1.csv"),
    ("Gemini",            "synth_data/gemini_merged.csv"),
    ("Llama 3.2 Instruct",    "synth_data/Llama-3.2-Instructed_merged.csv"),
    ("Llama 3.1 Base",    "synth_data/Llama-3.1-8B_merged.csv"),
]

SAVE_DIR = "outputs"
os.makedirs(SAVE_DIR, exist_ok=True)

from huggingface_hub import login
if os.environ.get("HF_TOKEN"):
    login(token=os.environ["HF_TOKEN"], add_to_git_credential=False)

# ═══════════════════════════════════════════════════════════════════════════
#  Helpers
# ═══════════════════════════════════════════════════════════════════════════

def chunk_df(df: pd.DataFrame, lang: str) -> pd.DataFrame:
    cfg = CHUNK_CFG[lang]
    chunked = []
    for _, row in df.iterrows():
        for chunk in preprocessor.chunk_text(row["clean"], **cfg):
            chunked.append({"author": row["author"], "text": chunk})
    return pd.DataFrame(chunked)


def load_synth_csv(path: str, lang: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[df["language"] == lang].copy()
    if df.empty:
        return df
    df = df[df["generated_text"].notna()]
    df = df[df["generated_text"].astype(str).str.strip() != ""]
    df["author"] = df["author"].apply(lambda x: preprocessor.map_author(str(x), lang))
    df = df.rename(columns={"generated_text": "text"})
    return df[["author", "text"]]


def prepare_features(train_texts, val_texts, test_texts):
    """Fit three TF-IDF vectorizers on train only, transform all."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    mfw_vec = TfidfVectorizer(analyzer="word", max_features=300, sublinear_tf=True)
    char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=3000, sublinear_tf=True)
    word_vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 3), max_features=3000, sublinear_tf=True)

    X_tr_mfw = mfw_vec.fit_transform(train_texts)
    X_tr_char = char_vec.fit_transform(train_texts)
    X_tr_word = word_vec.fit_transform(train_texts)
    X_train = hstack([X_tr_mfw, X_tr_char, X_tr_word])

    X_va_mfw = mfw_vec.transform(val_texts)
    X_va_char = char_vec.transform(val_texts)
    X_va_word = word_vec.transform(val_texts)
    X_val = hstack([X_va_mfw, X_va_char, X_va_word])

    X_te_mfw = mfw_vec.transform(test_texts)
    X_te_char = char_vec.transform(test_texts)
    X_te_word = word_vec.transform(test_texts)
    X_test = hstack([X_te_mfw, X_te_char, X_te_word])

    return X_train, X_val, X_test, {"mfw": mfw_vec, "char": char_vec, "word": word_vec}


def train_one_svm(X_train, y_train, seed=42):
    clf = LinearSVC(max_iter=5000, class_weight="balanced", random_state=seed, C=1.0, dual=False)
    clf.fit(X_train, y_train)
    return clf


# ═══════════════════════════════════════════════════════════════════════════
#  Evaluate one language  (returns both 3-class and 6-class results)
# ═══════════════════════════════════════════════════════════════════════════

def evaluate_language(lang: str):
    print(f"\n{'=' * 70}")
    print(f"  {lang.upper()}")
    print(f"{'=' * 70}")

    # ── 1. Load data & preprocess ──────────────────────────────────────
    ds = load_dataset(HF_DATASETS[lang])
    train_ds = ds["train"]
    val_ds   = ds["val"]
    test_ds  = ds["test"]

    # Add external distractor authors to train (for 6‑class model)
    extra = add_authors.add_external_authors(lang)
    train_full_ds = concatenate_datasets([train_ds, extra]) if extra else train_ds

    for split_ds, name in [(train_ds, "train"), (train_full_ds, "train_full"),
                            (val_ds, "val"), (test_ds, "test")]:
        print(f"  {name:12s}: {len(split_ds):>4d} rows")

    def ds_to_df(ds):
        df = pd.DataFrame(ds)
        if "author" not in df.columns and "label" in df.columns:
            df = df.rename(columns={"label": "author"})
        df["author"] = df["author"].apply(lambda x: preprocessor.map_author(str(x), lang))
        df["clean"] = df["text"].apply(PP[lang])
        return df

    df_train3 = ds_to_df(train_ds)        # 3 original authors only
    df_train6 = ds_to_df(train_full_ds)   # original + distractors
    df_val    = ds_to_df(val_ds)
    df_test   = ds_to_df(test_ds)

    df_train3_c = chunk_df(df_train3, lang)
    df_train6_c = chunk_df(df_train6, lang)
    df_val_c    = chunk_df(df_val, lang)
    df_test_c   = chunk_df(df_test, lang)
    print(f"  After chunking — train3: {len(df_train3_c):>4d}  "
          f"train6: {len(df_train6_c):>4d}  val: {len(df_val_c):>4d}  test: {len(df_test_c):>4d}")

    # ── 2. Train 3‑class classifier ────────────────────────────────────
    X_tr, X_va, X_te, vecs3 = prepare_features(
        df_train3_c["text"].values, df_val_c["text"].values, df_test_c["text"].values)
    clf3 = train_one_svm(X_tr, df_train3_c["author"].values)
    print(f"  3‑class SVM: {list(clf3.classes_)}")

    # ── 3. Train 6‑class classifier ────────────────────────────────────
    X_tr6, X_va6, X_te6, vecs6 = prepare_features(
        df_train6_c["text"].values, df_val_c["text"].values, df_test_c["text"].values)
    clf6 = train_one_svm(X_tr6, df_train6_c["author"].values)
    print(f"  6‑class SVM: {list(clf6.classes_)}")

    # ── 4. Load synthetic test sets ────────────────────────────────────
    synth_sets = {}
    for name, path in SYNTH_FILES:
        df = load_synth_csv(path, lang)
        if df.empty:
            continue
        df["clean"] = df["text"].apply(PP[lang])
        df_c = chunk_df(df, lang)
        synth_sets[name] = df_c

    all_sets = {"Real Test": df_test_c}
    all_sets.update(synth_sets)

    # ── 5. Evaluate both classifiers on all test sets ───────────────────
    def evaluate_one(clf, vecs, label):
        results, per_class = [], []
        classes = list(clf.classes_)
        for set_name, df in all_sets.items():
            X = hstack([vecs["mfw"].transform(df["text"].values),
                        vecs["char"].transform(df["text"].values),
                        vecs["word"].transform(df["text"].values)])
            y_true = df["author"].values
            y_pred = clf.predict(X)
            acc = accuracy_score(y_true, y_pred)
            prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=classes, zero_division=0)
            results.append({
                "language": lang, "classifier": label, "test_set": set_name,
                "accuracy": round(acc, 4), "n_samples": len(y_true),
            })
            for i, author in enumerate(classes):
                cm = confusion_matrix(y_true, y_pred, labels=classes)
                per_class.append({
                    "language": lang, "classifier": label, "test_set": set_name,
                    "author": author, "precision": round(prec[i], 4),
                    "recall": round(rec[i], 4), "f1": round(f1[i], 4),
                    "support": int(cm[i].sum()),
                })
        return results, per_class

    res3, pc3 = evaluate_one(clf3, vecs3, "3-class")
    res6, pc6 = evaluate_one(clf6, vecs6, "6-class")

    # Save models
    joblib.dump(clf3, os.path.join(SAVE_DIR, f"{lang}_svm_3class.joblib"))
    joblib.dump(vecs3, os.path.join(SAVE_DIR, f"{lang}_vectorizers_3class.joblib"))
    joblib.dump(clf6, os.path.join(SAVE_DIR, f"{lang}_svm_6class.joblib"))
    joblib.dump(vecs6, os.path.join(SAVE_DIR, f"{lang}_vectorizers_6class.joblib"))

    return {
        "lang": lang,
        "res3": res3, "pc3": pc3, "clf3": clf3, "vecs3": vecs3,
        "res6": res6, "pc6": pc6, "clf6": clf6, "vecs6": vecs6,
        "all_sets": all_sets,
    }


# ═══════════════════════════════════════════════════════════════════════════
#  GENERIC plot function
# ═══════════════════════════════════════════════════════════════════════════

def make_plot(lang, clf, vecs, res_df, pc_df, all_sets, label, suffix):
    """Generic 3-row plot for one classifier variant."""
    lang_res = res_df[(res_df["language"] == lang) & (res_df["classifier"] == label)]
    lang_pc  = pc_df[(pc_df["language"] == lang) & (pc_df["classifier"] == label)]
    classes = list(clf.classes_)
    set_names = list(all_sets.keys())
    N = len(set_names)
    author_short = [c.split()[-1] if len(c.split()) > 1 else c for c in classes]

    fig = plt.figure(figsize=(min(3.5 * N, 20), 11))
    fig.suptitle(f"Stylometric Mimicry — {lang.upper()} ({label})\n"
                 f"SVM  ·  {len(classes)}-class  ·  Real + 4 Synthetic", fontsize=12, fontweight="bold")
    gs = gridspec.GridSpec(3, N, figure=fig, hspace=0.35, wspace=0.25)

    # Row 1: accuracy bars
    ax = fig.add_subplot(gs[0, :])
    accs = [lang_res[lang_res["test_set"] == n]["accuracy"].values[0] for n in set_names]
    colors = ["#2c7bb6"] + ["#d7191c"] * (N - 1)
    bars = ax.bar(range(N), accs, color=colors, edgecolor="white")
    ax.axhline(y=1 / len(classes), color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
    ax.text(N - 0.6, 1 / len(classes) + 0.02, f'Chance {1/len(classes):.1%}', fontsize=7, color='gray')
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015,
                f'{acc:.3f}', ha='center', fontsize=8, fontweight='bold', color=bar.get_facecolor())
    ax.set_xticks(range(N))
    ax.set_xticklabels([n.replace(" ", "\n") for n in set_names], fontsize=7)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Accuracy  ({len(classes)} classes, chance={1/len(classes):.1%})", fontsize=10)
    ax.grid(axis='y', alpha=0.3)

    # Row 2: confusion matrices
    for idx, set_name in enumerate(set_names):
        ax = fig.add_subplot(gs[1, idx])
        df = all_sets[set_name]
        X = hstack([vecs["mfw"].transform(df["text"].values),
                    vecs["char"].transform(df["text"].values),
                    vecs["word"].transform(df["text"].values)])
        y_pred = clf.predict(X)
        cm = confusion_matrix(df["author"].values, y_pred, labels=classes)
        ax.imshow(cm, cmap="Blues", aspect="auto")
        for i in range(len(author_short)):
            for j in range(len(author_short)):
                val = cm[i, j]
                color = "white" if val > cm.max() / 2 else "black"
                ax.text(j, i, str(val) if val > 0 else "·", ha="center", va="center",
                        fontsize=6, fontweight="bold", color=color)
        ax.set_xticks(range(len(author_short)))
        ax.set_xticklabels(author_short, fontsize=5, rotation=40, ha="right")
        ax.set_yticks(range(len(author_short)))
        ax.set_yticklabels(author_short, fontsize=5)
        ax.set_xlabel("Pred"); ax.set_ylabel("True")
        acc = lang_res[lang_res["test_set"] == set_name]["accuracy"].values[0]
        ax.set_title(f"{set_name}\nacc={acc:.3f}", fontsize=8)

    # Row 3: F1 heatmap
    ax_f1 = fig.add_subplot(gs[2, :])
    heatmap = np.zeros((len(author_short), N))
    for i, author in enumerate(classes):
        for j, set_name in enumerate(set_names):
            row = lang_pc[(lang_pc["author"] == author) & (lang_pc["test_set"] == set_name)]
            if not row.empty:
                heatmap[i, j] = row["f1"].values[0]
    im = ax_f1.imshow(heatmap, cmap="RdYlGn", aspect="auto", vmin=0, vmax=1)
    for i in range(len(author_short)):
        for j in range(N):
            val = heatmap[i, j]
            color = "white" if val < 0.5 else "black"
            ax_f1.text(j, i, f"{val:.2f}" if val > 0 else "·", ha="center", va="center",
                       fontsize=8, fontweight="bold", color=color)
    ax_f1.set_xticks(range(N)); ax_f1.set_xticklabels([n.replace(" ", "\n") for n in set_names], fontsize=7)
    ax_f1.set_yticks(range(len(author_short))); ax_f1.set_yticklabels(author_short, fontsize=8)
    ax_f1.set_title("F1 Score by Author", fontsize=10)
    fig.colorbar(im, ax=ax_f1, shrink=0.6, pad=0.02)

    out_dir = os.path.join(SAVE_DIR, lang)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"eval_plots_{lang}_{suffix}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → {path}")


def make_combined_plot(lang, res_df, all_sets):
    """Side-by-side accuracy comparison (3-class vs 6-class)."""
    for label in ["3-class", "6-class"]:
        sub = res_df[(res_df["language"] == lang) & (res_df["classifier"] == label)]
    set_names = list(all_sets.keys())
    N = len(set_names)

    accs3 = [res_df[(res_df["language"] == lang) & (res_df["classifier"] == "3-class") & (res_df["test_set"] == n)]["accuracy"].values[0] for n in set_names]
    accs6 = [res_df[(res_df["language"] == lang) & (res_df["classifier"] == "6-class") & (res_df["test_set"] == n)]["accuracy"].values[0] for n in set_names]

    fig, ax = plt.subplots(figsize=(min(3.5 * N, 16), 5.5))
    fig.suptitle(f"Mimicry Evaluation — {lang.upper()}\n3‑class vs 6‑class SVM Accuracy", fontsize=12, fontweight="bold")

    x = np.arange(N)
    w = 0.35
    b3 = ax.bar(x - w/2, accs3, w, color="#2c7bb6", edgecolor="white", label="3‑class (no distractors)")
    b6 = ax.bar(x + w/2, accs6, w, color="#d7191c", edgecolor="white", label="6‑class (with distractors)")

    ax.axhline(y=1/3, color='gray', linestyle=':', linewidth=0.8, alpha=0.5)
    ax.axhline(y=1/6, color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
    ax.text(N - 0.4, 1/3 + 0.015, '33% (3-cl chance)', fontsize=7, color='gray')
    ax.text(N - 0.4, 1/6 + 0.01, '17% (6-cl chance)', fontsize=7, color='gray')

    for bar, acc in zip(b3, accs3):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{acc:.3f}', ha='center', fontsize=7, fontweight='bold', color='#2c7bb6')
    for bar, acc in zip(b6, accs6):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{acc:.3f}', ha='center', fontsize=7, fontweight='bold', color='#d7191c')

    # Gap annotations
    for i, (a3, a6) in enumerate(zip(accs3, accs6)):
        gap = a3 - a6
        if abs(gap) >= 0.005:
            ax.annotate(f'{gap:+.3f}', xy=(i, max(a3, a6) + 0.06),
                        fontsize=7, ha='center', color='#555555',
                        fontstyle='italic')

    ax.set_xticks(x)
    ax.set_xticklabels([n.replace(" ", "\n") for n in set_names], fontsize=8)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Accuracy")
    ax.legend(fontsize=9)
    ax.grid(axis='y', alpha=0.3)

    out_dir = os.path.join(SAVE_DIR, lang)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"eval_plots_{lang}_combined.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → {path}")


# ═══════════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════════

all_res, all_pc = [], []
lang_data = {}

for lang in ["arabic", "spanish", "italian"]:
    d = evaluate_language(lang)
    all_res.extend(d["res3"]); all_res.extend(d["res6"])
    all_pc.extend(d["pc3"]);   all_pc.extend(d["pc6"])
    lang_data[lang] = d

df_results = pd.DataFrame(all_res)
df_per_class = pd.DataFrame(all_pc)

# ── Save CSVs ───────────────────────────────────────────────────────
df_results.to_csv(os.path.join(SAVE_DIR, "eval_summary.csv"), index=False)
df_per_class.to_csv(os.path.join(SAVE_DIR, "eval_results.csv"), index=False)

# ── Print summary ───────────────────────────────────────────────────
for label in ["3-class", "6-class"]:
    sub = df_results[df_results["classifier"] == label]
    print(f"\n{'=' * 70}")
    print(f"  ACCURACY SUMMARY — {label}")
    print(f"{'=' * 70}")
    header = f"  {'Test Set':20s}"
    for lang in ["arabic", "spanish", "italian"]:
        header += f"  {lang:>8s}"
    print(header)
    print(f"  {'-' * 50}")
    for sn in sub["test_set"].unique():
        row = f"  {sn:20s}"
        for lang in ["arabic", "spanish", "italian"]:
            v = sub[(sub["language"] == lang) & (sub["test_set"] == sn)]["accuracy"]
            row += f"  {v.values[0]:>8.4f}" if not v.empty else f"  {'—':>8s}"
        print(row)

# ── Generate plots ──────────────────────────────────────────────────
for lang in ["arabic", "spanish", "italian"]:
    d = lang_data[lang]
    make_plot(lang, d["clf3"], d["vecs3"], df_results, df_per_class, d["all_sets"], "3-class", "3class")
    make_plot(lang, d["clf6"], d["vecs6"], df_results, df_per_class, d["all_sets"], "6-class", "6class")
    make_combined_plot(lang, df_results, d["all_sets"])

print(f"\nCSVs → {SAVE_DIR}/eval_summary.csv  /  eval_results.csv")
print(f"Plots → {SAVE_DIR}/{{lang}}/eval_plots_{{lang}}_{{3class,6class,combined}}.png")
print("\nDone.")

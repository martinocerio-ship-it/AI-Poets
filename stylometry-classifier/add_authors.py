"""
add_authors.py — Enrich training data from external HF poetry datasets
=======================================================================
Loads additional poems for the same 9 authors from larger public
datasets, then merges them into the existing train splits while
keeping author counts balanced via configurable limits.

Usage
-----
    from add_authors import add_external_authors

    enriched_ds = add_external_authors(
        original_train_ds,  # HF Dataset with columns: author, text, language
        language="italian",
    )
"""

import os
import random
from datasets import Dataset, concatenate_datasets, load_dataset

# ═══════════════════════════════════════════════════════════════════════════
#  CONFIG — which authors to fetch, from where, and how many
# ═══════════════════════════════════════════════════════════════════════════

ADD_AUTHORS_CONFIG = {
    "italian": {
        "dataset": "mattiaferrarini/wikisource-italian-poems",
        "text_key": "text",
        "author_key": "author",
        "authors": {
            # external_name → canonical_name  (NEW authors, not in original 3)
            "Francesco Petrarca":     "Francesco Petrarca",
            "Torquato Tasso":         "Torquato Tasso",
            "Giovanni Pascoli":       "Giovanni Pascoli",
        },
        "limit_per_author": 50,
    },
    "spanish": {
        "dataset": "andreamorgar/spanish_poetry",
        "text_key": "content",
        "author_key": "author",
        "authors": {
            # external_name → canonical_name  (NEW authors)
            "Luis de Góngora":        "Luis de Góngora",
            "Pablo Neruda":           "Pablo Neruda",
            "Lope de Vega":           "Lope de Vega",
        },
        "limit_per_author": 50,
    },
    "arabic": {
        "dataset": "tahaio/arabicpoetry",
        "text_key": "poem_text",
        "author_key": "poet_name",
        "authors": {
            # external_name → canonical_name  (NEW authors)
            "المتنبي":       "Al-Mutanabbi",
            "أبو العلاء المعري": "Al-Ma'arri",
            "ابو نواس":      "Abu Nuwas",
        },
        "limit_per_author": 50,
    },
}

SEED = 42


def _load_italian_texts(ds, text_key, author_key, author_map, limit):
    """Italian texts are stored as list[list[str]] — flatten and join."""
    by_author = {canon: [] for canon in author_map.values()}
    raw_authors = set(author_map.keys())
    for example in ds:
        author = example.get(author_key)
        if author is None or author not in raw_authors:
            continue
        canon = author_map[author]
        if limit is not None and len(by_author[canon]) >= limit:
            continue
        text = example.get(text_key)
        if isinstance(text, list):
            lines = []
            for part in text:
                if isinstance(part, list):
                    lines.extend(line for line in part if line)
                elif isinstance(part, str) and part.strip():
                    lines.append(part)
            text = "\n".join(lines)
        if not isinstance(text, str) or not text.strip():
            continue
        by_author[canon].append({"author": canon, "text": text.strip(),
                                  "language": "italian"})
    rows = []
    for canon in by_author:
        rows.extend(by_author[canon])
    return rows


def _load_standard_texts(ds, text_key, author_key, author_map, limit):
    """Standard text field (single string).  Limit is applied per author."""
    by_author = {canon: [] for canon in author_map.values()}
    raw_authors = set(author_map.keys())
    for example in ds:
        author = example.get(author_key)
        if author is None or author not in raw_authors:
            continue
        canon = author_map[author]
        if limit is not None and len(by_author[canon]) >= limit:
            continue
        text = example.get(text_key)
        if not isinstance(text, str) or not text.strip():
            continue
        by_author[canon].append({"author": canon, "text": text.strip(),
                                  "language": ""})
    rows = []
    for canon in by_author:
        rows.extend(by_author[canon])
    return rows


# ═══════════════════════════════════════════════════════════════════════════
#  Main entry point
# ═══════════════════════════════════════════════════════════════════════════

def add_external_authors(language: str) -> Dataset | None:
    """Load additional author poems from the configured external dataset.

    Parameters
    ----------
    language : str
        One of ``"arabic"``, ``"spanish"``, ``"italian"``.

    Returns
    -------
    Dataset or None
        An HF Dataset with columns ``author``, ``text``, ``language``,
        or ``None`` if no authors matched (e.g. modern Arabic poets
        absent from the classical dataset).
    """
    cfg = ADD_AUTHORS_CONFIG.get(language)
    if cfg is None:
        raise ValueError(f"Unknown language: {language}")

    print(f"Loading external dataset for {language}: {cfg['dataset']} …")
    ds = load_dataset(cfg["dataset"], split="train")
    print(f"  {len(ds)} total rows")

    author_map = cfg["authors"]
    limit = cfg.get("limit_per_author")

    if language == "italian":
        rows = _load_italian_texts(ds, cfg["text_key"], cfg["author_key"],
                                   author_map, limit)
    else:
        rows = _load_standard_texts(ds, cfg["text_key"], cfg["author_key"],
                                    author_map, limit)

    if not rows:
        print(f"  ⚠ No matching authors found in {cfg['dataset']}")
        return None

    # Tag language
    for r in rows:
        r["language"] = language

    # Per-author counts
    from collections import Counter
    author_counts = Counter(r["author"] for r in rows)
    for author in sorted(author_counts):
        print(f"  {author:30s}: {author_counts[author]:>4d} poems")
    print(f"  → {len(rows)} total added for {language}")

    return Dataset.from_list(rows)


def merge_with_original(original_ds: Dataset, extra_ds: Dataset | None,
                         max_extra_per_author: int | None = None) -> Dataset:
    """Concatenate the original train set with extra poems, optionally
    capping additions per author for balance."""
    if extra_ds is None:
        return original_ds

    if max_extra_per_author is not None:
        # Group extra by author and sample
        from collections import defaultdict
        by_author = defaultdict(list)
        for i, example in enumerate(extra_ds):
            by_author[example["author"]].append(i)
        indices = []
        rng = random.Random(SEED)
        for author, idxs in by_author.items():
            n = min(max_extra_per_author, len(idxs))
            indices.extend(rng.sample(idxs, n))
        extra_ds = extra_ds.select(indices)

    return concatenate_datasets([original_ds, extra_ds])


# ═══════════════════════════════════════════════════════════════════════════
#  Standalone run — load all three languages and print counts
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    from huggingface_hub import login
    if os.environ.get("HF_TOKEN"):
        login(token=os.environ["HF_TOKEN"], add_to_git_credential=False)

    for lang in ["italian", "spanish", "arabic"]:
        print(f"\n{'='*60}")
        print(f"  {lang.upper()}")
        print(f"{'='*60}")
        extra = add_external_authors(lang)
        if extra is not None:
            print(f"  Dataset columns: {extra.column_names}")

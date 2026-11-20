"""
preprocessor.py — Language-specific text preprocessing for stylometry
======================================================================

Provides normalisation and chunking functions for three languages
(Arabic, Spanish, Italian) plus author-name mappings.

Usage
-----
    from preprocessor import preprocess_arabic, chunk_text

    clean = preprocess_arabic(poem)
    chunks = chunk_text(clean, chunk_size=125, stride=62)
"""

import re
import unicodedata

# ═══════════════════════════════════════════════════════════════════════════
# 1.  Author mappings  (raw → canonical English)
# ═══════════════════════════════════════════════════════════════════════════

AUTHOR_MAP_AR = {
    "حافظ ابراهيم": "Hafez Ibrahim",
    "حافظ إبراهيم": "Hafez Ibrahim",
    "نزار قباني":   "Nizar Qabbani",
    "محمود درويش":  "Mahmoud Darwish",
    "المتنبي":       "Al-Mutanabbi",
    "أبو العلاء المعري": "Al-Ma'arri",
    "ابو نواس":      "Abu Nuwas",
    # canonical → self (for generated/external data already in English)
    "Al-Mutanabbi":  "Al-Mutanabbi",
    "Al-Ma'arri":    "Al-Ma'arri",
    "Abu Nuwas":     "Abu Nuwas",
}

AUTHOR_MAP_ES = {
    "machado":           "Antonio Machado",
    "Antonio Machado":   "Antonio Machado",
    "lorca":             "Federico García Lorca",
    "Federico García Lorca": "Federico García Lorca",
    "salinas":           "Pedro Salinas",
    "Pedro Salinas":     "Pedro Salinas",
    # New distractor authors
    "Luis de Góngora":   "Luis de Góngora",
    "Pablo Neruda":      "Pablo Neruda",
    "Lope de Vega":      "Lope de Vega",
}

AUTHOR_MAP_IT = {
    "dante":   "Dante",
    "Dante":   "Dante",
    "Dante Alighieri": "Dante",
    "ariosto": "Ariosto",
    "Ariosto": "Ariosto",
    "Ludovico Ariosto": "Ariosto",
    "boiardo": "Boiardo",
    "Boiardo": "Boiardo",
    "Matteo Maria Boiardo": "Boiardo",
    # New distractor authors
    "Francesco Petrarca": "Francesco Petrarca",
    "Torquato Tasso":     "Torquato Tasso",
    "Giovanni Pascoli":   "Giovanni Pascoli",
}

AUTHOR_MAPS = {
    "arabic":  AUTHOR_MAP_AR,
    "spanish": AUTHOR_MAP_ES,
    "italian": AUTHOR_MAP_IT,
}


def map_author(name: str, language: str = "arabic") -> str:
    """Map a raw author name to its canonical English form."""
    mapping = AUTHOR_MAPS.get(language, {})
    return mapping.get(name.strip(), name.strip())


# ═══════════════════════════════════════════════════════════════════════════
# 2.  Language-specific normalisation
# ═══════════════════════════════════════════════════════════════════════════

# ── Arabic ────────────────────────────────────────────────────────────────

_TASHKEEL       = re.compile(r'[\u064B-\u065F\u0670]')
_AR_PUNCT       = re.compile(r'[^\w\s\u0621-\u063A\u0641-\u064A]')
_AR_LETTERS_ONLY = re.compile(r'[^\u0621-\u063A\u0641-\u064A\s]')
_ALEF_TRANS     = str.maketrans("أإآ", "ااا")
_YA_TRANS       = str.maketrans("ى", "ي")
_TA_TRANS       = str.maketrans("ة", "ه")


def preprocess_arabic(text: str) -> str:
    """7-step normalisation for Arabic poetry.

    1. Remove diacritics (tashkeel)
    2. Normalise alef variants:  أ إ آ  →  ا
    3. Normalise alif maqsura:   ى    →  ي
    4. Normalise ta marbuta:     ة    →  ه
    5. Strip punctuation
    6. Keep only Arabic letters + whitespace
    7. Collapse whitespace
    """
    text = _TASHKEEL.sub("", text)
    text = text.translate(_ALEF_TRANS)
    text = text.translate(_YA_TRANS)
    text = text.translate(_TA_TRANS)
    text = _AR_PUNCT.sub(" ", text)
    text = _AR_LETTERS_ONLY.sub(" ", text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# ── Spanish ───────────────────────────────────────────────────────────────

def preprocess_spanish(
    text: str,
    *,
    lowercase: bool = True,
    remove_accents: bool = True,
    remove_punctuation: bool = True,
    remove_numbers: bool = True,
) -> str:
    """Unicode-based normalisation for Spanish poetry.

    1. Unicode NFC
    2. Lowercase
    3. Remove accents (NFD → strip combining marks → NFC)
    4. Remove numbers
    5. Remove punctuation
    6. Collapse whitespace
    """
    text = unicodedata.normalize("NFC", text)

    if lowercase:
        text = text.lower()

    if remove_accents:
        text = unicodedata.normalize("NFD", text)
        text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
        text = unicodedata.normalize("NFC", text)

    if remove_numbers:
        text = re.sub(r"\d+", "", text)

    if remove_punctuation:
        text = re.sub(r"[^\w\s]", "", text)

    text = re.sub(r'\s+', ' ', text).strip()
    return text


# ── Italian ───────────────────────────────────────────────────────────────

def preprocess_italian(
    text: str,
    *,
    lowercase: bool = True,
    remove_accents: bool = True,
    remove_punctuation: bool = True,
    remove_numbers: bool = True,
) -> str:
    """Unicode-based normalisation for Italian poetry.

    Identical pipeline to Spanish (Latin-script, accented).
    Kept as a separate function to allow future language-specific tuning
    (e.g. handling of apostrophes, elisions).

    1. Unicode NFC
    2. Lowercase
    3. Remove accents (NFD → strip combining marks → NFC)
    4. Remove numbers
    5. Remove punctuation
    6. Collapse whitespace
    """
    text = unicodedata.normalize("NFC", text)

    if lowercase:
        text = text.lower()

    if remove_accents:
        text = unicodedata.normalize("NFD", text)
        text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
        text = unicodedata.normalize("NFC", text)

    if remove_numbers:
        text = re.sub(r"\d+", "", text)

    if remove_punctuation:
        text = re.sub(r"[^\w\s]", "", text)

    text = re.sub(r'\s+', ' ', text).strip()
    return text


# ═══════════════════════════════════════════════════════════════════════════
# 3.  Chunking  (sliding-window with configurable overlap)
# ═══════════════════════════════════════════════════════════════════════════

def chunk_text(
    text: str,
    chunk_size: int = 125,
    stride: int | None = None,
    min_words: int = 50,
) -> list[str]:
    """Split preprocessed text into overlapping word-windows.

    Parameters
    ----------
    text : str
        Preprocessed (normalised) text.
    chunk_size : int
        Number of words per chunk.
    stride : int or None
        Step size between chunk starts.  ``None`` → no overlap (stride = chunk_size).
    min_words : int
        Chunks shorter than this are discarded.  Texts with fewer than
        ``min_words`` words are kept whole (no chunking).

    Returns
    -------
    list[str]
        Chunk strings joined by a single space.
    """
    if stride is None:
        stride = chunk_size

    words = text.split()
    if not words:
        return [""]

    if len(words) < min_words:
        return [" ".join(words)]

    chunks = []
    for i in range(0, len(words) - chunk_size + 1, stride):
        chunks.append(" ".join(words[i:i + chunk_size]))

    if not chunks:
        chunks.append(" ".join(words))

    return chunks

"""
preprocessing.py
-----------------
Text preprocessing for the plagiarism/near-duplicate detection engine.

Steps implemented (as required by the project guide):
    1. Case normalization (lower-casing)
    2. Removal of unnecessary punctuation and extra whitespace
    3. Removal of very frequent, low-information stop-words (English + Persian)
    4. Tokenization
    5. Conversion to word shingles with a configurable size (recommended 3-5)
    6. Handling of very short/empty texts or texts with unusual characters
"""

from __future__ import annotations

import re
import unicodedata
from typing import List, Set

# --- Short list of frequent English and Persian stop-words -----------------
ENGLISH_STOPWORDS: Set[str] = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "and", "or", "but", "if", "then", "so", "of", "to", "in", "on", "at",
    "for", "with", "as", "by", "this", "that", "these", "those", "it",
    "its", "from", "not", "no", "do", "does", "did", "have", "has", "had",
}

PERSIAN_STOPWORDS: Set[str] = {
    "و", "در", "به", "از", "که", "این", "را", "با", "است", "برای",
    "آن", "یک", "تا", "بر", "هم", "شد", "شود", "می", "او", "ما",
    "شما", "آنها", "نیز", "اما", "یا", "اگر", "چون", "بود", "کرد",
    "کند", "شده", "های", "ها", "دو", "روی",
}

STOPWORDS: Set[str] = ENGLISH_STOPWORDS | PERSIAN_STOPWORDS

# Arabic characters that should be normalized to their Persian equivalents
_ARABIC_TO_PERSIAN = {
    "ي": "ی",
    "ك": "ک",
    "ة": "ه",
    "ٔ": "",
    "\u200c": " ",  # ZWNJ -> plain space, for normalization
}

_PUNCT_RE = re.compile(
    r"""[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~«»؟،؛…“”‘’•·]"""
)
_MULTI_SPACE_RE = re.compile(r"\s+")
_NON_WORD_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)


def normalize_text(text: str) -> str:
    """Lower-case, strip punctuation, and collapse extra whitespace."""
    if text is None:
        return ""

    # Unicode normalization (NFKC) for combined Persian/Arabic characters
    text = unicodedata.normalize("NFKC", text)

    for src, dst in _ARABIC_TO_PERSIAN.items():
        text = text.replace(src, dst)

    text = text.lower()
    text = _PUNCT_RE.sub(" ", text)
    text = _NON_WORD_RE.sub(" ", text)
    text = _MULTI_SPACE_RE.sub(" ", text).strip()
    return text


def tokenize(text: str) -> List[str]:
    """Convert normalized text into a list of tokens, removing stop-words."""
    normalized = normalize_text(text)
    if not normalized:
        return []

    tokens = normalized.split(" ")
    tokens = [t for t in tokens if t and t not in STOPWORDS]
    return tokens


def is_degenerate(text: str, min_tokens: int = 3) -> bool:
    """
    Check whether a document is too short, empty, or made up of only
    unusual characters (in which case it should not participate in
    similarity computations).
    """
    if text is None:
        return True
    tokens = tokenize(text)
    return len(tokens) < min_tokens


def get_word_shingles(text: str, shingle_size: int = 4) -> Set[str]:
    """
    Convert a document into a set of word shingles of the given size
    (recommended: 3 to 5).

    If the document has fewer tokens than the shingle size, all
    available tokens are treated as a single shingle so the document
    isn't lost entirely.
    """
    tokens = tokenize(text)
    if not tokens:
        return set()

    if len(tokens) < shingle_size:
        return {" ".join(tokens)}

    shingles = {
        " ".join(tokens[i : i + shingle_size])
        for i in range(len(tokens) - shingle_size + 1)
    }
    return shingles


def get_char_ngrams(text: str, n: int = 4) -> List[str]:
    """Convert text into character n-grams (used as an alternative for SimHash)."""
    normalized = normalize_text(text).replace(" ", "")
    if len(normalized) < n:
        return [normalized] if normalized else []
    return [normalized[i : i + n] for i in range(len(normalized) - n + 1)]

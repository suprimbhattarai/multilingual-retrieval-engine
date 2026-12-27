"""Lightweight, conservative preprocessing for supported query languages."""

from __future__ import annotations

import unicodedata

# This is deliberately a small, transparent lexicon rather than an automatic
# transliterator. Add variants only after checking them against real queries.
ROMANIZED_NEPALI_NORMALIZATION = {
    "chalak": "chalak",
    "chalan": "chalak",
    "cha": "chha",
    "xa": "chha",
    "chha": "chha",
    "hunxa": "hunchha",
    "huncha": "hunchha",
    "parxa": "parchha",
    "anumati": "anumati",
    "patra": "patra",
    "sawari": "sawari",
    "niyam": "niyam",
    "kanun": "kanun",
    "karyalaya": "karyalaya",
    "kartabya": "kartabya",
    "jimmedari": "jimmedari",
    "garnu": "garnu",
    "parchha": "parchha",
    "ke": "ke",
}

# Manually reviewed seed vocabulary for the current traffic-rules pilot corpus.
# These are retrieval expansion terms, not a general Romanized-Nepali transliterator.
ROMANIZED_NEPALI_TO_DEVANAGARI = {
    "sawari": "सवारी",
    "chalak": "चालक",
    "anumati": "अिुमनतपत्र",  # spelling as extracted from the supplied PDF
    "kaam": "काम",
    "kartabya": "कतथव्य",  # OCR spelling in the supplied PDF
    "niyam": "नियम",
    "darakhasta": "दरखास्त",
    "traffic": "ट्राहफक",
    "sanket": "संकेत",
}


def expand_romanized_nepali_tokens(tokens: list[str]) -> list[str]:
    """Add reviewed Devanagari equivalents while retaining original query tokens."""
    expanded = list(tokens)
    for token in tokens:
        equivalent = ROMANIZED_NEPALI_TO_DEVANAGARI.get(token)
        if equivalent and equivalent not in expanded:
            expanded.append(equivalent)
    return expanded


def _split_words(text: str) -> list[str]:
    words: list[str] = []
    current: list[str] = []
    for character in text:
        if unicodedata.category(character).startswith(("L", "M", "N")):
            current.append(character)
        elif current:
            words.append("".join(current))
            current = []
    if current:
        words.append("".join(current))
    return words


def normalize_text(text: str) -> str:
    """Apply Unicode normalization, case folding, and whitespace cleanup."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    normalized = unicodedata.normalize("NFKC", text).casefold()
    normalized = " ".join(normalized.split())
    return normalized


def normalize_romanized_nepali(text: str) -> str:
    """Normalize known Romanized Nepali spelling variants conservatively.

    Unknown words are preserved. This avoids pretending that a small rule-based
    mapping can reliably transliterate arbitrary Romanized Nepali.
    """
    normalized = normalize_text(text)
    tokens = _split_words(normalized)
    normalized_tokens = [ROMANIZED_NEPALI_NORMALIZATION.get(token, token) for token in tokens]
    return " ".join(token for token in normalized_tokens if token)


def prepare_query(text: str) -> str:
    """Prepare a query for lexical retrieval without translating its content."""
    return normalize_text(text)

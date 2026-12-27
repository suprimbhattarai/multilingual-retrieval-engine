"""Simple script/lexicon-based language hints for the pilot system."""

from __future__ import annotations

import re

from multilingual_retrieval.preprocessing import normalize_text

SUPPORTED_LANGUAGES = {"en", "ne", "ne-Latn", "mixed"}
_DEVANAGARI = re.compile(r"[\u0900-\u097F]")
_LATIN = re.compile(r"[A-Za-z]")
_ROMAN_NEPALI_HINTS = {
    "cha", "chha", "chhan", "chhaun", "ko", "lai", "le", "ma", "hun",
    "hunchha", "garnu", "parchha", "sawari", "chalak", "anumati", "patra",
    "niyam", "ke", "kina", "kasari", "kasto", "kasta", "ra", "tatha",
}


def identify_language(text: str) -> str:
    """Return a coarse language label; use this as a hint, not ground truth."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text cannot be empty")

    has_devanagari = bool(_DEVANAGARI.search(text))
    has_latin = bool(_LATIN.search(text))

    if has_devanagari and has_latin:
        return "mixed"
    if has_devanagari:
        return "ne"
    if has_latin:
        words = set(normalize_text(text).split())
        if words & _ROMAN_NEPALI_HINTS:
            return "ne-Latn"
        return "en"
    return "en"

import pytest

from multilingual_retrieval.preprocessing import (
    expand_romanized_nepali_tokens,
    normalize_romanized_nepali,
    normalize_text,
    prepare_query,
)


def test_unicode_normalization_and_whitespace():
    assert normalize_text("  MACHINE   Learning  ") == "machine learning"
    assert normalize_text("नेपाली\u00a0भाषा") == "नेपाली भाषा"


def test_romanized_spelling_variants_are_normalized():
    assert normalize_romanized_nepali("yo hunxa") == "yo hunchha"
    assert normalize_romanized_nepali("kaam parxa") == "kaam parchha"


def test_unknown_romanized_words_are_preserved():
    assert normalize_romanized_nepali("mero naya shabda") == "mero naya shabda"


def test_prepare_query_requires_string():
    with pytest.raises(TypeError):
        prepare_query(None)


def test_seed_lexicon_expands_reviewed_romanized_terms():
    expanded = expand_romanized_nepali_tokens(["sawari", "chalak"])
    assert expanded == ["sawari", "chalak", "सवारी", "चालक"]

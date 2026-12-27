import pytest

from multilingual_retrieval.language import identify_language


def test_identifies_supported_script_patterns():
    assert identify_language("मलाई नियम थाहा पाउनुछ") == "ne"
    assert identify_language("Driving licence rules") == "en"
    assert identify_language("sawari chalak ko niyam ke ho") == "ne-Latn"
    assert identify_language("Driver ko काम के हो") == "mixed"


def test_rejects_empty_text():
    with pytest.raises(ValueError):
        identify_language("  ")

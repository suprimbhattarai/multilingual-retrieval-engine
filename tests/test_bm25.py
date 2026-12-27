import pytest

from multilingual_retrieval.bm25 import BM25Retriever, tokenize


def test_tokenize_english():
    assert tokenize("Machine Learning!") == ["machine", "learning"]


def test_tokenize_nepali():
    tokens = tokenize("मेसिन लर्निङ भनेको के हो?")
    assert "मेसिन" in tokens
    assert "लर्निङ" in tokens


def test_bm25_search():
    documents = [
        {
            "doc_id": "doc_001",
            "language": "en",
            "text": "Machine learning enables computers.",
            "source": "manual",
        },
        {
            "doc_id": "doc_002",
            "language": "ne",
            "text": "मेसिन लर्निङले कम्प्युटरलाई सिकाउँछ।",
            "source": "manual",
        },
    ]

    retriever = BM25Retriever(documents)
    results = retriever.search("enables", top_k=1)

    assert len(results) == 1
    assert results[0]["doc_id"] == "doc_001"


def test_reject_empty_documents():
    with pytest.raises(ValueError):
        BM25Retriever([])


def test_reject_empty_query():
    documents = [
        {
            "doc_id": "doc_001",
            "language": "en",
            "text": "Machine learning",
            "source": "manual",
        }
    ]

    retriever = BM25Retriever(documents)

    with pytest.raises(ValueError):
        retriever.search("   ")


def test_bm25_uses_reviewed_romanized_query_expansion():
    documents = [
        {
            "doc_id": "doc_ne",
            "language": "ne",
            "text": "सवारी चालक सम्बन्धी नियम",
            "source": "manual",
        }
    ]
    results = BM25Retriever(documents).search("sawari chalak niyam")
    assert results[0]["doc_id"] == "doc_ne"

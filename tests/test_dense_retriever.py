import sys
import types

import numpy as np

from multilingual_retrieval.dense_retriever import DenseRetriever


class FakeSentenceTransformer:
    def __init__(self, model_name):
        self.model_name = model_name
        self.inputs = []

    def encode(self, texts, **kwargs):
        self.inputs.append(texts)
        vectors = []
        for text in texts:
            if "traffic" in text.lower():
                vectors.append([1.0, 0.0])
            else:
                vectors.append([0.0, 1.0])
        return np.asarray(vectors, dtype=np.float32)


class FakeIndexFlatIP:
    def __init__(self, dimension):
        self.dimension = dimension
        self.vectors = None
        self.ntotal = 0

    def add(self, vectors):
        self.vectors = vectors
        self.ntotal = len(vectors)

    def search(self, query, top_k):
        scores = query @ self.vectors.T
        indices = np.argsort(-scores, axis=1)[:, :top_k]
        ranked_scores = np.take_along_axis(scores, indices, axis=1)
        return ranked_scores, indices


def test_dense_retriever_builds_index_and_searches(monkeypatch):
    fake_model = FakeSentenceTransformer("fake-model")
    fake_faiss = types.SimpleNamespace(IndexFlatIP=FakeIndexFlatIP)
    fake_transformers = types.SimpleNamespace(SentenceTransformer=lambda name: fake_model)
    monkeypatch.setitem(sys.modules, "faiss", fake_faiss)
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_transformers)

    documents = [
        {"doc_id": "d1", "language": "en", "text": "traffic rules", "source": "test"},
        {"doc_id": "d2", "language": "ne", "text": "driver duties", "source": "test"},
    ]
    retriever = DenseRetriever(documents)
    results = retriever.search("traffic signals", top_k=1)

    assert retriever.index.ntotal == 2
    assert results[0]["doc_id"] == "d1"
    assert fake_model.inputs[0][0].startswith("passage: ")
    assert fake_model.inputs[1][0].startswith("query: ")


def test_dense_retriever_uses_numpy_when_faiss_is_unavailable(monkeypatch):
    fake_model = FakeSentenceTransformer("fake-model")
    fake_transformers = types.SimpleNamespace(SentenceTransformer=lambda name: fake_model)
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_transformers)
    monkeypatch.delitem(sys.modules, "faiss", raising=False)

    documents = [
        {"doc_id": "d1", "language": "en", "text": "traffic rules", "source": "test"},
        {"doc_id": "d2", "language": "ne", "text": "driver duties", "source": "test"},
    ]
    retriever = DenseRetriever(documents)
    assert retriever.index is None
    results = retriever.search("traffic signals", top_k=1)
    assert results[0]["doc_id"] == "d1"

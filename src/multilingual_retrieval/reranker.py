"""Cross-encoder reranking with an optional, lazily loaded model dependency."""

from __future__ import annotations

MODEL_NAME = "BAAI/bge-reranker-v2-m3"


class CrossEncoderReranker:
    """Rerank a small candidate set using query-document relevance scores."""

    def __init__(self, model_name: str = MODEL_NAME):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as error:
            raise ImportError(
                "Cross-encoder reranking requires sentence-transformers. "
                "Install the project dependencies with: pip install -e ."
            ) from error
        print(f"Loading reranker: {model_name}")
        self.model = CrossEncoder(model_name, max_length=512)

    def rerank(self, query: str, documents: list[dict], top_k: int = 5) -> list[dict]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")
        if not documents:
            return []
        if any("text" not in document for document in documents):
            raise ValueError("Every document must contain a 'text' field")

        pairs = [(query, document["text"]) for document in documents]
        scores = self.model.predict(pairs)
        if len(scores) != len(documents):
            raise RuntimeError("The reranker returned an unexpected number of scores")

        ranked = []
        for document, score in zip(documents, scores):
            result = document.copy()
            result["rerank_score"] = float(score)
            ranked.append(result)
        ranked.sort(key=lambda result: result["rerank_score"], reverse=True)
        return ranked[:top_k]

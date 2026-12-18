from sentence_transformers import CrossEncoder

MODEL_NAME = "BAAI/bge-reranker-v2-m3"


class CrossEncoderReranker:
    """Rerank retrieved documents using a cross-encoder model."""

    def __init__(self, model_name: str = MODEL_NAME):
        print(f"Loading reranker: {model_name}")

        self.model = CrossEncoder(
            model_name,
            max_length=512,
        )

    def rerank(
        self,
        query: str,
        documents: list[dict],
        top_k: int = 5,
    ) -> list[dict]:

        if not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        if not documents:
            return []

        for document in documents:
            if "text" not in document:
                raise ValueError("Every document must contain a 'text' field")

        pairs = [(query, document["text"]) for document in documents]

        scores = self.model.predict(pairs)

        results = []

        for document, score in zip(documents, scores):
            result = document.copy()
            result["rerank_score"] = float(score)
            results.append(result)

        results.sort(
            key=lambda result: result["rerank_score"],
            reverse=True,
        )

        return results[:top_k]

"""Dense multilingual retrieval; ML dependencies are loaded only when used."""

from __future__ import annotations

MODEL_NAME = "intfloat/multilingual-e5-small"


class DenseRetriever:
    def __init__(self, documents: list[dict], model_name: str = MODEL_NAME):
        if not documents:
            raise ValueError("Documents cannot be empty")
        try:
            import numpy as np
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise ImportError(
                "Dense retrieval requires sentence-transformers and numpy. "
                "Install the project dependencies with: pip install -e ."
            ) from error

        try:
            import faiss
        except ImportError:
            faiss = None

        self.documents = documents
        self.model_name = model_name
        self._np = np
        self._faiss = faiss
        print(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)

        passages = [f"passage: {document['text']}" for document in documents]
        embeddings = self.model.encode(
            passages,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,
        )
        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        self.embeddings = embeddings
        self.index = None
        if faiss is not None:
            self.index = faiss.IndexFlatIP(embeddings.shape[1])
            self.index.add(embeddings)
            print("Vector backend: FAISS IndexFlatIP")
            print(f"Indexed documents: {self.index.ntotal}")
        else:
            print("Vector backend: NumPy exact cosine search (FAISS not installed)")
            print(f"Indexed documents: {len(embeddings)}")
        print(f"Embedding dimension: {embeddings.shape[1]}")

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        query_embedding = self.model.encode(
            [f"query: {query}"],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        query_embedding = self._np.ascontiguousarray(query_embedding, dtype=self._np.float32)
        actual_k = min(top_k, len(self.documents))
        if self.index is not None:
            scores, indices = self.index.search(query_embedding, actual_k)
            scores, indices = scores[0], indices[0]
        else:
            all_scores = (query_embedding @ self.embeddings.T)[0]
            indices = self._np.argsort(-all_scores)[:actual_k]
            scores = all_scores[indices]

        results = []
        for score, index in zip(scores, indices):
            if index < 0:
                continue
            document = self.documents[int(index)]
            results.append({
                "doc_id": document["doc_id"],
                "language": document["language"],
                "text": document["text"],
                "source": document.get("source"),
                "section": document.get("section"),
                "page_number": document.get("page_number"),
                "score": float(score),
            })
        return results

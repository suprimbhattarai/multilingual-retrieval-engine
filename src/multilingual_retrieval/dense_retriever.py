import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "intfloat/multilingual-e5-small"


class DenseRetriever:

    def __init__(self, documents: list[dict]):

        if not documents:
            raise ValueError("Documents cannot be empty")

        self.documents = documents

        print(f"Loading embedding model: {MODEL_NAME}")

        self.model = SentenceTransformer(MODEL_NAME)

        # Prepare document passages using the E5 passage prefix.
        passages = [f"passage: {document['text']}" for document in documents]

        # Convert documents into normalized numerical embeddings.
        embeddings = self.model.encode(
            passages,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,
        )

        embeddings = np.ascontiguousarray(
            embeddings,
            dtype=np.float32,
        )

        # Create FAISS index using inner product.
        # With normalized vectors, inner product = cosine similarity.
        dimension = embeddings.shape[1]

        self.index = faiss.IndexFlatIP(dimension)

        self.index.add(embeddings)

        print(f"Embedding dimension: {dimension}")
        print(f"Indexed documents: {self.index.ntotal}")

    def search(self, query: str, top_k: int = 5) -> list[dict]:

        if not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        # E5 query prefix.
        query_embedding = self.model.encode(
            [f"query: {query}"],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

        query_embedding = np.ascontiguousarray(
            query_embedding,
            dtype=np.float32,
        )

        actual_k = min(top_k, len(self.documents))

        scores, indices = self.index.search(
            query_embedding,
            actual_k,
        )

        results = []

        for score, index in zip(scores[0], indices[0]):

            if index == -1:
                continue

            document = self.documents[int(index)]

            results.append(
                {
                    "doc_id": document["doc_id"],
                    "language": document["language"],
                    "text": document["text"],
                    "source": document.get("source"),
                    "section": document.get("section"),
                    "page_number": document.get("page_number"),
                    "score": float(score),
                }
            )

        return results

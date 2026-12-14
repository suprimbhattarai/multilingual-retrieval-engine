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

        # E5 requires passage: prefix for document embeddings.
        passages = [f"passage: {document['text']}" for document in documents]

        # Convert documents into numerical vectors.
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

        # Create FAISS index using cosine similarity.
        dimension = embeddings.shape[1]

        self.index = faiss.IndexFlatIP(dimension)

        self.index.add(embeddings)

        print(f"Indexed {self.index.ntotal} documents")

    def search(self, query: str, top_k: int = 5) -> list[dict]:

        if not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        # E5 requires query: prefix for search queries.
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
                    "score": float(score),
                }
            )

        return results

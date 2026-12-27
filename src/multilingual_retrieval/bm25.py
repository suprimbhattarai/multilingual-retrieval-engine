import unicodedata

from rank_bm25 import BM25Okapi


def tokenize(text: str) -> list[str]:
    """
    Normalize and tokenize text while preserving
    English and Nepali Unicode characters.
    """
    text = unicodedata.normalize("NFKC", text)
    text = text.casefold()

    tokens = []
    current_token = []

    for character in text:
        category = unicodedata.category(character)

        if category.startswith(("L", "M", "N")):
            current_token.append(character)
        elif current_token:
            tokens.append("".join(current_token))
            current_token = []

    if current_token:
        tokens.append("".join(current_token))

    return tokens


class BM25Retriever:
    def __init__(self, documents: list[dict]):
        if not documents:
            raise ValueError("Documents cannot be empty")

        self.documents = documents

        self.tokenized_documents = [
            tokenize(document["text"]) for document in documents
        ]

        self.model = BM25Okapi(self.tokenized_documents)

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        if not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        query_tokens = tokenize(query)

        if not query_tokens:
            return []

        scores = self.model.get_scores(query_tokens)

        query_token_set = set(query_tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: scores[index],
            reverse=True,
        )

        results = []

        for index in ranked_indices:

            # Only return documents containing at least one query token.
            document_tokens = set(self.tokenized_documents[index])

            if not query_token_set.intersection(document_tokens):
                continue

            document = self.documents[index]

            results.append(
                {
                    "doc_id": document["doc_id"],
                    "language": document["language"],
                    "text": document["text"],
                    "source": document.get("source"),
                    "section": document.get("section"),
                    "page_number": document.get("page_number"),
                    "score": float(scores[index]),
                }
            )

            if len(results) >= top_k:
                break

        return results

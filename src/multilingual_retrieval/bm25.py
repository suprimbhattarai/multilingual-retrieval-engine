"""A small BM25 implementation that keeps lexical retrieval easy to inspect."""

from __future__ import annotations

import math
import unicodedata
from collections import Counter

from multilingual_retrieval.preprocessing import (
    expand_romanized_nepali_tokens,
    normalize_romanized_nepali,
)


def tokenize(text: str) -> list[str]:
    """Normalize and tokenize English and Nepali Unicode text."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    text = normalize_romanized_nepali(text)
    tokens: list[str] = []
    current_token: list[str] = []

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
    """BM25Okapi-style ranking with non-negative IDF values."""

    def __init__(self, documents: list[dict], k1: float = 1.5, b: float = 0.75):
        if not documents:
            raise ValueError("Documents cannot be empty")
        if k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("k1 must be positive and b must be between 0 and 1")

        self.documents = documents
        self.k1 = k1
        self.b = b
        self.tokenized_documents = [tokenize(doc["text"]) for doc in documents]
        self.document_lengths = [len(tokens) for tokens in self.tokenized_documents]
        self.average_document_length = (
            sum(self.document_lengths) / len(self.document_lengths)
        ) or 1.0
        self.term_frequencies = [Counter(tokens) for tokens in self.tokenized_documents]

        document_frequency: Counter[str] = Counter()
        for tokens in self.tokenized_documents:
            document_frequency.update(set(tokens))

        total_documents = len(documents)
        self.inverse_document_frequency = {
            term: math.log(1 + (total_documents - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }

    def _score(self, query_tokens: list[str], document_index: int) -> float:
        frequencies = self.term_frequencies[document_index]
        length = self.document_lengths[document_index]
        length_normalizer = self.k1 * (
            1 - self.b + self.b * length / self.average_document_length
        )
        score = 0.0

        for term in query_tokens:
            frequency = frequencies.get(term, 0)
            if not frequency:
                continue
            idf = self.inverse_document_frequency.get(term, 0.0)
            numerator = frequency * (self.k1 + 1)
            denominator = frequency + length_normalizer
            score += idf * numerator / denominator
        return score

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        query_tokens = expand_romanized_nepali_tokens(tokenize(query))
        if not query_tokens:
            return []

        query_terms = set(query_tokens)
        scored_documents = []
        for index, document in enumerate(self.documents):
            if not query_terms.intersection(self.term_frequencies[index]):
                continue
            scored_documents.append((self._score(query_tokens, index), index, document))

        scored_documents.sort(key=lambda item: item[0], reverse=True)
        return [
            {
                "doc_id": document["doc_id"],
                "language": document["language"],
                "text": document["text"],
                "source": document.get("source"),
                "section": document.get("section"),
                "page_number": document.get("page_number"),
                "score": float(score),
            }
            for score, _, document in scored_documents[:top_k]
        ]

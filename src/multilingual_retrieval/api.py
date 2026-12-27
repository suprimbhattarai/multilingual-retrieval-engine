"""Optional FastAPI interface for the project's retrieval methods."""

from pathlib import Path
from typing import Any, Literal

from multilingual_retrieval.bm25 import BM25Retriever
from multilingual_retrieval.data_loader import TRAFFIC_DOCUMENTS_PATH, load_documents
from multilingual_retrieval.language import identify_language


def create_app(documents_path: Path = TRAFFIC_DOCUMENTS_PATH) -> Any:
    """Create the API app and load heavy embedding models only when requested."""
    try:
        from fastapi import FastAPI, HTTPException
        from pydantic import BaseModel, Field
    except ImportError as error:
        raise ImportError(
            "The API extra is required. Install it with: pip install -e '.[api]'"
        ) from error

    documents = load_documents(documents_path)
    bm25 = BM25Retriever(documents)
    models: dict[str, Any] = {"dense": None, "reranker": None}

    app = FastAPI(
        title="Multilingual Retrieval Engine",
        description="API for BM25, dense, hybrid, and reranked retrieval.",
        version="0.2.0",
    )

    class SearchRequest(BaseModel):
        query: str = Field(min_length=1, description="English, Nepali, or Romanized Nepali query")
        top_k: int = Field(default=5, ge=1, le=50)
        method: Literal["bm25", "dense", "hybrid", "hybrid_rerank"] = "bm25"

    def get_dense_retriever() -> Any:
        if models["dense"] is None:
            from multilingual_retrieval.dense_retriever import DenseRetriever

            models["dense"] = DenseRetriever(documents)
        return models["dense"]

    def get_reranker() -> Any:
        if models["reranker"] is None:
            from multilingual_retrieval.reranker import CrossEncoderReranker

            models["reranker"] = CrossEncoderReranker()
        return models["reranker"]

    @app.get("/health")
    def health() -> dict[str, str | int]:
        return {"status": "ok", "document_count": len(documents)}

    @app.post("/search")
    def search(request: SearchRequest) -> dict[str, Any]:
        query = request.query.strip()
        if not query:
            raise HTTPException(status_code=422, detail="Query cannot be blank")

        if request.method == "bm25":
            results = bm25.search(query, top_k=request.top_k)
        else:
            try:
                dense = get_dense_retriever()
                candidate_k = min(len(documents), max(request.top_k, 10))
                if request.method == "dense":
                    results = dense.search(query, top_k=request.top_k)
                else:
                    from multilingual_retrieval.hybrid_retriever import reciprocal_rank_fusion

                    fused_candidates = reciprocal_rank_fusion(
                        bm25.search(query, top_k=candidate_k),
                        dense.search(query, top_k=candidate_k),
                        top_k=candidate_k,
                    )
                    if request.method == "hybrid":
                        results = fused_candidates[: request.top_k]
                    else:
                        results = get_reranker().rerank(
                            query, fused_candidates, top_k=request.top_k
                        )
            except ImportError as error:
                raise HTTPException(status_code=503, detail=str(error)) from error

        return {
            "query": query,
            "detected_language": identify_language(query),
            "method": {"bm25": "BM25", "dense": "Dense", "hybrid": "Hybrid", "hybrid_rerank": "Hybrid+Reranker"}[request.method],
            "results": results,
        }

    return app

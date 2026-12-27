# Project Architecture

The project is organized as a small Python package under `src/multilingual_retrieval`.

| Module | Responsibility |
|---|---|
| `data_loader.py` | Read and validate UTF-8 JSONL documents |
| `preprocessing.py` | Unicode cleanup and reviewed Romanized-Nepali query expansion |
| `language.py` | Lightweight script/lexicon language hint |
| `bm25.py` | Lexical ranking with BM25 |
| `dense_retriever.py` | Multilingual E5 embeddings and FAISS inner-product search |
| `hybrid_retriever.py` | Combine BM25 and dense rankings with Reciprocal Rank Fusion |
| `reranker.py` | Rerank a candidate set with a cross-encoder |
| `evaluation.py` | Precision@K, Recall@K, MRR, and nDCG@K |
| `api.py` | Optional FastAPI endpoints |
| `experiments.py` | Installed command entry point for the evaluation script |

Heavy ML dependencies are imported only when dense retrieval or reranking is initialized.
This keeps BM25, data validation, and unit tests usable without downloading model weights.

The API loads the document collection and BM25 index at startup. Dense and cross-encoder
models are loaded lazily when their corresponding search methods are requested.

FAISS is an optional installation extra (`pip install -e ".[vector]"`). The NumPy fallback
keeps exact search functional for the small pilot collection and improves compatibility on
platforms where a FAISS wheel is unavailable.

# Optional API Usage

Install the API dependencies from the project root:

```bash
python -m pip install -e ".[api]"
```

Start the API with the factory option:

```bash
uvicorn multilingual_retrieval.api:create_app --factory --reload
```

Open `http://127.0.0.1:8000/docs` for the interactive API documentation.

`GET /health` returns the service status and loaded document count.

`POST /search` accepts a JSON body such as:

```json
{
  "query": "sawari chalak ko niyam ke ho?",
  "top_k": 5,
  "method": "bm25"
}
```

Supported `method` values are `bm25`, `dense`, `hybrid`, and `hybrid_rerank`.
The default is `bm25`, so the API can start without downloading model weights. Dense and
reranked methods load their models on first use and require the ML dependencies and model
files to be available. If those dependencies are missing, the API returns HTTP 503.

For a FAISS backend, install the optional vector extra:

```bash
python -m pip install -e ".[vector]"
```

Without FAISS, dense search uses exact NumPy cosine similarity, which is adequate for this
small pilot collection.

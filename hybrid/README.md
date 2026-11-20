# Hybrid RAG

The Hybrid RAG application is an independent document-chat application combining dense vector retrieval with an evidence-linked knowledge graph and reciprocal rank fusion.

## Structure

- `server.py` — FastAPI application providing document upload, deduplication, retrieval, PDF viewing, and Qwen-grounded chat endpoints (default port `8001`).
- `pipeline.py` — Coordinates vector retrieval, graph retrieval, and rank fusion.
- `graph/` — Deterministic entity-relation extraction (`extraction.py`), SQLite graph fact persistence (`store.py`), indexing (`indexing.py`), and entity-based graph chunk retrieval (`retrieval.py`).
- `vector/` — Qdrant vector indexing and retrieval adapter backed by the remote bge-m3 embeddings endpoint (`store.py`, `retrieval.py`).
- `fusion/` — Reciprocal Rank Fusion (RRF) for merging and deduplicating ranked evidence candidates (`rank.py`).
- `ingestion.py` — PDF text extraction and chunking with source metadata.
- `app/` & `lib/` — Next.js document-chat UI with continuous PDF reader, inline citation markers, and document management.
- `tests/` — Automated test suite covering fusion, graph extraction/store/retrieval, vector adapters, pipeline, FastAPI server endpoints, and frontend citation/reader logic.

## Configuration

Copy `.env.example` to `.env` in `hybrid/` and set:

- `LLM_API_KEY` (aliases `QWEN_API_KEY`, `DASHSCOPE_API_KEY`): API key for the LLM endpoint.
- `LLM_BASE_URL` (alias `QWEN_BASE_URL`): OpenAI-compatible endpoint URL (defaults to DashScope).
- `LLM_MODEL` (alias `QWEN_MODEL`): Model ID (e.g. `ptm-qwen-3.8-27b-vv`). Required — chat answers are disabled until it is set.
- `NEXT_PUBLIC_API_BASE_URL`: Backend URL for the frontend (default `http://127.0.0.1:8001`).

## Running the Application

### 1. Backend (FastAPI)

Run from the **repository root** (the `hybrid` package must resolve):

```powershell
& .\hybrid\.venv\Scripts\python.exe -m uvicorn hybrid.server:app --port 8001 --reload
```

### 2. Frontend (Next.js)

```powershell
cd hybrid
npm run dev
```

## Running Tests

### Backend Unit Tests

The tests import the `hybrid` package, so run them from the **repository root** (one
directory above `hybrid/`), not from inside `hybrid/`:

```powershell
& .\hybrid\.venv\Scripts\python.exe -m unittest discover -s hybrid/tests -p "test_*.py"
```

### Frontend Tests

```powershell
cd hybrid
npm test
```


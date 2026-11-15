# Vani — AI RAG Workspace

Vani is the document-grounded Vanilla RAG workspace. Hybrid RAG and LLM Wiki have their own app directories at the repository root.

## Structure

- `api/main.py` - FastAPI routes and shared document upload, listing, and deletion.
- `api/ingestion.py`, `api/pdf_storage.py`, `api/schemas.py` - shared PDF ingestion, original-file storage, and API contracts.
- `api/rag/vanilla/` - the active dense retrieval and grounded-answer implementation.
- `data/qdrant/` - Persistent local Qdrant collection (ignored by Git).
- `data/pdfs/` - Original uploaded PDFs (ignored by Git).
- `requirements.txt` - Python dependencies.
- `app/` - Next.js App Router page and global styles.
- `lib/` - typed API client, citation handling, and PDF reader helpers.

Upload PDFs through the workspace; the backend stores the source PDF and indexes its extracted text. This app contains the Vanilla RAG API and frontend. The old `api/qa.py` and `api/vector_store.py` paths remain as compatibility imports for existing callers.

## Configure models and run the API

Edit `.env` to set `LLM_API_KEY`, `LLM_BASE_URL`, and `LLM_MODEL` for an OpenAI Responses API compatible endpoint. The default base URL points to OpenAI; change it to your model provider's endpoint when needed. Embeddings use FastEmbed locally by default. To use a remote OpenAI-compatible embeddings service, set `EMBEDDING_BASE_URL`, `EMBEDDING_API_KEY`, `EMBEDDING_MODEL`, and `EMBEDDING_DIMENSIONS`. The dimensions must match the service output. Different embedding configurations use separate Qdrant collections, so upload documents again after changing embedding settings. OCR settings are reserved for a future OCR integration; PDF ingestion currently reads embedded text only.

Keep the LLM key in this backend file; never use a `NEXT_PUBLIC_` variable for it.

In one PowerShell terminal, install backend dependencies manually and start FastAPI:

```powershell
Set-Location .\vani
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn api.main:app --reload --env-file .env
```

Uvicorn reads the ignored `.env` file. No LLM API call happens until a user selects **AI Answer** and submits a question. API docs are available at `http://127.0.0.1:8000/docs` while FastAPI runs.

## Run the frontend

Use Node.js 20.9 or newer. In a second PowerShell terminal, install the frontend dependencies once and start Next.js:

```powershell
Set-Location .\vani
npm.cmd install
$env:NEXT_PUBLIC_API_BASE_URL = "http://127.0.0.1:8000"
npm.cmd run dev
```

The API base URL defaults to `http://127.0.0.1:8000`, so setting the environment variable is optional. The frontend runs at `http://localhost:3000`.

## Test document search

With both services running, open `http://localhost:3000` and upload a PDF no larger than 10 MB. Choose the uploaded document or **All documents**, then select **AI Answer** for a grounded answer with source markers and citation excerpts, or **Search Sources** to inspect retrieved chunks and similarity scores without an LLM answer. Uploaded document names and metadata are kept in the current browser session; indexed chunks remain in local Qdrant.

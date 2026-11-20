"""FastAPI application for the independent LLM Wiki workspace."""

import contextlib
import hashlib
import os
import sys
import tempfile
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

for _env_candidate in [
    ROOT / ".env",
    ROOT.parent / "vani" / ".env",
    ROOT.parent / ".env",
]:
    if _env_candidate.is_file():
        load_dotenv(_env_candidate, override=False)

try:
    from .article_synthesis import synthesize_articles
    from .ingestion import PdfIngestionError, extract_and_chunk_pdf
    from .observability import chat_request, synthesis_request
    from .pipeline import index_wiki_chunks, retrieve_wiki
    from .qa import RAGServiceError, answer_question
    from .schemas import (
        ChatRequest,
        ChatResponse,
        DocumentDeleteResponse,
        DocumentListResponse,
        DocumentPdfResponse,
        DocumentUploadResponse,
        SearchRequest,
        SearchResponse,
    )
    from .store import WikiStore
    from .vector import store as vector_store
except (ImportError, ValueError):
    from article_synthesis import synthesize_articles
    from ingestion import PdfIngestionError, extract_and_chunk_pdf
    from observability import chat_request, synthesis_request
    from pipeline import index_wiki_chunks, retrieve_wiki
    from qa import RAGServiceError, answer_question
    from schemas import (
        ChatRequest,
        ChatResponse,
        DocumentDeleteResponse,
        DocumentListResponse,
        DocumentPdfResponse,
        DocumentUploadResponse,
        SearchRequest,
        SearchResponse,
    )
    from store import WikiStore
    from vector import store as vector_store

DATA_DIR = Path(os.getenv("WIKI_DATA_DIR", str(ROOT / "data"))).resolve()
PDF_DIR = DATA_DIR / "pdfs"
MAX_PDF_BYTES = 10 * 1024 * 1024

# CORS origins, overridable via a comma-separated CORS_ORIGINS env var so the
# same image can run behind docker-compose on a non-default host port. Defaults
# preserve the previous hard-coded behavior.
_CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",")
    if origin.strip()
]

app = FastAPI(title="LLM Wiki API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=_CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["Content-Type"],
)


def _document_uuid(document_id: str) -> str:
    try:
        canonical = str(UUID(document_id))
    except (ValueError, TypeError, AttributeError):
        raise HTTPException(status_code=422, detail="document_id must be a valid UUID") from None
    if canonical != document_id:
        raise HTTPException(status_code=422, detail="document_id must be a canonical UUID")
    return canonical


def _pdf_path(document_id: str) -> Path:
    canonical_id = _document_uuid(document_id)
    path = (PDF_DIR / f"{canonical_id}.pdf").resolve()
    if path.parent != PDF_DIR.resolve():
        raise HTTPException(status_code=422, detail="Invalid document ID")
    return path


def _sha256_path(document_id: str) -> Path:
    canonical_id = _document_uuid(document_id)
    path = (PDF_DIR / f"{canonical_id}.sha256").resolve()
    if path.parent != PDF_DIR.resolve():
        raise HTTPException(status_code=422, detail="Invalid document ID")
    return path


def _calculate_sha256(pdf_bytes: bytes) -> str:
    return hashlib.sha256(pdf_bytes).hexdigest()


def _save_pdf(document_id: str, pdf_bytes: bytes) -> None:
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    destination = _pdf_path(document_id)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{document_id}.", suffix=".tmp", dir=PDF_DIR)
    try:
        with os.fdopen(descriptor, "wb") as temporary:
            temporary.write(pdf_bytes)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_name, destination)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary_name)
    with contextlib.suppress(OSError):
        _sha256_path(document_id).write_text(_calculate_sha256(pdf_bytes), encoding="utf-8")


def _find_document_by_sha256(digest: str) -> dict[str, Any] | None:
    if not PDF_DIR.is_dir():
        return None
    indexed_documents = {doc["document_id"]: doc for doc in vector_store.list_indexed_documents()}
    for sidecar in PDF_DIR.glob("*.sha256"):
        doc_id = sidecar.stem
        if doc_id not in indexed_documents or not _pdf_path(doc_id).is_file():
            continue
        try:
            if sidecar.read_text(encoding="utf-8").strip() == digest:
                return indexed_documents[doc_id]
        except OSError:
            continue
    return None


def _cleanup(document_id: str) -> None:
    with contextlib.suppress(Exception):
        vector_store.delete_indexed_document(document_id)
    with contextlib.suppress(Exception):
        WikiStore().delete_document(document_id)
    _pdf_path(document_id).unlink(missing_ok=True)
    _sha256_path(document_id).unlink(missing_ok=True)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "strategy": "llm-wiki"}


@app.get("/documents", response_model=DocumentListResponse)
def list_documents() -> DocumentListResponse:
    documents = vector_store.list_indexed_documents()
    return DocumentListResponse(documents=[
        {**document, "pdf_available": _pdf_path(document["document_id"]).is_file()}
        for document in documents
    ])


@app.post("/documents", response_model=DocumentUploadResponse)
async def upload_document(file: UploadFile = File(...)) -> DocumentUploadResponse:
    filename = Path(file.filename or "upload.pdf").name
    if not filename.lower().endswith(".pdf") or file.content_type != "application/pdf":
        raise HTTPException(status_code=400, detail="Upload an application/pdf file")
    pdf_bytes = await file.read(MAX_PDF_BYTES + 1)
    if len(pdf_bytes) > MAX_PDF_BYTES:
        raise HTTPException(status_code=413, detail="PDF must be 10 MB or smaller")
    if not pdf_bytes.startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="File does not have a valid PDF signature")

    digest = _calculate_sha256(pdf_bytes)
    existing = _find_document_by_sha256(digest)
    if existing:
        return DocumentUploadResponse(
            document_id=existing["document_id"],
            filename=existing["filename"],
            status="reused",
            page_count=0,
            chunk_count=existing["chunk_count"],
            duplicate=True,
        )

    document_id = str(uuid4())
    try:
        page_count, chunks = extract_and_chunk_pdf(pdf_bytes, document_id, filename)
    except PdfIngestionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    try:
        _save_pdf(document_id, pdf_bytes)
        vector_store.store_chunks(chunks)
        index_wiki_chunks(chunks)
    except Exception:
        _cleanup(document_id)
        raise HTTPException(status_code=503, detail="Wiki document indexing failed") from None
    return DocumentUploadResponse(
        document_id=document_id,
        filename=filename,
        status="stored",
        page_count=page_count,
        chunk_count=len(chunks),
    )


def _article_payload(article: dict[str, Any]) -> dict[str, Any]:
    """Shape a stored article for the API response."""
    return {
        "article_id": str(article.get("article_id", "")),
        "term": str(article.get("term", "")),
        "title": str(article.get("title", "")),
        "summary": str(article.get("summary", "")),
        "markdown": str(article.get("markdown", "")),
        "overview": bool(article.get("overview")),
        "sources": [
            {
                "page_number": int(source.get("page_number", 0)),
                "chunk_index": int(source.get("chunk_index", 0)),
                "excerpt": str(source.get("excerpt", "")),
            }
            for source in article.get("sources", [])
        ],
        "links": [str(link) for link in article.get("links", [])],
        "backlinks": [str(link) for link in article.get("backlinks", [])],
    }


def _wiki_articles(store: WikiStore, document_id: str) -> list[dict[str, Any]]:
    """Return a document's wiki articles, synthesizing (and caching) on first open.

    Synthesis is lazy so uploads stay fast and existing documents get articles on
    demand. When an LLM is configured the articles are LLM-synthesized; otherwise
    (or if a call fails) a deterministic fallback keeps the wiki populated.
    """
    existing = store.get_articles(document_id)
    if existing:
        return [_article_payload(article) for article in existing]
    pages = store.get_wiki(document_id).get("pages", [])
    if not pages:
        return []
    llm_enabled = bool(os.getenv("LLM_API_KEY", "").strip() and os.getenv("LLM_MODEL", "").strip())
    with synthesis_request(document_id) as trace:
        articles = synthesize_articles(pages, llm_enabled=llm_enabled)
        # Production observability for the Built-wiki surface (on by default):
        # metadata only (counts + derived rates), never article text.
        if trace is not None:
            trace.record_result(articles, llm_enabled=llm_enabled)
    # Persistence failure is non-fatal: the synthesized articles are still returned.
    with contextlib.suppress(Exception):
        store.upsert_articles(document_id, articles)
    return [_article_payload(article) for article in articles]


@app.get("/documents/{document_id}/wiki")
def get_document_wiki(document_id: str) -> dict[str, Any]:
    """Return the document's wiki: chunk pages plus the synthesized articles."""
    canonical_id = _document_uuid(document_id)
    if not (vector_store.indexed_document_exists(canonical_id) or _pdf_path(canonical_id).is_file()):
        raise HTTPException(status_code=404, detail="Document not found")
    store = WikiStore()
    wiki = store.get_wiki(canonical_id)
    pages = [
        {
            "page_number": int(page.get("page_number", 0)),
            "chunk_index": int(page.get("chunk_index", 0)),
            "title": str(page.get("title", "")),
            "summary": str(page.get("summary", "")),
            "text": str(page.get("text", "")),
            "terms": [str(term) for term in page.get("terms", [])],
            "links": [int(target) for target in page.get("links", [])],
        }
        for page in wiki.get("pages", [])
    ]
    return {
        "document_id": canonical_id,
        "page_count": len(pages),
        "pages": pages,
        "articles": _wiki_articles(store, canonical_id),
    }


@app.get("/documents/{document_id}/pdf")
def get_document_pdf(document_id: str) -> FileResponse:
    path = _pdf_path(document_id)
    if not path.is_file() or path.is_symlink():
        raise HTTPException(status_code=404, detail="PDF not found")
    return FileResponse(path, media_type="application/pdf", filename=path.name)


@app.put("/documents/{document_id}/pdf", response_model=DocumentPdfResponse)
async def attach_document_pdf(document_id: str, file: UploadFile = File(...)) -> DocumentPdfResponse:
    canonical_id = _document_uuid(document_id)
    if not vector_store.indexed_document_exists(canonical_id):
        raise HTTPException(status_code=404, detail="Document not found")
    destination = _pdf_path(canonical_id)
    if destination.is_file():
        raise HTTPException(status_code=409, detail="An original PDF is already stored for this document")
    filename = Path(file.filename or "upload.pdf").name
    if not filename.lower().endswith(".pdf") or file.content_type != "application/pdf":
        raise HTTPException(status_code=400, detail="Upload an application/pdf file")
    pdf_bytes = await file.read(MAX_PDF_BYTES + 1)
    if len(pdf_bytes) > MAX_PDF_BYTES:
        raise HTTPException(status_code=413, detail="PDF must be 10 MB or smaller")
    if not pdf_bytes.startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="File does not have a valid PDF signature")
    try:
        _save_pdf(canonical_id, pdf_bytes)
    except Exception:
        raise HTTPException(status_code=503, detail="PDF storage failed") from None
    return DocumentPdfResponse(document_id=canonical_id, pdf_available=True)


@app.delete("/documents/{document_id}", response_model=DocumentDeleteResponse)
def delete_document(document_id: str) -> DocumentDeleteResponse:
    document_id = _document_uuid(document_id)
    indexed = vector_store.indexed_document_exists(document_id)
    path = _pdf_path(document_id)
    if not indexed and not path.is_file():
        raise HTTPException(status_code=404, detail="Document not found")
    if indexed and not vector_store.delete_indexed_document(document_id):
        raise HTTPException(status_code=503, detail="Vector deletion could not be confirmed")
    WikiStore().delete_document(document_id)
    path.unlink(missing_ok=True)
    _sha256_path(document_id).unlink(missing_ok=True)
    return DocumentDeleteResponse(document_id=document_id, deleted=True)


@app.post("/search", response_model=SearchResponse)
def search_documents(request: SearchRequest) -> SearchResponse:
    if not request.question.strip():
        raise HTTPException(status_code=422, detail="Question must not be blank")
    chunks = retrieve_wiki(
        request.question,
        vector_search=vector_store.search_chunks,
        top_k=request.top_k,
        document_id=request.document_id,
    )
    return SearchResponse(results=[
        {
            "text": str(chunk.get("text", "")),
            "score": float(chunk.get("score", 0.0)),
            "document_id": str(chunk.get("document_id", "")),
            "filename": str(chunk.get("filename", "")),
            "page_number": int(chunk.get("page_number", 0)),
            "chunk_index": int(chunk.get("chunk_index", 0)),
            "retrieval_path": str(chunk.get("retrieval_path", "wiki")),
        }
        for chunk in chunks
    ])


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    if not request.question.strip():
        raise HTTPException(status_code=422, detail="Question must not be blank")
    with chat_request(os.getenv("LLM_MODEL", ""), session_id=request.session_id):
        try:
            return ChatResponse(**answer_question(request.question, request.document_id))
        except RAGServiceError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.public_message) from None


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)

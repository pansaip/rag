"""Request and response models for the LLM Wiki API."""

from pydantic import BaseModel, Field


class DocumentUploadResponse(BaseModel):
    document_id: str
    filename: str
    status: str
    page_count: int
    chunk_count: int
    duplicate: bool = False


class IndexedDocument(BaseModel):
    document_id: str
    filename: str
    chunk_count: int
    pdf_available: bool


class DocumentListResponse(BaseModel):
    documents: list[IndexedDocument]


class DocumentPdfResponse(BaseModel):
    document_id: str
    pdf_available: bool


class DocumentDeleteResponse(BaseModel):
    document_id: str
    deleted: bool


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    document_id: str | None = None
    # Optional client-minted session ID (e.g. a UUID held by the browser tab for
    # the life of the conversation). Used only to correlate observability
    # traces; not stored in retrieval or answer state.
    session_id: str | None = None


class Citation(BaseModel):
    source_id: str
    document_id: str
    filename: str
    page_number: int
    excerpt: str


class ChatResponse(BaseModel):
    answer: str
    citations: list[Citation]


class SearchRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=10)
    document_id: str | None = None


class SearchResult(BaseModel):
    text: str
    score: float
    document_id: str
    filename: str
    page_number: int
    chunk_index: int
    # "wiki" = surfaced by page navigation, "vector" = filled in by dense search.
    retrieval_path: str = "wiki"


class SearchResponse(BaseModel):
    results: list[SearchResult]

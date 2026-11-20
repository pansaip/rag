"""Persistent local Qdrant storage with remote bge-m3 vectors.

The LLM Wiki keeps its dense index in a collection isolated from the Vanilla
RAG and Hybrid workspaces so the three applications never share vector state.
Embeddings are produced by a remote OpenAI-compatible endpoint configured via
EMBEDDING_BASE_URL / EMBEDDING_API_KEY (default model: vllm-BAAI/bge-m3).
"""

import hashlib
import os
from functools import lru_cache
from pathlib import Path
from typing import Any
from uuid import uuid4

from langchain_openai import OpenAIEmbeddings
from qdrant_client import QdrantClient, models

try:
    from ..ingestion import DocumentChunk
except (ImportError, ValueError):
    from ingestion import DocumentChunk

MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL",
    "vllm-BAAI/bge-m3",
).strip()
EMBEDDING_BASE_URL = os.getenv("EMBEDDING_BASE_URL", "").strip()
EMBEDDING_API_KEY = os.getenv("EMBEDDING_API_KEY", "").strip()
VECTOR_SIZE = int(os.getenv("EMBEDDING_DIMENSIONS", "1024"))
_COLLECTION_CONFIG = f"{EMBEDDING_BASE_URL}|{MODEL_NAME}|{VECTOR_SIZE}"
_COLLECTION_SUFFIX = hashlib.sha256(_COLLECTION_CONFIG.encode("utf-8")).hexdigest()[:12]
COLLECTION_NAME = f"wiki_documents_{_COLLECTION_SUFFIX}"
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "qdrant"


@lru_cache(maxsize=1)
def _remote_embeddings() -> OpenAIEmbeddings:
    """Create a LangChain embedding model for a remote embeddings service."""
    if not EMBEDDING_BASE_URL:
        raise RuntimeError("No remote embedding endpoint is configured")
    return OpenAIEmbeddings(
        openai_api_key=EMBEDDING_API_KEY or "local",
        openai_api_base=EMBEDDING_BASE_URL,
        model=MODEL_NAME,
        # Preserve the raw endpoint's behavior: one vector per input text.
        # The default True would tiktoken-count and split long texts into
        # multiple embeddings, breaking the one-vector-per-chunk invariant.
        check_embedding_ctx_length=False,
    )


def _embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed text remotely through the configured embeddings endpoint."""
    if not EMBEDDING_BASE_URL:
        raise RuntimeError(
            "No remote embedding endpoint is configured; set EMBEDDING_BASE_URL "
            "(and EMBEDDING_API_KEY) to enable document uploads and search"
        )
    vectors = _remote_embeddings().embed_documents(list(texts))
    if any(len(vector) != VECTOR_SIZE for vector in vectors):
        raise RuntimeError(
            f"Embedding output dimensions do not match EMBEDDING_DIMENSIONS={VECTOR_SIZE}"
        )
    return vectors


@lru_cache(maxsize=1)
def _open_qdrant_client() -> QdrantClient:
    """Open the local Qdrant database without changing its collections."""
    DATA_PATH.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(DATA_PATH))


@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    """Open persistent local storage and create the wiki collection once."""
    client = _open_qdrant_client()
    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=VECTOR_SIZE,
                distance=models.Distance.COSINE,
            ),
        )
    return client


def list_indexed_documents() -> list[dict[str, Any]]:
    """List document metadata from existing chunks without creating collections or reading text."""
    if not DATA_PATH.exists():
        return []

    client = _open_qdrant_client()
    if not client.collection_exists(COLLECTION_NAME):
        return []

    documents: dict[str, dict[str, Any]] = {}
    offset = None
    while True:
        points, next_offset = client.scroll(
            collection_name=COLLECTION_NAME,
            offset=offset,
            limit=256,
            with_payload=["document_id", "filename"],
            with_vectors=False,
        )
        for point in points:
            payload = point.payload or {}
            document_id = payload.get("document_id")
            if not isinstance(document_id, str) or not document_id:
                continue

            filename = payload.get("filename")
            if not isinstance(filename, str) or not filename:
                filename = "Unknown filename"
            document = documents.setdefault(
                document_id,
                {"document_id": document_id, "filename": filename, "chunk_count": 0},
            )
            document["chunk_count"] += 1

        if next_offset is None:
            break
        offset = next_offset

    return sorted(documents.values(), key=lambda item: (item["filename"].casefold(), item["document_id"]))


def indexed_document_exists(document_id: str) -> bool:
    """Check for one exact document ID using Qdrant scroll without changing points."""
    if not DATA_PATH.exists():
        return False
    client = _open_qdrant_client()
    if not client.collection_exists(COLLECTION_NAME):
        return False

    points, _ = client.scroll(
        collection_name=COLLECTION_NAME,
        scroll_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(value=document_id),
                )
            ]
        ),
        limit=1,
        with_payload=["document_id"],
        with_vectors=False,
    )
    return any((point.payload or {}).get("document_id") == document_id for point in points)


def delete_indexed_document(document_id: str) -> bool:
    """Delete points for exactly one document ID; return false if collection is absent."""
    if not DATA_PATH.exists():
        return False
    client = _open_qdrant_client()
    if not client.collection_exists(COLLECTION_NAME):
        return False

    document_filter = models.Filter(
        must=[
            models.FieldCondition(
                key="document_id",
                match=models.MatchValue(value=document_id),
            )
        ]
    )
    result = client.delete(
        collection_name=COLLECTION_NAME,
        points_selector=models.FilterSelector(filter=document_filter),
        wait=True,
    )
    if getattr(result, "status", None) != models.UpdateStatus.COMPLETED:
        raise RuntimeError("Qdrant did not confirm document deletion")
    return True


def store_chunks(chunks: list[DocumentChunk]) -> None:
    """Embed chunks and store their text and citation metadata in Qdrant."""
    texts = [chunk["text"] for chunk in chunks]
    vectors = _embed_texts(texts)
    points = [
        models.PointStruct(
            id=str(uuid4()),
            vector=vector,
            payload={"text": chunk["text"], **chunk["metadata"]},
        )
        for chunk, vector in zip(chunks, vectors)
    ]
    get_qdrant_client().upsert(
        collection_name=COLLECTION_NAME,
        points=points,
        wait=True,
    )


def search_chunks(
    question: str, top_k: int = 5, document_id: str | None = None
) -> list[dict[str, Any]]:
    """Return nearest chunks with their scores and citation metadata."""
    query_vector = _embed_texts([question])[0]

    query_filter = None
    if document_id is not None:
        query_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(value=document_id),
                )
            ]
        )

    response = get_qdrant_client().query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        query_filter=query_filter,
        limit=top_k,
        with_payload=True,
    )
    results: list[dict[str, Any]] = []
    for point in response.points:
        payload = point.payload or {}
        results.append(
            {
                "text": payload.get("text", ""),
                "score": point.score,
                "document_id": payload.get("document_id", ""),
                "filename": payload.get("filename", ""),
                "page_number": payload.get("page_number", 0),
                "chunk_index": payload.get("chunk_index", 0),
            }
        )
    return results

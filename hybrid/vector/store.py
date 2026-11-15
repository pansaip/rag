"""Hybrid RAG's isolated dense vector index and retrieval functions."""

import hashlib
import os
from functools import lru_cache
from pathlib import Path
from typing import Any
from uuid import uuid4

from dotenv import load_dotenv
from fastembed import TextEmbedding
from openai import OpenAI
from qdrant_client import QdrantClient, models

for _env_candidate in [
    Path(__file__).resolve().parents[1] / ".env",
    Path(__file__).resolve().parents[2] / "vani" / ".env",
    Path(__file__).resolve().parents[2] / ".env",
]:
    if _env_candidate.is_file():
        load_dotenv(_env_candidate, override=False)

try:
    from ..ingestion import DocumentChunk
except (ImportError, ValueError):
    from ingestion import DocumentChunk

MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
).strip()
EMBEDDING_BASE_URL = os.getenv("EMBEDDING_BASE_URL", "").strip()
EMBEDDING_API_KEY = os.getenv("EMBEDDING_API_KEY", "").strip()


def _resolve_vector_size() -> int:
    env_dim = os.getenv("EMBEDDING_DIMENSIONS", "").strip()
    if env_dim:
        try:
            return int(env_dim)
        except ValueError:
            pass
    if "bge-m3" in MODEL_NAME.lower():
        return 1024
    if not EMBEDDING_BASE_URL:
        return 384
    try:
        client = OpenAI(
            api_key=EMBEDDING_API_KEY or "local",
            base_url=EMBEDDING_BASE_URL,
            timeout=10.0,
            max_retries=1,
        )
        sample = client.embeddings.create(model=MODEL_NAME, input=["probe"])
        if sample.data and sample.data[0].embedding:
            return len(sample.data[0].embedding)
    except Exception:
        pass
    return 384


VECTOR_SIZE = _resolve_vector_size()
_COLLECTION_CONFIG = f"{EMBEDDING_BASE_URL}|{MODEL_NAME}|{VECTOR_SIZE}"
_COLLECTION_SUFFIX = hashlib.sha256(_COLLECTION_CONFIG.encode("utf-8")).hexdigest()[:12]
_DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
_USE_DEFAULT_COLLECTION = not EMBEDDING_BASE_URL and MODEL_NAME == _DEFAULT_MODEL and VECTOR_SIZE == 384
COLLECTION_NAME = "hybrid_documents" if _USE_DEFAULT_COLLECTION else f"hybrid_documents_{_COLLECTION_SUFFIX}"
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "qdrant"


@lru_cache(maxsize=1)
def get_embedding_model() -> TextEmbedding:
    """Load the supported model once, on the first embedding request."""
    if EMBEDDING_BASE_URL:
        raise RuntimeError("A remote embedding endpoint is configured; FastEmbed is not used")
    supported = TextEmbedding.list_supported_models()
    model_info = next((item for item in supported if item["model"] == MODEL_NAME), None)
    if model_info is None or model_info["dim"] != VECTOR_SIZE:
        raise RuntimeError("Configured FastEmbed model is unavailable or has unexpected dimensions")
    return TextEmbedding(model_name=MODEL_NAME)


@lru_cache(maxsize=1)
def _get_embedding_client() -> OpenAI:
    """Create an OpenAI-compatible client for a remote embeddings service."""
    if not EMBEDDING_BASE_URL:
        raise RuntimeError("No remote embedding endpoint is configured")
    return OpenAI(
        api_key=EMBEDDING_API_KEY or "local",
        base_url=EMBEDDING_BASE_URL,
    )


def _embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed text locally with FastEmbed or remotely through an embeddings endpoint."""
    if EMBEDDING_BASE_URL:
        result = _get_embedding_client().embeddings.create(
            model=MODEL_NAME,
            input=texts,
        )
        vectors = [item.embedding for item in sorted(result.data, key=lambda item: item.index)]
    else:
        vectors = [vector.tolist() for vector in get_embedding_model().embed(texts)]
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
    """Open persistent local storage and create the MVP collection once."""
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


def diagnostic_search_chunks(question: str, top_k: int, document_id: str) -> list[dict[str, Any]]:
    """Search one document without creating a collection or opening another client."""
    if not DATA_PATH.exists():
        return []
    client = _open_qdrant_client()
    if not client.collection_exists(COLLECTION_NAME):
        return []

    query_vector = _embed_texts([question])[0]
    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        query_filter=models.Filter(
            must=[models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))]
        ),
        limit=top_k,
        with_payload=True,
    )
    return [
        {
            "document_id": (point.payload or {}).get("document_id", ""),
            "page_number": (point.payload or {}).get("page_number", 0),
            "chunk_index": (point.payload or {}).get("chunk_index", 0),
            "score": point.score,
            "text": (point.payload or {}).get("text", ""),
        }
        for point in response.points
    ]


def diagnostic_first_page_chunks(document_id: str) -> list[dict[str, Any]]:
    """Read all indexed chunks from page one of exactly one document."""
    if not DATA_PATH.exists():
        return []
    client = _open_qdrant_client()
    if not client.collection_exists(COLLECTION_NAME):
        return []

    document_filter = models.Filter(
        must=[
            models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id)),
            models.FieldCondition(key="page_number", match=models.MatchValue(value=1)),
        ]
    )
    chunks: list[dict[str, Any]] = []
    offset = None
    while True:
        points, next_offset = client.scroll(
            collection_name=COLLECTION_NAME,
            scroll_filter=document_filter,
            offset=offset,
            limit=100,
            with_payload=["document_id", "filename", "page_number", "chunk_index", "text"],
            with_vectors=False,
        )
        for point in points:
            payload = point.payload or {}
            if payload.get("document_id") != document_id or payload.get("page_number") != 1:
                continue
            chunks.append(
                {
                    "document_id": document_id,
                    "page_number": 1,
                    "chunk_index": payload.get("chunk_index", 0),
                    "filename": payload.get("filename", ""),
                    "text": payload.get("text", ""),
                }
            )
        if next_offset is None:
            break
        offset = next_offset
    return sorted(chunks, key=lambda chunk: chunk["chunk_index"])

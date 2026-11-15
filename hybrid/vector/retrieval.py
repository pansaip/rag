"""Adapter boundary for the dense vector retrieval branch."""

from collections.abc import Callable
from typing import Any

Chunk = dict[str, Any]
VectorSearch = Callable[[str, int, str | None], list[Chunk]]


def retrieve_vector_chunks(
    question: str,
    *,
    search: VectorSearch,
    top_k: int = 5,
    document_id: str | None = None,
) -> list[Chunk]:
    """Retrieve ranked source chunks using the shared Vanilla RAG vector store."""
    if top_k < 1:
        return []
    return search(question, top_k, document_id)

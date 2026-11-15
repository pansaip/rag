"""Retrieve source chunks through entity linking and graph traversal."""

import re
from typing import Any

try:
    from .store import GraphStore
except (ImportError, ValueError):
    from graph.store import GraphStore

Chunk = dict[str, Any]


def retrieve_graph_chunks(
    question: str,
    *,
    graph_store: GraphStore,
    document_id: str | None = None,
    top_k: int = 5,
) -> list[Chunk]:
    """Find source chunks whose graph facts mention terms from the query."""
    stop_words = {"the", "and", "for", "with", "from", "what", "when", "where", "which", "who", "does", "did", "how", "why", "are", "was", "were", "has", "have", "had", "tell", "about"}
    terms = [
        word for word in re.findall(r"[\w'-]{3,}", question.casefold())
        if word not in stop_words
    ]
    facts = graph_store.find_related(terms, document_id=document_id, limit=max(top_k * 5, 20))
    chunks: dict[tuple[str, int, int], Chunk] = {}
    for fact in facts:
        key = (fact["document_id"], int(fact["page_number"]), int(fact["chunk_index"]))
        chunks.setdefault(key, {
            "text": fact["text"], "document_id": fact["document_id"],
            "filename": fact["filename"], "page_number": fact["page_number"],
            "chunk_index": fact["chunk_index"],
            "graph_facts": [{"subject": fact["subject"], "predicate": fact["predicate"], "object": fact["object"]}],
        })
    return list(chunks.values())[:max(top_k, 0)]

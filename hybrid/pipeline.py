"""Coordinate graph and vector retrieval for Hybrid RAG."""

from collections.abc import Callable
from typing import Any

try:
    from .fusion.rank import reciprocal_rank_fusion
    from .graph.indexing import index_graph_chunks
    from .graph.retrieval import retrieve_graph_chunks
    from .graph.store import GraphStore, SQLiteGraphStore
except (ImportError, ValueError):
    from fusion.rank import reciprocal_rank_fusion
    from graph.indexing import index_graph_chunks
    from graph.retrieval import retrieve_graph_chunks
    from graph.store import GraphStore, SQLiteGraphStore

Chunk = dict[str, Any]
VectorSearch = Callable[[str, int, str | None], list[Chunk]]
GraphSearch = Callable[[str, list[Chunk], int, str | None], list[Chunk]]


def index_hybrid_chunks(
    chunks: list[Chunk], *, graph_store: GraphStore | None = None
) -> int:
    """Index graph facts for chunks already stored by the vector branch."""
    return index_graph_chunks(chunks, graph_store=graph_store)


def retrieve_hybrid(
    question: str,
    *,
    vector_search: VectorSearch,
    graph_search: GraphSearch | None = None,
    graph_store: GraphStore | None = None,
    top_k: int = 5,
    document_id: str | None = None,
) -> list[Chunk]:
    """Retrieve from vector and graph branches, then fuse the source evidence."""
    vector_candidates = vector_search(question, top_k, document_id)
    if graph_search is None:
        store = graph_store or SQLiteGraphStore()
        graph_search = lambda query, _seeds, limit, doc_id: retrieve_graph_chunks(
            query, graph_store=store, top_k=limit, document_id=doc_id
        )
    graph_candidates = graph_search(question, vector_candidates, top_k, document_id)
    return reciprocal_rank_fusion(vector_candidates, graph_candidates, top_k=top_k)

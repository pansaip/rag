"""Index document chunks into the local evidence-linked graph."""

from typing import Any

try:
    from .extraction import extract_facts
    from .store import GraphStore, SQLiteGraphStore
except (ImportError, ValueError):
    from graph.extraction import extract_facts
    from graph.store import GraphStore, SQLiteGraphStore


def index_graph_chunks(
    chunks: list[dict[str, Any]], *, graph_store: GraphStore | None = None
) -> int:
    """Extract and persist graph facts; return the number of facts stored."""
    facts = extract_facts(chunks)
    if facts:
        (graph_store or SQLiteGraphStore()).add_facts(facts)
    return len(facts)

"""Coordinate the LLM Wiki with dense vector retrieval.

The wiki navigation is the primary evidence path: it ranks *titled pages* of the
selected document(s). Dense vector search then augments the result with any
relevant source chunks the wiki navigation did not already surface, so the
strategy is robust to both structured and unstructured evidence.
"""

from collections.abc import Callable
from typing import Any

try:
    from .build import build_wiki
    from .navigation import navigate_wiki, pages_to_chunks
    from .store import WikiStore
except (ImportError, ValueError):
    from build import build_wiki
    from navigation import navigate_wiki, pages_to_chunks
    from store import WikiStore

Chunk = dict[str, Any]
VectorSearch = Callable[[str, int, str | None], list[Chunk]]
WIKI_TOP_K_FACTOR = 2
MAX_WIKI_PAGES = 12


def index_wiki_chunks(chunks: list[Chunk], *, wiki_store: WikiStore | None = None) -> int:
    """Build and persist the wiki for the chunks' document; return the page count."""
    wiki = build_wiki(chunks)
    if wiki.get("document_id"):
        (wiki_store or WikiStore()).upsert_document_wiki(wiki)
    return len(wiki.get("pages", []))


def retrieve_wiki(
    question: str,
    *,
    vector_search: VectorSearch | None = None,
    wiki_store: WikiStore | None = None,
    top_k: int = 5,
    document_id: str | None = None,
) -> list[Chunk]:
    """Navigate the wiki for the selected document(s), then augment with vector chunks."""
    store = wiki_store or WikiStore()
    documents = [document_id] if document_id else store.list_document_ids()

    ranked_pages: list[Chunk] = []
    for doc in documents:
        wiki = store.get_wiki(doc)
        if not wiki.get("pages"):
            continue
        pages = navigate_wiki(question, wiki, top_k=MAX_WIKI_PAGES)
        ranked_pages.extend(pages_to_chunks(pages, document_id=doc))

    # Rank within the wiki path by navigated score (already ordered) and keep the best.
    wiki_chunks = ranked_pages[: max(top_k, 1) * WIKI_TOP_K_FACTOR]

    vector_chunks: list[Chunk] = []
    if vector_search is not None:
        vector_chunks = vector_search(question, top_k, document_id)

    return _merge_wiki_and_vector(wiki_chunks, vector_chunks, top_k)


def _merge_wiki_and_vector(
    wiki_chunks: list[Chunk], vector_chunks: list[Chunk], top_k: int
) -> list[Chunk]:
    """Wiki-navigated evidence leads; vector chunks fill in any gaps."""
    merged: list[Chunk] = []
    seen: set[tuple[str, int, int]] = set()
    for chunk in wiki_chunks:
        key = (str(chunk.get("document_id", "")), int(chunk.get("page_number", 0)), int(chunk.get("chunk_index", 0)))
        if key in seen:
            continue
        seen.add(key)
        chunk = dict(chunk)
        chunk.setdefault("score", 1.0)
        chunk["retrieval_path"] = "wiki"
        merged.append(chunk)
    for chunk in vector_chunks:
        if len(merged) >= top_k:
            break
        key = (str(chunk.get("document_id", "")), int(chunk.get("page_number", 0)), int(chunk.get("chunk_index", 0)))
        if key in seen:
            continue
        seen.add(key)
        chunk = dict(chunk)
        chunk["retrieval_path"] = "vector"
        merged.append(chunk)
    return merged[:top_k]

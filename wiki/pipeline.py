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
# Reciprocal-rank fusion constant (same convention as hybrid/fusion/rank.py):
# rank 1 -> 1/61, rank 2 -> 1/62, ... Larger ranks add little weight.
_RRF_K = 60
# Per-document navigation cap: bounds a long document's influence on the
# cross-document ranking so no single document can dominate the global top.
MAX_PER_DOC_PAGES = 12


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
    """Navigate the wiki for the selected document(s), then augment with vector chunks.

    When more than one document is considered, per-document rankings are combined
    with reciprocal-rank fusion so the best pages win by relevance rather than by
    ``list_document_ids()`` order (see the cross-document item in
    docs/IMPROVEMENT-PLAN.md). For a single document, RRF is a no-op and the
    navigated page order is preserved.
    """
    store = wiki_store or WikiStore()
    documents = [document_id] if document_id else store.list_document_ids()

    per_document: list[list[Chunk]] = []
    for doc in documents:
        wiki = store.get_wiki(doc)
        if not wiki.get("pages"):
            continue
        pages = navigate_wiki(question, wiki, top_k=MAX_PER_DOC_PAGES)
        per_document.append(pages_to_chunks(pages, document_id=doc))

    # RRF needs at least two lists to be meaningful; with one, keep its order.
    if len(per_document) <= 1:
        wiki_chunks = per_document[0][: top_k * 2] if per_document else []
    else:
        wiki_chunks = _reciprocal_rank_fuse(per_document)[: top_k * 2]

    vector_chunks: list[Chunk] = []
    if vector_search is not None:
        vector_chunks = vector_search(question, top_k, document_id)

    return _merge_wiki_and_vector(wiki_chunks, vector_chunks, top_k)


def _reciprocal_rank_fuse(per_document: list[list[Chunk]]) -> list[Chunk]:
    """Fuse per-document page rankings into a single cross-document order.

    Each document contributes ``1 / (RRF_K + rank)`` per page (rank is
    1-based within that document's own navigation order). A page ranked highly in
    two documents outranks a page ranked highly in only one, which is what makes
    the comparison fair across documents of different size and score scale. The
    navigated per-document score is preserved as ``chunk['score']`` for
    downstream use; the fusion score is only for ordering.
    """
    fused: dict[tuple[str, int, int], dict[str, Any]] = {}
    for document_pages in per_document:
        for rank, chunk in enumerate(document_pages, start=1):
            key = (
                str(chunk.get("document_id", "")),
                int(chunk.get("page_number", 0)),
                int(chunk.get("chunk_index", 0)),
            )
            entry = fused.get(key)
            if entry is None:
                entry = dict(chunk)
                entry["_rrf"] = 0.0
                fused[key] = entry
            entry["_rrf"] += 1.0 / (_RRF_K + rank)
    ordered = sorted(fused.values(), key=lambda c: -c["_rrf"])
    for chunk in ordered:
        chunk.pop("_rrf", None)
    return ordered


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

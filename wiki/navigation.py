"""Navigate the document wiki to find the pages most relevant to a question.

Navigation is the LLM Wiki strategy's distinctive step: instead of scoring raw
chunks, it ranks *titled pages* by how well the question overlaps their title,
salient terms, and body. A title match is weighted more heavily because a page
title is the strongest human-curated signal of what the page is about.

Scoring happens in a shared multilingual unit space (Latin words + Thai
character n-grams, see :mod:`wiki.tokens`) so questions in Thai, English, or a
mix rank pages correctly. A page that shares no content units with the question
scores zero and is dropped — so a Thai question about a specific page ranks
that page first instead of falling back to document order.
"""

from typing import Any

try:
    from .tokens import content_term_set, content_terms
except (ImportError, ValueError):
    from wiki.tokens import content_term_set, content_terms  # type: ignore

WIKI = dict[str, Any]
PAGE = dict[str, Any]

_TITLE_WEIGHT = 5.0
_TERM_WEIGHT = 3.0
_BODY_WEIGHT = 1.0
_MIN_PAGE_SCORE = 0.01


def _page_text(page: PAGE) -> str:
    return f"{page.get('title', '')} {page.get('summary', '')} {page.get('text', '')}"


def navigate_wiki(question: str, wiki: WIKI, *, top_k: int = 6) -> list[PAGE]:
    """Return the wiki pages most relevant to the question, ranked by score."""
    if top_k < 1:
        return []
    question_terms = content_terms(question)
    if not question_terms:
        # No content units: fall back to the document's first pages in order.
        return list(wiki.get("pages", []))[:top_k]

    scored: list[tuple[float, PAGE]] = []
    for page in wiki.get("pages", []):
        title_terms = content_term_set(str(page.get("title", "")))
        salient = {str(term) for term in page.get("terms", [])}
        body_terms = content_term_set(_page_text(page))

        score = 0.0
        for term in question_terms:
            if term in title_terms:
                score += _TITLE_WEIGHT
            if term in salient:
                score += _TERM_WEIGHT
            if term in body_terms:
                score += _BODY_WEIGHT
        if score >= _MIN_PAGE_SCORE:
            scored.append((score, page))

    scored.sort(key=lambda item: (-item[0], item[1]["page_number"], item[1]["chunk_index"]))
    ranked: list[PAGE] = []
    for score, page in scored[:top_k]:
        page = dict(page)
        page["_score"] = score
        ranked.append(page)
    return ranked


def pages_to_chunks(pages: list[PAGE], *, document_id: str | None = None) -> list[dict[str, Any]]:
    """Flatten ranked wiki pages back into citation-ready source chunks."""
    chunks: list[dict[str, Any]] = []
    for rank, page in enumerate(pages):
        if document_id is not None and page.get("document_id") != document_id:
            continue
        chunks.append(
            {
                "text": str(page.get("text", "")),
                "score": float(page.get("_score", 1.0 / (rank + 1))),
                "document_id": str(page.get("document_id", "")),
                "filename": str(page.get("filename", "")),
                "page_number": int(page.get("page_number", 0)),
                "chunk_index": int(page.get("chunk_index", 0)),
                "wiki_title": str(page.get("title", "")),
            }
        )
    return chunks

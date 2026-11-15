"""Navigate the document wiki to find the pages most relevant to a question.

Navigation is the LLM Wiki strategy's distinctive step: instead of scoring raw
chunks, it ranks *titled pages* by how well the question overlaps their title,
salient terms, and body. A title match is weighted more heavily because a page
title is the strongest human-curated signal of what the page is about.
"""

import re
from typing import Any

WIKI = dict[str, Any]
PAGE = dict[str, Any]

_WORD = re.compile(r"[A-Za-z][A-Za-z0-9'-]*")
_STOP_WORDS = {
    "the", "and", "for", "are", "was", "were", "this", "that", "with", "from",
    "has", "have", "had", "not", "but", "all", "each", "also", "than", "such",
    "what", "when", "where", "which", "who", "whose", "why", "how", "does",
    "did", "do", "is", "it", "its", "about", "tell", "give", "list", "paper",
    "document", "please", "can", "you",
}

_TITLE_WEIGHT = 5.0
_TERM_WEIGHT = 3.0
_BODY_WEIGHT = 1.0
_MIN_PAGE_SCORE = 0.01


def _question_terms(question: str) -> list[str]:
    terms: list[str] = []
    for match in _WORD.finditer(question):
        term = match.group(0).casefold().strip("'")
        if len(term) >= 3 and term not in _STOP_WORDS and term not in terms:
            terms.append(term)
    return terms


def _page_text(page: PAGE) -> str:
    return f"{page.get('title', '')} {page.get('summary', '')} {page.get('text', '')}"


def navigate_wiki(question: str, wiki: WIKI, *, top_k: int = 6) -> list[PAGE]:
    """Return the wiki pages most relevant to the question, ranked by score."""
    if top_k < 1:
        return []
    terms = _question_terms(question)
    if not terms:
        # No content terms: fall back to the document's first pages in order.
        return list(wiki.get("pages", []))[:top_k]

    scored: list[tuple[float, PAGE]] = []
    for page in wiki.get("pages", []):
        title_terms = {t.casefold().strip("'") for t in _WORD.findall(str(page.get("title", "")))}
        salient = {str(t).casefold() for t in page.get("terms", [])}
        body = {t.casefold() for t in _WORD.findall(_page_text(page))}
        score = 0.0
        for term in terms:
            if term in title_terms:
                score += _TITLE_WEIGHT
            if term in salient:
                score += _TERM_WEIGHT
            if term in body:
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

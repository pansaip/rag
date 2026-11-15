"""Deterministically build a structured, interlinked wiki from document chunks.

The builder has no model dependency so the wiki is reproducible and easy to
test. It turns flat ingestion chunks into:

- **pages** — titled sections of the document (each backed by a source chunk,
  so a page always maps back to a real citation location);
- **links** — interlinks shared between pages that mention the same salient
  terms, which is what makes the structure a *wiki* rather than a list.
"""

import re
from collections import Counter
from typing import Any, TypedDict

Chunk = dict[str, Any]

MIN_TITLE_WORDS = 2
MAX_TITLE_CHARS = 64
MAX_SUMMARY_CHARS = 280
MIN_PAGE_TITLE = "Overview"

_STOP_WORDS = {
    "the", "and", "for", "are", "was", "were", "this", "that", "with", "from",
    "has", "have", "had", "not", "but", "all", "each", "also", "than", "such",
    "into", "over", "under", "when", "which", "where", "while", "there",
    "their", "them", "then", "its", "per", "via", "due", "however", "therefore",
}

_WORD = re.compile(r"[A-Za-z][A-Za-z0-9'-]*")


def _metadata(chunk: Chunk) -> dict[str, Any]:
    metadata = chunk.get("metadata", chunk)
    return metadata if isinstance(metadata, dict) else {}


def _tokens(text: str) -> list[str]:
    return [match.group(0) for match in _WORD.finditer(text)]


def _salient_terms(text: str, limit: int = 12) -> list[str]:
    """Rank content terms by frequency, dropping stop words and short tokens."""
    counts: Counter[str] = Counter()
    for token in _tokens(text):
        lowered = token.casefold().strip("'")
        if len(lowered) < 4 or lowered in _STOP_WORDS:
            continue
        counts[lowered] += 1
    return [term for term, _ in counts.most_common(limit)]


def _title_candidates(chunk: Chunk) -> list[str]:
    """Return plausible heading titles from the start of a chunk, most likely first."""
    text = str(chunk.get("text", "")).strip()
    if not text:
        return []
    candidates: list[str] = []
    for raw_line in text.splitlines()[:4]:
        line = raw_line.strip()
        if not line or len(line) > MAX_TITLE_CHARS:
            continue
        line = line.rstrip(":-.")
        words = _tokens(line)
        if not words or len(words) > 8:
            continue
        if line.casefold() == line:
            continue  # an all-lowercase line is prose, not a heading
        if words[0].casefold() in _STOP_WORDS:
            continue
        candidates.append(line)
    return candidates


def _first_sentence(text: str) -> str:
    match = re.search(r"[^.!?…]{8,}?[.!?…]", text)
    sentence = match.group(0).strip() if match else text.strip()
    if len(sentence) > MAX_SUMMARY_CHARS:
        sentence = sentence[:MAX_SUMMARY_CHARS].rstrip() + "…"
    return sentence


def _page_title(chunk: Chunk) -> str:
    text = str(chunk.get("text", "")).strip()
    for candidate in _title_candidates(chunk):
        if len(_tokens(candidate)) >= MIN_TITLE_WORDS:
            return candidate
    fallback = _first_sentence(text)[:MAX_TITLE_CHARS]
    return fallback or MIN_PAGE_TITLE


def build_wiki(chunks: list[Chunk]) -> dict[str, Any]:
    """Build the document's wiki: titled pages plus interlinks."""
    pages: list[dict[str, Any]] = []
    for chunk in chunks:
        metadata = _metadata(chunk)
        document_id = str(metadata.get("document_id", ""))
        text = str(chunk.get("text", "")).strip()
        if not text or not document_id:
            continue
        title = _page_title(chunk)
        pages.append(
            {
                "page_key": f"{document_id}:{int(metadata.get('page_number', 0))}:{int(metadata.get('chunk_index', 0))}",
                "document_id": document_id,
                "filename": str(metadata.get("filename", "")),
                "page_number": int(metadata.get("page_number", 0)),
                "chunk_index": int(metadata.get("chunk_index", 0)),
                "title": title,
                "summary": _first_sentence(text),
                "text": text,
                "terms": _salient_terms(title + " " + text),
            }
        )

    # Interlink pages that share salient terms. Only keep terms used by 2+ pages
    # so links are genuinely cross-references, and cap each page's link list.
    term_to_pages: dict[str, list[int]] = {}
    for index, page in enumerate(pages):
        for term in page["terms"]:
            term_to_pages.setdefault(term, []).append(index)
    shared_terms = {
        term: indices for term, indices in term_to_pages.items() if len(indices) >= 2
    }
    for index, page in enumerate(pages):
        link_targets: set[int] = set()
        for term in page["terms"]:
            for other in shared_terms.get(term, []):
                if other != index:
                    link_targets.add(other)
        page["links"] = sorted(link_targets)[:10]

    return {
        "document_id": pages[0]["document_id"] if pages else "",
        "pages": pages,
    }

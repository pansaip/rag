"""Deterministically build a structured, interlinked wiki from document chunks.

The builder has no model dependency so the wiki is reproducible and easy to
test. It turns flat ingestion chunks into:

- **pages** — titled sections of the document (each backed by a source chunk,
  so a page always maps back to a real citation location);
- **links** — interlinks shared between pages that mention the same salient
  terms, which is what makes the structure a *wiki* rather than a list.

Title and salient-term extraction are multilingual (Thai + Latin) via
:mod:`wiki.tokens`, so documents in either language get the same treatment.
"""

import re
from typing import Any, TypedDict

try:
    from .tokens import STOP_WORDS, salient_terms, word_units
except (ImportError, ValueError):
    from wiki.tokens import STOP_WORDS, salient_terms, word_units  # type: ignore

Chunk = dict[str, Any]

MIN_TITLE_WORDS = 2
MAX_TITLE_CHARS = 64
MAX_SUMMARY_CHARS = 280
MIN_PAGE_TITLE = "Overview"

_FIRST_SENTENCE = re.compile(r"[^.!?…]{8,}?[.!?…]")


def _metadata(chunk: Chunk) -> dict[str, Any]:
    metadata = chunk.get("metadata", chunk)
    return metadata if isinstance(metadata, dict) else {}


def _first_sentence(text: str) -> str:
    match = _FIRST_SENTENCE.search(text)
    sentence = match.group(0).strip() if match else text.strip()
    if len(sentence) > MAX_SUMMARY_CHARS:
        sentence = sentence[:MAX_SUMMARY_CHARS].rstrip() + "…"
    return sentence


def _page_title(chunk: Chunk) -> str:
    text = str(chunk.get("text", "")).strip()
    for raw_line in text.splitlines()[:4]:
        line = raw_line.strip().rstrip(":-.")
        if not line or len(line) > MAX_TITLE_CHARS:
            continue
        words = word_units(line)
        # A heading is short and starts with a content word. A single Thai run
        # is a legitimate heading on its own (Thai headings are often one
        # word); a Latin heading still needs at least two words.
        has_thai = any(not word.isascii() for word in words)
        if not (1 if has_thai else MIN_TITLE_WORDS) <= len(words) <= 8:
            continue
        if line.islower() and not any(ord(c) > 127 for c in line):
            continue
        if words and words[0] in STOP_WORDS:
            continue
        return line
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
                "terms": salient_terms(title + " " + text),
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

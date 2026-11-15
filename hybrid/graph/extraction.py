"""Extract lightweight, evidence-linked entity relations from chunks.

The initial extractor uses deterministic surface patterns and has no model
dependency. Its relations are retrieval hints; source chunks remain the answer
evidence.
"""

import re
from typing import Any, TypedDict

Chunk = dict[str, Any]


class GraphFact(TypedDict):
    """A relation extracted from a source chunk."""

    subject: str
    predicate: str
    object: str
    document_id: str
    page_number: int
    chunk_index: int
    filename: str
    text: str


_ENTITY = re.compile(r"\b(?:[A-Z][\w'-]*)(?:\s+[A-Z][\w'-]*){0,3}\b")
_RELATION = re.compile(
    r"\b(is|are|was|were|has|have|had|includes|included|contains|contained|"
    r"uses|used|created|founded|developed|works? for|located in|part of)\b",
    re.IGNORECASE,
)
_NON_ENTITY_SENTENCE_STARTS = {"a", "an", "it", "the", "this", "we", "they", "he", "she"}


def extract_facts(chunks: list[Chunk]) -> list[GraphFact]:
    """Extract simple subject-relation-object facts with source references."""
    facts: list[GraphFact] = []
    seen: set[tuple[str, str, str, str, int, int]] = set()
    for chunk in chunks:
        text = str(chunk.get("text", ""))
        metadata = chunk.get("metadata", chunk)
        if not isinstance(metadata, dict):
            continue
        document_id = str(metadata.get("document_id", ""))
        if not text.strip() or not document_id:
            continue
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
            entities = [match.group(0).strip() for match in _ENTITY.finditer(sentence)]
            # Skip sentence-initial articles and pronouns while retaining proper names.
            if entities and entities[0].casefold() in _NON_ENTITY_SENTENCE_STARTS:
                entities = entities[1:]
            relation_match = _RELATION.search(sentence)
            if len(entities) < 2 or not relation_match:
                continue
            subject, obj = entities[0], entities[1]
            relation = relation_match.group(0).casefold()
            page_number = int(metadata.get("page_number", 0))
            chunk_index = int(metadata.get("chunk_index", 0))
            key = (subject.casefold(), relation, obj.casefold(), document_id, page_number, chunk_index)
            if key in seen:
                continue
            seen.add(key)
            facts.append({
                "subject": subject,
                "predicate": relation,
                "object": obj,
                "document_id": document_id,
                "page_number": page_number,
                "chunk_index": chunk_index,
                "filename": str(metadata.get("filename", "")),
                "text": text,
            })
    return facts

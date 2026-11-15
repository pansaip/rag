"""Rank fusion for vector and graph evidence candidates."""

from typing import Any

Chunk = dict[str, Any]


def _chunk_key(chunk: Chunk) -> tuple[str, int, int]:
    return (
        str(chunk.get("document_id", "")),
        int(chunk.get("page_number", 0)),
        int(chunk.get("chunk_index", 0)),
    )


def reciprocal_rank_fusion(
    vector_candidates: list[Chunk],
    graph_candidates: list[Chunk],
    *,
    top_k: int = 5,
    rank_constant: int = 60,
    vector_weight: float = 1.0,
    graph_weight: float = 1.0,
) -> list[Chunk]:
    """Merge ranked candidates, deduplicate source chunks, and retain evidence metadata."""
    if top_k < 1 or rank_constant < 1:
        return []

    scores: dict[tuple[str, int, int], float] = {}
    chunks: dict[tuple[str, int, int], Chunk] = {}
    for weight, candidates in (
        (vector_weight, vector_candidates),
        (graph_weight, graph_candidates),
    ):
        for rank, candidate in enumerate(candidates, start=1):
            key = _chunk_key(candidate)
            if not key[0] or not str(candidate.get("text", "")).strip():
                continue
            scores[key] = scores.get(key, 0.0) + weight / (rank_constant + rank)
            chunks.setdefault(key, candidate)

    ordered = sorted(scores, key=lambda key: (-scores[key], key))[:top_k]
    return [
        {**chunks[key], "hybrid_score": scores[key]}
        for key in ordered
    ]

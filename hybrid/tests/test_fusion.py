"""Tests for Reciprocal Rank Fusion in the Hybrid RAG pipeline."""

import unittest

from hybrid.fusion.rank import reciprocal_rank_fusion


class ReciprocalRankFusionTest(unittest.TestCase):
    def test_empty_candidates_return_empty_list(self) -> None:
        self.assertEqual(reciprocal_rank_fusion([], []), [])
        self.assertEqual(reciprocal_rank_fusion([], [], top_k=0), [])
        self.assertEqual(reciprocal_rank_fusion([], [], rank_constant=0), [])

    def test_single_branch_candidates_are_ranked_by_rank_constant(self) -> None:
        vector_candidates = [
            {"document_id": "doc1", "page_number": 1, "chunk_index": 0, "text": "First chunk"},
            {"document_id": "doc1", "page_number": 1, "chunk_index": 1, "text": "Second chunk"},
        ]
        fused = reciprocal_rank_fusion(vector_candidates, [], rank_constant=60, top_k=5)
        self.assertEqual(len(fused), 2)
        self.assertEqual(fused[0]["chunk_index"], 0)
        self.assertAlmostEqual(fused[0]["hybrid_score"], 1.0 / (60 + 1))
        self.assertAlmostEqual(fused[1]["hybrid_score"], 1.0 / (60 + 2))

    def test_overlapping_candidates_accumulate_scores_from_both_branches(self) -> None:
        shared = {"document_id": "doc1", "page_number": 1, "chunk_index": 0, "text": "Shared chunk"}
        vector_only = {"document_id": "doc1", "page_number": 1, "chunk_index": 1, "text": "Vector only"}
        graph_only = {"document_id": "doc1", "page_number": 2, "chunk_index": 0, "text": "Graph only"}

        vector_candidates = [shared, vector_only]
        graph_candidates = [shared, graph_only]

        fused = reciprocal_rank_fusion(vector_candidates, graph_candidates, rank_constant=60)
        # Shared is rank 1 in both: 1/(60+1) + 1/(60+1) = 2/61 ≈ 0.03278
        # Vector only is rank 2 in vector: 1/(60+2) = 1/62 ≈ 0.01613
        # Graph only is rank 2 in graph: 1/(60+2) = 1/62 ≈ 0.01613
        self.assertEqual(fused[0]["text"], "Shared chunk")
        self.assertAlmostEqual(fused[0]["hybrid_score"], (1.0 / 61) + (1.0 / 61))
        self.assertEqual(len(fused), 3)

    def test_custom_branch_weights(self) -> None:
        chunk_v = {"document_id": "d1", "page_number": 1, "chunk_index": 0, "text": "Chunk V"}
        chunk_g = {"document_id": "d2", "page_number": 1, "chunk_index": 0, "text": "Chunk G"}

        fused = reciprocal_rank_fusion(
            [chunk_v],
            [chunk_g],
            vector_weight=2.0,
            graph_weight=0.5,
            rank_constant=60,
        )
        self.assertEqual(fused[0]["text"], "Chunk V")
        self.assertAlmostEqual(fused[0]["hybrid_score"], 2.0 / 61)
        self.assertEqual(fused[1]["text"], "Chunk G")
        self.assertAlmostEqual(fused[1]["hybrid_score"], 0.5 / 61)

    def test_top_k_limits_results(self) -> None:
        vector_candidates = [
            {"document_id": f"d{i}", "page_number": 1, "chunk_index": 0, "text": f"Chunk {i}"}
            for i in range(10)
        ]
        fused = reciprocal_rank_fusion(vector_candidates, [], top_k=3)
        self.assertEqual(len(fused), 3)

    def test_invalid_chunks_skipped(self) -> None:
        invalid_candidates = [
            {"document_id": "", "page_number": 1, "chunk_index": 0, "text": "Missing doc id"},
            {"document_id": "d1", "page_number": 1, "chunk_index": 0, "text": "   "},
        ]
        fused = reciprocal_rank_fusion(invalid_candidates, [])
        self.assertEqual(fused, [])


if __name__ == "__main__":
    unittest.main()

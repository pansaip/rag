"""Tests for hybrid pipeline coordination."""

import unittest
from unittest.mock import MagicMock

from hybrid.pipeline import index_hybrid_chunks, retrieve_hybrid


class HybridPipelineTest(unittest.TestCase):
    def test_index_hybrid_chunks_delegates_to_graph_store(self) -> None:
        mock_store = MagicMock()
        chunks = [
            {
                "text": "Microsoft was created by Bill Gates.",
                "metadata": {
                    "document_id": "doc-msft",
                    "filename": "msft.pdf",
                    "page_number": 1,
                    "chunk_index": 0,
                },
            }
        ]
        count = index_hybrid_chunks(chunks, graph_store=mock_store)
        self.assertEqual(count, 1)
        mock_store.add_facts.assert_called_once()

    def test_retrieve_hybrid_merges_vector_and_graph_results(self) -> None:
        vector_chunk = {
            "text": "Vector evidence",
            "document_id": "doc-v",
            "filename": "v.pdf",
            "page_number": 1,
            "chunk_index": 0,
        }
        graph_chunk = {
            "text": "Graph evidence",
            "document_id": "doc-g",
            "filename": "g.pdf",
            "page_number": 1,
            "chunk_index": 0,
        }

        vector_search = MagicMock(return_value=[vector_chunk])
        graph_search = MagicMock(return_value=[graph_chunk])

        results = retrieve_hybrid(
            "test query",
            vector_search=vector_search,
            graph_search=graph_search,
            top_k=5,
            document_id="doc-v",
        )

        vector_search.assert_called_once_with("test query", 5, "doc-v")
        graph_search.assert_called_once_with("test query", [vector_chunk], 5, "doc-v")
        self.assertEqual(len(results), 2)
        doc_ids = {r["document_id"] for r in results}
        self.assertEqual(doc_ids, {"doc-v", "doc-g"})
        for r in results:
            self.assertIn("hybrid_score", r)


if __name__ == "__main__":
    unittest.main()

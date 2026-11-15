"""Tests for vector adapter and store functionality."""

import unittest
from unittest.mock import MagicMock

from hybrid.vector.retrieval import retrieve_vector_chunks


class VectorAdapterTest(unittest.TestCase):
    def test_retrieve_vector_chunks_forwards_parameters(self) -> None:
        mock_search = MagicMock(return_value=[{"text": "result"}])
        res = retrieve_vector_chunks("query", search=mock_search, top_k=3, document_id="doc-1")
        mock_search.assert_called_once_with("query", 3, "doc-1")
        self.assertEqual(res, [{"text": "result"}])

    def test_retrieve_vector_chunks_with_zero_top_k_returns_empty(self) -> None:
        mock_search = MagicMock()
        res = retrieve_vector_chunks("query", search=mock_search, top_k=0)
        mock_search.assert_not_called()
        self.assertEqual(res, [])


if __name__ == "__main__":
    unittest.main()

"""Tests for the LLM Wiki pipeline (wiki navigation + vector augmentation)."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from wiki.pipeline import index_wiki_chunks, retrieve_wiki
from wiki.store import WikiStore


DOC = "cccccccc-cccc-cccc-cccc-cccccccccccc"


def make_chunks(document_id=DOC):
    return [
        {
            "text": "The retrieval architecture achieves strong recall on the benchmark.",
            "metadata": {"document_id": document_id, "filename": "paper.pdf", "page_number": 1, "chunk_index": 0},
        },
        {
            "text": "Training uses gradient descent over the corpus.",
            "metadata": {"document_id": document_id, "filename": "paper.pdf", "page_number": 2, "chunk_index": 1},
        },
    ]


class PipelineTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = WikiStore(Path(self._tmp.name) / "wiki.sqlite3")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_index_wiki_chunks_builds_and_persists(self) -> None:
        pages = index_wiki_chunks(make_chunks(), wiki_store=self.store)
        self.assertEqual(pages, 2)
        self.assertIn(DOC, self.store.list_document_ids())

    def test_retrieve_uses_wiki_navigation_for_selected_document(self) -> None:
        index_wiki_chunks(make_chunks(), wiki_store=self.store)
        results = retrieve_wiki(
            "How does the retrieval architecture do?",
            wiki_store=self.store,
            top_k=5,
            document_id=DOC,
        )
        self.assertTrue(results)
        self.assertTrue(all(c["retrieval_path"] == "wiki" for c in results))
        self.assertTrue(all(c["document_id"] == DOC for c in results))

    def test_retrieve_augments_with_vector_chunks(self) -> None:
        index_wiki_chunks(make_chunks(), wiki_store=self.store)
        vector_extra = {
            "text": "An appendix fact the wiki did not rank first.",
            "document_id": DOC,
            "filename": "paper.pdf",
            "page_number": 9,
            "chunk_index": 5,
            "score": 0.4,
        }
        vector_search = MagicMock(return_value=[vector_extra])
        results = retrieve_wiki(
            "retrieval architecture",
            vector_search=vector_search,
            wiki_store=self.store,
            top_k=5,
            document_id=DOC,
        )
        paths = {c["retrieval_path"] for c in results}
        self.assertIn("wiki", paths)
        self.assertIn("vector", paths)
        vector_search.assert_called_once()

    def test_retrieve_without_vector_search_returns_only_wiki(self) -> None:
        index_wiki_chunks(make_chunks(), wiki_store=self.store)
        results = retrieve_wiki("retrieval", wiki_store=self.store, top_k=5, document_id=DOC)
        self.assertTrue(results)
        self.assertTrue(all(c["retrieval_path"] == "wiki" for c in results))

    def test_retrieve_unknown_document_returns_empty(self) -> None:
        results = retrieve_wiki("anything", wiki_store=self.store, top_k=5, document_id="99999999-9999-9999-9999-999999999999")
        self.assertEqual(results, [])


if __name__ == "__main__":
    unittest.main()

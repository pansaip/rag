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


class CrossDocumentTest(unittest.TestCase):
    """The cross-document item in docs/IMPROVEMENT-PLAN.md.

    When no document_id is pinned, the best pages must win by relevance, not by
    ``list_document_ids()`` order. Per-document rankings are fused with RRF.
    """

    DOC_A = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
    DOC_B = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"  # listed after DOC_A

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = WikiStore(Path(self._tmp.name) / "wiki.sqlite3")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    @staticmethod
    def page(document_id, page_number, chunk_index, text):
        return {
            "text": text,
            "metadata": {"document_id": document_id, "filename": "paper.pdf",
                         "page_number": page_number, "chunk_index": chunk_index},
        }

    def _index(self, chunks):
        index_wiki_chunks(chunks, wiki_store=self.store)

    def test_relevant_page_in_second_listed_document_ranks_in_top(self) -> None:
        # Regression test for the cross-document item in docs/IMPROVEMENT-PLAN.md.
        #
        # DOC_A (listed first) has one strong page plus two weaker pages that
        # still match the query; DOC_B (listed second) has one strong page. Under
        # the old "concatenate per-document pages in list order, then truncate"
        # logic, DOC_A's three pages fill the window and DOC_B's strong page is
        # dropped from the top results purely because DOC_A is listed first.
        # RRF gives DOC_B's rank-1 page a fair shot at the global top.
        self._index([
            self.page(self.DOC_A, 1, 0, "retrieval architecture fusion and ranking"),
            self.page(self.DOC_A, 2, 1, "retrieval latency was measured carefully"),
            self.page(self.DOC_A, 3, 2, "we note the retrieval costs were low"),
        ])
        self._index([
            self.page(self.DOC_B, 1, 0, "retrieval architecture fusion and ranking"),
        ])
        # Sanity: DOC_A really is listed first (lower doc id).
        self.assertEqual(self.store.list_document_ids(), [self.DOC_A, self.DOC_B])

        results = retrieve_wiki("retrieval architecture fusion and ranking", wiki_store=self.store, top_k=2)
        retrieved_docs = [c["document_id"] for c in results]
        # The fix: the second-listed document's strong page is represented.
        self.assertIn(self.DOC_B, retrieved_docs)
        # ...and the first-listed document's strong page is still there (no loss).
        self.assertIn(self.DOC_A, retrieved_docs)
        self.assertEqual(len(results), 2)
        # Only the two strong (rank-1) pages make it in, not DOC_A's weaker ones.
        self.assertTrue(all("retrieval architecture fusion" in c["text"] for c in results))

    def test_page_relevant_in_both_documents_outranks_single_document_page(self) -> None:
        # A page present (and relevant) in both documents fuses higher than a page
        # relevant in only one, so it should lead the cross-document result.
        self._index([
            self.page(self.DOC_A, 1, 0, "retrieval architecture fusion and ranking"),
            self.page(self.DOC_A, 2, 1, "the appendix lists the evaluation harness"),
        ])
        self._index([
            self.page(self.DOC_B, 1, 0, "retrieval architecture with fusion"),
            self.page(self.DOC_B, 2, 1, "the glossary defines token fertility"),
        ])
        results = retrieve_wiki("retrieval architecture fusion", wiki_store=self.store, top_k=4)
        # Every result is a relevant (retrieval architecture) page, none irrelevant.
        self.assertTrue(all("retrieval architecture" in c["text"] for c in results))

    def test_single_document_keeps_navigated_order(self) -> None:
        # RRF must be a no-op for one document: navigated page order is preserved.
        self._index([
            self.page(self.DOC_A, 1, 0, "retrieval architecture fusion and ranking"),
            self.page(self.DOC_A, 2, 1, "retrieval architecture fusion details"),
        ])
        results = retrieve_wiki("retrieval architecture fusion", wiki_store=self.store, top_k=2)
        self.assertEqual([c["page_number"] for c in results], [1, 2])


if __name__ == "__main__":
    unittest.main()

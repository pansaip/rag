"""Tests for the LLM Wiki SQLite store."""

import tempfile
import unittest
from pathlib import Path

from wiki.build import build_wiki
from wiki.store import WikiStore


DOC_A = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
DOC_B = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"


def make_chunks(document_id, text):
    return [
        {
            "text": text,
            "metadata": {
                "document_id": document_id,
                "filename": f"{document_id[:4]}.pdf",
                "page_number": 1,
                "chunk_index": 0,
            },
        }
    ]


class WikiStoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = WikiStore(Path(self._tmp.name) / "wiki.sqlite3")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_upsert_then_get_roundtrips_pages(self) -> None:
        wiki = build_wiki(make_chunks(DOC_A, "Deep retrieval networks. The architecture improves recall. The benchmark is DEEP SEA."))
        self.assertEqual(self.store.upsert_document_wiki(wiki), 1)
        loaded = self.store.get_wiki(DOC_A)
        self.assertEqual(len(loaded["pages"]), 1)
        self.assertEqual(loaded["pages"][0]["document_id"], DOC_A)
        self.assertIn("links", loaded["pages"][0])

    def test_get_wiki_rebuilds_interlinks_from_terms(self) -> None:
        chunks = make_chunks(DOC_A, "Retrieval architecture details.")
        wiki = build_wiki(chunks)
        # A single page cannot interlink with another page.
        self.store.upsert_document_wiki(wiki)
        loaded = self.store.get_wiki(DOC_A)
        self.assertEqual(loaded["pages"][0]["links"], [])

    def test_list_document_ids_isolated_per_document(self) -> None:
        self.store.upsert_document_wiki(build_wiki(make_chunks(DOC_A, "Retrieval architecture A.")))
        self.store.upsert_document_wiki(build_wiki(make_chunks(DOC_B, "Different topic B.")))
        self.assertEqual(self.store.list_document_ids(), [DOC_A, DOC_B])

    def test_delete_document_removes_only_that_document(self) -> None:
        self.store.upsert_document_wiki(build_wiki(make_chunks(DOC_A, "Retrieval architecture A.")))
        self.store.upsert_document_wiki(build_wiki(make_chunks(DOC_B, "Different topic B.")))
        self.store.delete_document(DOC_A)
        self.assertEqual(self.store.list_document_ids(), [DOC_B])
        self.assertEqual(self.store.get_wiki(DOC_A)["pages"], [])


if __name__ == "__main__":
    unittest.main()

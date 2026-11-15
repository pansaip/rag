"""Tests for graph extraction, SQLite storage, indexing, and retrieval."""

import tempfile
import unittest
from pathlib import Path

from hybrid.graph.extraction import extract_facts
from hybrid.graph.indexing import index_graph_chunks
from hybrid.graph.retrieval import retrieve_graph_chunks
from hybrid.graph.store import SQLiteGraphStore


class GraphExtractionTest(unittest.TestCase):
    def test_extract_facts_identifies_relations_and_entities(self) -> None:
        chunks = [
            {
                "text": "Alice works for TechCorp in 2024. The company uses Python.",
                "metadata": {
                    "document_id": "doc-123",
                    "filename": "doc.pdf",
                    "page_number": 1,
                    "chunk_index": 0,
                },
            }
        ]
        facts = extract_facts(chunks)
        self.assertTrue(len(facts) >= 1)
        first_fact = facts[0]
        self.assertEqual(first_fact["subject"], "Alice")
        self.assertEqual(first_fact["predicate"], "works for")
        self.assertEqual(first_fact["object"], "TechCorp")
        self.assertEqual(first_fact["document_id"], "doc-123")
        self.assertEqual(first_fact["page_number"], 1)
        self.assertEqual(first_fact["chunk_index"], 0)

    def test_extract_facts_ignores_empty_or_missing_metadata(self) -> None:
        self.assertEqual(extract_facts([]), [])
        self.assertEqual(extract_facts([{"text": "No metadata"}]), [])
        self.assertEqual(extract_facts([{"text": "", "metadata": {"document_id": "doc-1"}}]), [])


class SQLiteGraphStoreTest(unittest.TestCase):
    def test_store_and_retrieve_related_facts(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "test_graph.sqlite3"
            store = SQLiteGraphStore(path=db_path)

            facts = [
                {
                    "subject": "Gemini",
                    "predicate": "developed",
                    "object": "Google",
                    "document_id": "doc-1",
                    "page_number": 1,
                    "chunk_index": 0,
                    "filename": "ai.pdf",
                    "text": "Gemini was developed by Google.",
                },
                {
                    "subject": "Qwen",
                    "predicate": "developed",
                    "object": "Alibaba",
                    "document_id": "doc-2",
                    "page_number": 1,
                    "chunk_index": 0,
                    "filename": "qwen.pdf",
                    "text": "Qwen was developed by Alibaba.",
                },
            ]
            store.add_facts(facts)

            # Search by entity "Google"
            results = store.find_related(["Google"])
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0]["subject"], "Gemini")

            # Search with document filter
            doc2_results = store.find_related(["Alibaba"], document_id="doc-2")
            self.assertEqual(len(doc2_results), 1)
            self.assertEqual(doc2_results[0]["object"], "Alibaba")

            # Search with non-matching document filter
            no_results = store.find_related(["Google"], document_id="doc-2")
            self.assertEqual(no_results, [])

            # Delete document
            store.delete_document("doc-1")
            self.assertEqual(store.find_related(["Google"]), [])
            self.assertEqual(len(store.find_related(["Alibaba"])), 1)


class GraphRetrievalTest(unittest.TestCase):
    def test_retrieve_graph_chunks_returns_evidence_chunks(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "retrieval_graph.sqlite3"
            store = SQLiteGraphStore(path=db_path)

            chunks = [
                {
                    "text": "Tesla was founded by Elon Musk in California.",
                    "metadata": {
                        "document_id": "doc-tesla",
                        "filename": "tesla.pdf",
                        "page_number": 1,
                        "chunk_index": 0,
                    },
                }
            ]
            indexed_count = index_graph_chunks(chunks, graph_store=store)
            self.assertEqual(indexed_count, 1)

            retrieved = retrieve_graph_chunks(
                "Who founded Tesla?",
                graph_store=store,
                top_k=5,
            )
            self.assertEqual(len(retrieved), 1)
            self.assertEqual(retrieved[0]["document_id"], "doc-tesla")
            self.assertEqual(retrieved[0]["page_number"], 1)
            self.assertIn("graph_facts", retrieved[0])
            self.assertEqual(retrieved[0]["graph_facts"][0]["subject"], "Tesla")


if __name__ == "__main__":
    unittest.main()

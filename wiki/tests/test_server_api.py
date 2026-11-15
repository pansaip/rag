"""Tests for the FastAPI endpoints in wiki/server.py."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
from uuid import uuid4

from fastapi.testclient import TestClient

from wiki import server


class ServerApiTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.data_dir = Path(self.temp_dir.name) / "data"
        self.pdf_dir = self.data_dir / "pdfs"

        self.env_patch = patch.dict(
            os.environ,
            {"WIKI_DATA_DIR": str(self.data_dir), "LLM_API_KEY": "test-key", "LLM_MODEL": "mock-model"},
        )
        self.env_patch.start()
        self.data_patch = patch.object(server, "DATA_DIR", self.data_dir)
        self.data_patch.start()
        self.pdf_patch = patch.object(server, "PDF_DIR", self.pdf_dir)
        self.pdf_patch.start()

        self.client = TestClient(server.app)

    def tearDown(self) -> None:
        self.client.close()
        self.pdf_patch.stop()
        self.data_patch.stop()
        self.env_patch.stop()
        self.temp_dir.cleanup()

    def test_health_endpoint(self) -> None:
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok", "strategy": "llm-wiki"})

    def test_upload_document_validation(self) -> None:
        res = self.client.post("/documents", files={"file": ("test.txt", b"%PDF-1.7", "application/pdf")})
        self.assertEqual(res.status_code, 400)
        res = self.client.post("/documents", files={"file": ("test.pdf", b"%PDF-1.7", "text/plain")})
        self.assertEqual(res.status_code, 400)
        res = self.client.post("/documents", files={"file": ("test.pdf", b"not-a-pdf", "application/pdf")})
        self.assertEqual(res.status_code, 400)

    def test_upload_indexes_vector_and_wiki(self) -> None:
        pdf_bytes = b"%PDF-1.7 Sample valid PDF bytes for deduplication test"
        mock_chunks = [{
            "text": "The retrieval architecture improves recall on the benchmark.",
            "metadata": {"document_id": "replaced", "filename": "sample.pdf", "page_number": 1, "chunk_index": 0},
        }]
        with (
            patch.object(server, "extract_and_chunk_pdf", return_value=(1, mock_chunks)),
            patch.object(server.vector_store, "store_chunks") as mock_store,
            patch.object(server, "index_wiki_chunks") as mock_wiki,
            patch.object(server.vector_store, "list_indexed_documents", return_value=[]),
        ):
            res = self.client.post("/documents", files={"file": ("sample.pdf", pdf_bytes, "application/pdf")})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["status"], "stored")
        mock_store.assert_called_once()
        mock_wiki.assert_called_once()
        self.assertTrue(server._pdf_path(res.json()["document_id"]).is_file())

    def test_upload_duplicate_detection(self) -> None:
        pdf_bytes = b"%PDF-1.7 Dedupe me"
        mock_chunks = [{
            "text": "Some text",
            "metadata": {"document_id": "x", "filename": "sample.pdf", "page_number": 1, "chunk_index": 0},
        }]
        with (
            patch.object(server, "extract_and_chunk_pdf", return_value=(1, mock_chunks)),
            patch.object(server.vector_store, "store_chunks"),
            patch.object(server, "index_wiki_chunks"),
            patch.object(server.vector_store, "list_indexed_documents") as mock_list,
        ):
            res1 = self.client.post("/documents", files={"file": ("sample.pdf", pdf_bytes, "application/pdf")})
            doc_id = res1.json()["document_id"]
            mock_list.return_value = [{"document_id": doc_id, "filename": "sample.pdf", "chunk_count": 1}]
            res2 = self.client.post("/documents", files={"file": ("sample.pdf", pdf_bytes, "application/pdf")})
        self.assertTrue(res2.json()["duplicate"])
        self.assertEqual(res2.json()["document_id"], doc_id)

    def test_list_documents_reports_pdf_availability(self) -> None:
        doc_id = str(uuid4())
        with (
            patch.object(server.vector_store, "list_indexed_documents",
                         return_value=[{"document_id": doc_id, "filename": "a.pdf", "chunk_count": 3}]),
            patch.object(server, "_pdf_path", return_value=Path("/nonexistent/a.pdf")),
        ):
            res = self.client.get("/documents")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["documents"][0]["pdf_available"], False)

    def test_delete_cleans_up_vector_wiki_and_pdf(self) -> None:
        valid_id = str(uuid4())
        server._save_pdf(valid_id, b"%PDF-1.7 File to delete")
        mock_wiki_store = MagicMock()
        with (
            patch.object(server.vector_store, "indexed_document_exists", return_value=True),
            patch.object(server.vector_store, "delete_indexed_document", return_value=True) as mock_del_vec,
            patch.object(server, "WikiStore", return_value=mock_wiki_store),
        ):
            res = self.client.delete(f"/documents/{valid_id}")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json(), {"document_id": valid_id, "deleted": True})
        mock_del_vec.assert_called_once_with(valid_id)
        mock_wiki_store.delete_document.assert_called_once_with(valid_id)
        self.assertFalse(server._pdf_path(valid_id).exists())

    def test_invalid_uuid_returns_422(self) -> None:
        self.assertEqual(self.client.get("/documents/not-a-uuid/pdf").status_code, 422)
        self.assertEqual(self.client.delete("/documents/not-a-uuid").status_code, 422)

    def test_blank_question_validation(self) -> None:
        self.assertEqual(self.client.post("/search", json={"question": "   "}).status_code, 422)
        self.assertEqual(self.client.post("/chat", json={"question": "   "}).status_code, 422)

    def test_get_document_wiki_returns_titled_pages(self) -> None:
        doc_id = str(uuid4())
        mock_wiki_store = MagicMock()
        mock_wiki_store.get_wiki.return_value = {
            "document_id": doc_id,
            "pages": [
                {"page_number": 1, "chunk_index": 0, "title": "บทคัดย่อ", "summary": "สรุป",
                 "text": "ตัวเต็ม", "terms": ["โมเดล"], "links": [1]},
                {"page_number": 2, "chunk_index": 1, "title": "บทนำ", "summary": "",
                 "text": "body", "terms": [], "links": [0]},
            ],
        }
        with (
            patch.object(server.vector_store, "indexed_document_exists", return_value=True),
            patch.object(server, "WikiStore", return_value=mock_wiki_store),
        ):
            res = self.client.get(f"/documents/{doc_id}/wiki")
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["document_id"], doc_id)
        self.assertEqual(body["page_count"], 2)
        self.assertEqual(body["pages"][0]["title"], "บทคัดย่อ")
        self.assertEqual(body["pages"][0]["links"], [1])
        self.assertEqual(body["pages"][1]["page_number"], 2)

    def test_get_document_wiki_404_for_unknown_document(self) -> None:
        doc_id = str(uuid4())
        with (
            patch.object(server.vector_store, "indexed_document_exists", return_value=False),
            patch.object(server, "WikiStore"),
        ):
            res = self.client.get(f"/documents/{doc_id}/wiki")
        self.assertEqual(res.status_code, 404)

    def test_get_document_wiki_rejects_non_uuid(self) -> None:
        self.assertEqual(self.client.get("/documents/not-a-uuid/wiki").status_code, 422)

    def test_chat_returns_answer_and_maps_service_errors(self) -> None:
        with patch.object(server, "answer_question", return_value={"answer": "ok", "citations": []}):
            res = self.client.post("/chat", json={"question": "What is the recall?"})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json(), {"answer": "ok", "citations": []})

        from wiki.qa import RAGServiceError
        with patch.object(server, "answer_question", side_effect=RAGServiceError(503, "Set LLM_API_KEY.")):
            res = self.client.post("/chat", json={"question": "What is the recall?"})
        self.assertEqual(res.status_code, 503)
        self.assertEqual(res.json()["detail"], "Set LLM_API_KEY.")


if __name__ == "__main__":
    unittest.main()

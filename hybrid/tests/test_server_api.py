"""Tests for FastAPI endpoints in hybrid/server.py."""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from uuid import uuid4

from fastapi.testclient import TestClient

from hybrid import server


class FakeResponses:
    def __init__(self, answer_text="คำตอบตามหลักฐาน [S1]") -> None:
        self.answer_text = answer_text
        self.request = {}

    def create(self, **kwargs):
        self.request = kwargs
        return SimpleNamespace(output_text=self.answer_text)


class FakeQwenClient:
    def __init__(self, answer_text="คำตอบตามหลักฐาน [S1]") -> None:
        self.responses = FakeResponses(answer_text)


class ServerApiTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.data_dir = Path(self.temp_dir.name) / "data"
        self.pdf_dir = self.data_dir / "pdfs"

        self.env_patch = patch.dict(
            os.environ,
            {
                "HYBRID_DATA_DIR": str(self.data_dir),
                "QWEN_API_KEY": "test-key",
                "QWEN_MODEL": "ptm-qwen-3.8-27b-vv",
            },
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
        self.assertEqual(response.json(), {"status": "ok", "model": "ptm-qwen-3.8-27b-vv"})

    def test_health_endpoint_reports_no_model_when_unconfigured(self) -> None:
        env = {k: v for k, v in os.environ.items() if k not in ("QWEN_MODEL", "LLM_MODEL")}
        with patch.dict(os.environ, env, clear=True):
            response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok", "model": None})

    def test_upload_document_validation(self) -> None:
        # Non-pdf extension
        res = self.client.post("/documents", files={"file": ("test.txt", b"%PDF-1.7", "application/pdf")})
        self.assertEqual(res.status_code, 400)

        # Non-pdf mime type
        res = self.client.post("/documents", files={"file": ("test.pdf", b"%PDF-1.7", "text/plain")})
        self.assertEqual(res.status_code, 400)

        # Invalid PDF header
        res = self.client.post("/documents", files={"file": ("test.pdf", b"not-a-pdf", "application/pdf")})
        self.assertEqual(res.status_code, 400)

    def test_upload_and_duplicate_detection(self) -> None:
        pdf_bytes = b"%PDF-1.7 Sample valid PDF bytes for deduplication test"
        mock_chunks = [{
            "text": "Some text",
            "metadata": {
                "document_id": "will-be-replaced",
                "filename": "sample.pdf",
                "page_number": 1,
                "chunk_index": 0,
            },
        }]

        with (
            patch.object(server, "extract_and_chunk_pdf", return_value=(1, mock_chunks)),
            patch.object(server.vector_store, "store_chunks") as mock_store,
            patch.object(server, "index_hybrid_chunks"),
            patch.object(
                server.vector_store,
                "list_indexed_documents",
                return_value=[],
            ) as mock_list,
        ):
            # First upload
            res1 = self.client.post("/documents", files={"file": ("sample.pdf", pdf_bytes, "application/pdf")})
            self.assertEqual(res1.status_code, 200)
            data1 = res1.json()
            self.assertEqual(data1["status"], "stored")
            self.assertFalse(data1["duplicate"])
            doc_id = data1["document_id"]
            self.assertTrue(server._pdf_path(doc_id).is_file())
            self.assertTrue(server._sha256_path(doc_id).is_file())

            # Now mock list_indexed_documents to return the stored document
            mock_list.return_value = [{
                "document_id": doc_id,
                "filename": "sample.pdf",
                "chunk_count": 1,
            }]

            # Second upload with identical bytes
            res2 = self.client.post("/documents", files={"file": ("sample.pdf", pdf_bytes, "application/pdf")})
            self.assertEqual(res2.status_code, 200)
            data2 = res2.json()
            self.assertTrue(data2["duplicate"])
            self.assertEqual(data2["document_id"], doc_id)
            self.assertEqual(data2["status"], "reused")

    def test_attach_missing_pdf_put_endpoint(self) -> None:
        valid_id = str(uuid4())
        pdf_bytes = b"%PDF-1.7 Valid PDF for attaching"

        with (
            patch.object(server.vector_store, "indexed_document_exists", return_value=True),
        ):
            # Attach PDF successfully
            res = self.client.put(
                f"/documents/{valid_id}/pdf",
                files={"file": ("attached.pdf", pdf_bytes, "application/pdf")},
            )
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.json(), {"document_id": valid_id, "pdf_available": True})
            self.assertTrue(server._pdf_path(valid_id).is_file())

            # Conflict: PDF already stored
            res_conflict = self.client.put(
                f"/documents/{valid_id}/pdf",
                files={"file": ("attached.pdf", pdf_bytes, "application/pdf")},
            )
            self.assertEqual(res_conflict.status_code, 409)

        # 404 if document is not indexed
        with patch.object(server.vector_store, "indexed_document_exists", return_value=False):
            missing_id = str(uuid4())
            res_missing = self.client.put(
                f"/documents/{missing_id}/pdf",
                files={"file": ("attached.pdf", pdf_bytes, "application/pdf")},
            )
            self.assertEqual(res_missing.status_code, 404)

    def test_delete_document_cleans_up_all_resources(self) -> None:
        valid_id = str(uuid4())
        pdf_bytes = b"%PDF-1.7 File to delete"
        server._save_pdf(valid_id, pdf_bytes)

        with (
            patch.object(server.vector_store, "indexed_document_exists", return_value=True),
            patch.object(server.vector_store, "delete_indexed_document", return_value=True) as mock_del_vec,
            patch.object(server.SQLiteGraphStore, "delete_document") as mock_del_graph,
        ):
            res = self.client.delete(f"/documents/{valid_id}")
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.json(), {"document_id": valid_id, "deleted": True})
            mock_del_vec.assert_called_once_with(valid_id)
            mock_del_graph.assert_called_once_with(valid_id)
            self.assertFalse(server._pdf_path(valid_id).exists())
            self.assertFalse(server._sha256_path(valid_id).exists())

    def test_invalid_uuid_returns_422(self) -> None:
        res = self.client.get("/documents/not-a-uuid/pdf")
        self.assertEqual(res.status_code, 422)

        res_del = self.client.delete("/documents/not-a-uuid")
        self.assertEqual(res_del.status_code, 422)

    def test_search_and_chat_blank_question_validation(self) -> None:
        res_search = self.client.post("/search", json={"question": "   "})
        self.assertEqual(res_search.status_code, 422)

        res_chat = self.client.post("/chat", json={"question": "   "})
        self.assertEqual(res_chat.status_code, 422)


if __name__ == "__main__":
    unittest.main()

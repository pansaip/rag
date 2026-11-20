"""End-to-end API flow with vector storage and the Qwen endpoint isolated."""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from hybrid import server


class FakeResponses:
    def __init__(self) -> None:
        self.request: dict = {}

    def create(self, **kwargs):
        self.request = kwargs
        return SimpleNamespace(output_text="เอกสารระบุข้อมูลนี้ [S1]")


class FakeQwenClient:
    def __init__(self) -> None:
        self.responses = FakeResponses()


class HybridApiE2ETest(unittest.TestCase):
    def test_document_chat_flow_uses_hybrid_retrieval_and_thai_qwen(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            data_dir = Path(temporary) / "data"
            indexed: list[dict] = []
            evidence = {
                "text": "เอกสารระบุว่าโครงการนี้เริ่มในปี 2025",
                "filename": "thai-report.pdf",
                "page_number": 1,
                "chunk_index": 0,
                "score": 0.84,
            }
            fake_qwen = FakeQwenClient()

            def extract(_bytes, document_id, filename):
                return 1, [{
                    "text": evidence["text"],
                    "metadata": {
                        "document_id": document_id,
                        "filename": filename,
                        "page_number": 1,
                        "chunk_index": 0,
                    },
                }]

            def search(_question, _top_k=5, document_id=None):
                if not indexed:
                    return []
                indexed_id = indexed[0]["metadata"]["document_id"]
                if document_id is not None and document_id != indexed_id:
                    return []
                return [{**evidence, "document_id": indexed_id}]

            def list_documents():
                if not indexed:
                    return []
                return [{
                    "document_id": indexed[0]["metadata"]["document_id"],
                    "filename": "thai-report.pdf",
                    "chunk_count": 1,
                }]

            def delete_index(_document_id):
                indexed.clear()
                return True

            environment = {
                "HYBRID_DATA_DIR": str(data_dir),
                "QWEN_API_KEY": "test-key",
                "QWEN_MODEL": "ptm-qwen-3.8-27b-vv",
                "QWEN_REASONING_EFFORT": "medium",
                "QWEN_TEMPERATURE": "0.7",
            }
            with (
                patch.dict(os.environ, environment),
                patch.object(server, "DATA_DIR", data_dir),
                patch.object(server, "PDF_DIR", data_dir / "pdfs"),
                patch.object(server, "extract_and_chunk_pdf", side_effect=extract),
                patch.object(server.vector_store, "store_chunks", side_effect=indexed.extend),
                patch.object(server.vector_store, "search_chunks", side_effect=search),
                patch.object(server.vector_store, "list_indexed_documents", side_effect=list_documents),
                patch.object(server.vector_store, "indexed_document_exists", side_effect=lambda _id: bool(indexed)),
                patch.object(server.vector_store, "delete_indexed_document", side_effect=delete_index),
                patch.object(server, "_qwen_client", return_value=fake_qwen),
                TestClient(server.app) as client,
            ):
                health = client.get("/health")
                self.assertEqual(health.status_code, 200)
                self.assertEqual(health.json()["model"], "ptm-qwen-3.8-27b-vv")

                upload = client.post(
                    "/documents",
                    files={"file": ("thai-report.pdf", b"%PDF-1.7 test document", "application/pdf")},
                )
                self.assertEqual(upload.status_code, 200, upload.text)
                document_id = upload.json()["document_id"]
                self.assertEqual(upload.json()["chunk_count"], 1)

                documents = client.get("/documents").json()["documents"]
                self.assertEqual(len(documents), 1)
                self.assertTrue(documents[0]["pdf_available"])

                search_result = client.post("/search", json={
                    "question": "โครงการเริ่มเมื่อไร",
                    "document_id": document_id,
                })
                self.assertEqual(search_result.status_code, 200, search_result.text)
                self.assertEqual(search_result.json()["results"][0]["document_id"], document_id)

                answer = client.post("/chat", json={
                    "question": "โครงการเริ่มเมื่อไร",
                    "document_id": document_id,
                })
                self.assertEqual(answer.status_code, 200, answer.text)
                self.assertEqual(answer.json()["answer"], "เอกสารระบุข้อมูลนี้ [S1]")
                self.assertEqual(answer.json()["citations"][0]["document_id"], document_id)
                self.assertEqual(fake_qwen.responses.request["model"], "ptm-qwen-3.8-27b-vv")
                self.assertEqual(fake_qwen.responses.request["reasoning"], {"effort": "medium"})
                self.assertEqual(fake_qwen.responses.request["temperature"], 0.7)
                self.assertIn("ภาษาไทย", fake_qwen.responses.request["instructions"])

                pdf = client.get(f"/documents/{document_id}/pdf")
                self.assertEqual(pdf.status_code, 200)
                self.assertTrue(pdf.content.startswith(b"%PDF-"))

                deleted = client.delete(f"/documents/{document_id}")
                self.assertEqual(deleted.status_code, 200)
                self.assertEqual(client.get("/documents").json()["documents"], [])


if __name__ == "__main__":
    unittest.main()

"""Tests for grounded LLM Wiki answering."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from wiki import qa
from wiki.pipeline import index_wiki_chunks
from wiki.store import WikiStore

DOC = "dddddddd-dddd-dddd-dddd-ddddddddddddd"


def make_chunks():
    return [
        {
            "text": "The retrieval architecture achieves 0.82 recall on DEEP SEA.",
            "metadata": {"document_id": DOC, "filename": "paper.pdf", "page_number": 1, "chunk_index": 0},
        }
    ]


class FakeClient:
    def __init__(self, output_text="The recall is 0.82. [S1]", error=None, status="completed", incomplete_details=None):
        self.output_text = output_text
        self.error = error
        self.status = status
        self.incomplete_details = incomplete_details
        self.responses = self

    def create(self, **_kwargs):
        if self.error:
            raise self.error
        return SimpleNamespace(
            output_text=self.output_text,
            status=self.status,
            incomplete_details=self.incomplete_details,
        )


class QATest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = WikiStore(Path(self._tmp.name) / "wiki.sqlite3")
        index_wiki_chunks(make_chunks(), wiki_store=self.store)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run(self, client, question="What is the recall?", document_id=DOC):
        with patch.dict("os.environ", {"LLM_API_KEY": "secret", "LLM_MODEL": "mock-model"}), \
                patch.object(qa, "_get_openai_client", return_value=client):
            return qa.answer_question(
                question, document_id, wiki_store=self.store, vector_search=lambda *a, **k: []
            )

    def test_grounded_answer_returns_citations(self) -> None:
        result = self._run(FakeClient("The recall is 0.82. [S1]"))
        self.assertEqual(result["answer"], "The recall is 0.82. [S1]")
        self.assertEqual(len(result["citations"]), 1)
        self.assertEqual(result["citations"][0]["document_id"], DOC)
        self.assertEqual(result["citations"][0]["page_number"], 1)
        self.assertIn("0.82", result["citations"][0]["excerpt"])

    def test_unknown_citation_markers_are_dropped(self) -> None:
        result = self._run(FakeClient("Some claim. [S9]."))
        self.assertEqual(result["citations"], [])
        self.assertNotIn("[S9]", result["answer"])

    def test_uncited_answer_returns_empty_citations(self) -> None:
        result = self._run(FakeClient("The system is grounded."))
        self.assertEqual(result["answer"], "The system is grounded.")
        self.assertEqual(result["citations"], [])

    def test_empty_model_response_raises(self) -> None:
        with self.assertRaises(qa.RAGServiceError):
            self._run(FakeClient(""))

    def test_output_truncated_by_reasoning_reports_budget(self) -> None:
        truncated = SimpleNamespace(reason="max_output_tokens")
        with self.assertRaises(qa.RAGServiceError) as context:
            self._run(FakeClient("", status="incomplete", incomplete_details=truncated))
        self.assertIn("LLM_MAX_OUTPUT_TOKENS", context.exception.public_message)

    def test_incomplete_status_with_empty_answer_reports_budget(self) -> None:
        with self.assertRaises(qa.RAGServiceError) as context:
            self._run(FakeClient("", status="incomplete"))
        self.assertIn("LLM_MAX_OUTPUT_TOKENS", context.exception.public_message)

    def test_empty_retrieval_returns_insufficient_message(self) -> None:
        with patch.dict("os.environ", {"LLM_API_KEY": "secret", "LLM_MODEL": "mock-model"}), \
                patch.object(qa, "_get_openai_client", return_value=FakeClient()):
            result = qa.answer_question("zzz qqq", "99999999-9999-9999-9999-999999999999",
                                        wiki_store=self.store, vector_search=lambda *a, **k: [])
        self.assertEqual(result["citations"], [])
        self.assertTrue(result["answer"])

    def test_missing_api_key_raises_config_error(self) -> None:
        with patch.dict("os.environ", {}, clear=True), \
                patch.object(qa, "_get_openai_client", return_value=FakeClient()), \
                self.assertRaises(qa.RAGServiceError) as raised:
            qa.answer_question("What is the recall?", DOC,
                               wiki_store=self.store, vector_search=lambda *a, **k: [])
        self.assertEqual(raised.exception.status_code, 503)

    def test_provider_connection_error_maps_to_503(self) -> None:
        from openai import APIConnectionError
        error = APIConnectionError(request=SimpleNamespace())
        with self.assertRaises(qa.RAGServiceError) as raised:
            self._run(FakeClient(error=error))
        self.assertEqual(raised.exception.status_code, 503)


if __name__ == "__main__":
    unittest.main()

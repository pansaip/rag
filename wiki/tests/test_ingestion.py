"""Ingestion text cleaning: PDFs with broken Thai font CMaps emit NUL bytes and
stray spaces that render as gaps inside words in article bodies and excerpts."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from wiki.ingestion import _clean_extracted_text, extract_and_chunk_pdf


class CleanExtractedTextTests(unittest.TestCase):
    def test_strips_nul_bytes_that_break_thai_words(self) -> None:
        # pypdf emits \x00 where the ร / tone-mark glyph has a broken CMap entry.
        self.assertEqual(
            _clean_extracted_text("ป\x00จจุบันเป\x00นนักศึกษา"),
            "ปจจุบันเปนนักศึกษา",
        )

    def test_collapses_runs_of_spaces_and_normalizes_nbsp(self) -> None:
        self.assertEqual(
            _clean_extracted_text("สาขา  IT  มหาวิทยาลัย\xa0พะเยา"),
            "สาขา IT มหาวิทยาลัย พะเยา",
        )

    def test_keeps_normal_english_and_single_spaces(self) -> None:
        self.assertEqual(
            _clean_extracted_text("reinforcement learning,  multi-turn RL"),
            "reinforcement learning, multi-turn RL",
        )
        self.assertEqual(_clean_extracted_text("a b\nc d"), "a b\nc d")

    def test_drops_other_control_characters_but_keeps_newlines_and_tabs(self) -> None:
        self.assertEqual(_clean_extracted_text("a\x01b\x07c\x1fd"), "abcd")
        self.assertEqual(_clean_extracted_text("a\tb"), "a\tb")
        self.assertEqual(_clean_extracted_text("a\nb"), "a\nb")


class ExtractAndChunkCleaningTests(unittest.TestCase):
    def test_extract_and_chunk_pdf_cleans_page_text(self) -> None:
        page = SimpleNamespace(extract_text=lambda: "ป\x00จจุบัน  เป\x00น นักศึกษา  ชั้นปีที่ 4\nสาขา IT")
        fake_reader = SimpleNamespace(
            is_encrypted=False,
            pages=[page],
        )
        with patch("wiki.ingestion.PdfReader", return_value=fake_reader):
            page_count, chunks = extract_and_chunk_pdf(b"%PDF-fake", "doc-1", "slides.pdf")

        self.assertEqual(page_count, 1)
        combined = "".join(chunk["text"] for chunk in chunks)
        self.assertNotIn("\x00", combined)
        self.assertNotIn("  ", combined)
        self.assertIn("ปจจุบัน", combined)
        self.assertIn("เปน นักศึกษา ชั้นปีที่ 4", combined)


if __name__ == "__main__":
    unittest.main()

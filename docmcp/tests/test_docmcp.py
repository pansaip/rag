"""Offline unit tests for the Document MCP search/extraction core.

These never touch the network and use a synthetic document tree built in a
temp directory, so they run anywhere with no external dependencies (PDF
tests are skipped when PyMuPDF is absent).
"""

from __future__ import annotations

import unittest
from pathlib import Path

try:
    from .. import search as search_mod
    from ..extract import extract_text, is_allowed_path
except (ImportError, ValueError):
    import search as search_mod  # type: ignore[no-redef]
    from extract import extract_text, is_allowed_path  # type: ignore[no-redef]


class ExtractTests(unittest.TestCase):
    def setUp(self) -> None:
        import tempfile
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self) -> None:
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_allowed_extension(self) -> None:
        self.assertTrue(is_allowed_path(Path("a.md")))
        self.assertTrue(is_allowed_path(Path("a.TXT")))
        self.assertTrue(is_allowed_path(Path("a.pdf")))
        self.assertFalse(is_allowed_path(Path("a.py")))
        self.assertFalse(is_allowed_path(Path("a.html")))

    def test_read_markdown(self) -> None:
        p = self.tmp / "note.md"
        p.write_text("# Hello\n\nWorld", encoding="utf-8")
        self.assertEqual(extract_text(p), "# Hello\n\nWorld")

    def test_read_text_with_fallback_encoding(self) -> None:
        p = self.tmp / "note.txt"
        p.write_bytes("café".encode("utf-8"))
        self.assertEqual(extract_text(p), "café")

    def test_pdf_requires_pymupdf(self) -> None:
        p = self.tmp / "doc.pdf"
        p.write_bytes(b"%PDF-1.4\n(not a real pdf)")
        with self.assertRaises((ValueError, OSError)):
            extract_text(p)


class SearchTests(unittest.TestCase):
    def setUp(self) -> None:
        import tempfile
        self.root = Path(tempfile.mkdtemp())
        (self.root / "a").mkdir()
        (self.root / "a" / "guide.md").write_text(
            "Retrieval is dense and hybrid.\nDense vectors are great.\n",
            encoding="utf-8",
        )
        (self.root / "b").mkdir()
        (self.root / "b" / "other.txt").write_text(
            "The quick brown fox jumps.\n", encoding="utf-8",
        )
        (self.root / "a" / "ignore.py").write_text("dense dense dense",
                                                   encoding="utf-8")
        (self.root / "data" / "pdfs").mkdir(parents=True)
        (self.root / "data" / "pdfs" / "upload.md").write_text(
            "User upload that must stay out of the index.\n",
            encoding="utf-8",
        )
        self.index = search_mod.DocumentIndex(self.root)

    def test_discover_skips_non_document_and_subdirs(self) -> None:
        found = {self.index.relative(p) for p in self.index.discover()}
        self.assertEqual(
            found, {"a/guide.md", "b/other.txt"}
        )

    def test_discover_skips_app_data_dirs(self) -> None:
        found = {self.index.relative(p) for p in self.index.discover()}
        self.assertFalse(
            any(p.startswith("data/") for p in found),
            "files under app data/ dirs (user uploads, observability output) "
            "must not leak into the repo-docs index",
        )

    def test_search_ranks_and_filters(self) -> None:
        hits = search_mod.search("dense", self.index)
        self.assertEqual([h.path for h in hits], ["a/guide.md"])
        self.assertEqual(hits[0].score, 2)  # two lines mention "dense"
        self.assertTrue(hits[0].snippets)

    def test_search_no_match(self) -> None:
        self.assertEqual(search_mod.search("zzz-not-there", self.index), [])

    def test_search_respects_limit(self) -> None:
        hits = search_mod.search("the", self.index, limit=1)
        self.assertLessEqual(len(hits), 1)

    def test_read_document_roundtrip(self) -> None:
        text = search_mod.read_document("a/guide.md", self.index)
        self.assertIn("Retrieval", text)

    def test_read_document_rejects_unsupported_type(self) -> None:
        with self.assertRaises(ValueError):
            search_mod.read_document("a/ignore.py", self.index)

    def test_read_document_missing(self) -> None:
        with self.assertRaises(FileNotFoundError):
            search_mod.read_document("a/nope.md", self.index)

    def test_read_document_blocks_traversal(self) -> None:
        with self.assertRaises(FileNotFoundError):
            search_mod.read_document("../../etc/passwd", self.index)

    def test_relative_is_posix(self) -> None:
        rel = self.index.relative(self.root / "a" / "guide.md")
        self.assertEqual(rel, "a/guide.md")


if __name__ == "__main__":
    unittest.main()

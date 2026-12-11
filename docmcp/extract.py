"""Text extraction for .md, .txt and .pdf files.

Deterministic and dependency-free except for PyMuPDF, which is only needed
to read PDFs (and only at call time, so the rest of the package stays
importable without it).
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

#: File extensions this server is allowed to serve.
ALLOWED_EXTENSIONS: Final[frozenset[str]] = frozenset({".md", ".txt", ".pdf"})


def is_allowed_path(path: Path) -> bool:
    """Return True if *path* has an extension this server serves."""
    return path.suffix.lower() in ALLOWED_EXTENSIONS


def extract_text(path: Path) -> str:
    """Return the full text content of *path*.

    Markdown and plain text are decoded directly; PDFs are rendered
    page-by-page with PyMuPDF, pages joined by a blank line.

    Raises:
        OSError: if the file cannot be read.
        ValueError: if the PDF is corrupt or unreadable.
    """
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        return _extract_pdf(path)
    return _read_text(path)


def _read_text(path: Path) -> str:
    """Decode a text file, trying common encodings in order.

    Line endings are normalized to ``\\n`` so output is stable across
    platforms.
    """
    data = path.read_bytes()
    for encoding in ("utf-8", "utf-16", "latin-1"):
        try:
            text = data.decode(encoding)
            break
        except (UnicodeDecodeError, UnicodeError):
            continue
    else:  # latin-1 never fails to decode; defensive fallback only.
        text = data.decode("latin-1", errors="replace")
    return _normalize_newlines(text)


def _normalize_newlines(text: str) -> str:
    """Convert CRLF / CR line endings to LF."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _extract_pdf(path: Path) -> str:
    """Extract text from every page of a PDF via PyMuPDF."""
    try:
        import pymupdf  # preferred import name
    except ImportError:
        try:
            import fitz as pymupdf  # legacy name
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise ValueError(
                "PyMuPDF is required to read PDF files; install it with "
                "`pip install pymupdf`."
            ) from exc

    try:
        with pymupdf.open(path) as doc:
            pages = [page.get_text("text") for page in doc]
    except Exception as exc:  # pymupdf raises assorted error types
        raise ValueError(f"could not read PDF {path!s}: {exc}") from exc
    return _normalize_newlines("\n\n".join(pages))

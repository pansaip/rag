"""Extract page text and create metadata-rich chunks from a PDF."""

import re
from io import BytesIO
from typing import TypedDict

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

# Some PDFs (commonly Thai slide decks exported from PowerPoint) map certain
# glyphs — often the looped consonant ร and tone marks — to NUL code points in
# their font CMap. pypdf faithfully emits those NULs, which render as visible
# gaps inside words. A few control/formatting characters show up too; none of
# them are legitimate content, so drop them all and tidy the whitespace.
_JUNK_CHARACTERS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WHITESPACE_RUNS = re.compile(r"[ \t]{2,}")


def _clean_extracted_text(text: str) -> str:
    """Remove extraction artifacts (NULs/control chars) and collapse spacing."""
    text = _JUNK_CHARACTERS.sub("", text)
    text = text.replace("\xa0", " ")
    return _WHITESPACE_RUNS.sub(" ", text)


class ChunkMetadata(TypedDict):
    document_id: str
    filename: str
    page_number: int
    chunk_index: int


class DocumentChunk(TypedDict):
    text: str
    metadata: ChunkMetadata


class PdfIngestionError(ValueError):
    """Raised when a PDF cannot be read or contains no extractable text."""


def extract_and_chunk_pdf(
    pdf_bytes: bytes, document_id: str, filename: str
) -> tuple[int, list[DocumentChunk]]:
    """Extract text per page and split it while retaining source metadata."""
    try:
        reader = PdfReader(BytesIO(pdf_bytes))
        if reader.is_encrypted:
            raise PdfIngestionError("Encrypted PDFs are not supported")

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
        )
        chunks: list[DocumentChunk] = []

        for page_number, page in enumerate(reader.pages, start=1):
            page_text = _clean_extracted_text(page.extract_text() or "").strip()
            if not page_text:
                continue

            for chunk_text in splitter.split_text(page_text):
                chunks.append(
                    {
                        "text": chunk_text,
                        "metadata": {
                            "document_id": document_id,
                            "filename": filename,
                            "page_number": page_number,
                            "chunk_index": len(chunks),
                        },
                    }
                )

        if not chunks:
            raise PdfIngestionError("PDF contains no extractable text")
        return len(reader.pages), chunks
    except PdfIngestionError:
        raise
    except Exception as exc:
        raise PdfIngestionError("PDF is corrupted or cannot be processed") from exc

"""SQLite persistence for the document wiki.

Stores two things per document:

- **pages** — the per-chunk titled pages (retrieval ground truth; interlinks are
  recomputed from each page's salient terms on read);
- **articles** — the synthesized, interlinked *wiki articles* shown in the
  "Built wiki" UI (one row per article, with Markdown, citations, and links).
  Articles are written by :func:`wiki.article_synthesis.synthesize_articles`
  and read back verbatim, so the UI is a pure rendering layer.
"""

import json
import os
import sqlite3
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any


def _default_path() -> Path:
    data_dir = Path(os.getenv("WIKI_DATA_DIR", str(Path(__file__).resolve().parent / "data")))
    return data_dir / "wiki" / "wiki.sqlite3"


class WikiStore:
    """Persist built wikis for one or more documents, isolated from other apps."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or _default_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute(
                """CREATE TABLE IF NOT EXISTS wiki_pages (
                    page_key TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    page_number INTEGER NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    title TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    text TEXT NOT NULL,
                    terms TEXT NOT NULL
                )"""
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS wiki_pages_document ON wiki_pages(document_id)"
            )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS wiki_articles (
                    document_id TEXT NOT NULL,
                    article_id TEXT NOT NULL,
                    position INTEGER NOT NULL,
                    term TEXT NOT NULL,
                    title TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    markdown TEXT NOT NULL,
                    sources TEXT NOT NULL,
                    links TEXT NOT NULL,
                    backlinks TEXT NOT NULL,
                    overview INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (document_id, article_id)
                )"""
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS wiki_articles_position ON wiki_articles(document_id, position)"
            )

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection, None, None]:
        connection = sqlite3.connect(self.path)
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def upsert_document_wiki(self, wiki: dict[str, Any]) -> int:
        """Replace the stored pages for the wiki's document and return the count."""
        document_id = str(wiki.get("document_id", ""))
        if not document_id:
            return 0
        rows = [
            (
                page["page_key"],
                page["document_id"],
                page["filename"],
                int(page["page_number"]),
                int(page["chunk_index"]),
                page["title"],
                page["summary"],
                page["text"],
                json.dumps(page.get("terms", []), ensure_ascii=False),
            )
            for page in wiki.get("pages", [])
        ]
        with self._connect() as connection:
            connection.execute("DELETE FROM wiki_pages WHERE document_id = ?", (document_id,))
            connection.executemany(
                """INSERT OR REPLACE INTO wiki_pages
                   (page_key, document_id, filename, page_number, chunk_index,
                    title, summary, text, terms)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                rows,
            )
        return len(rows)

    def upsert_articles(self, document_id: str, articles: list[dict[str, Any]]) -> int:
        """Replace the stored articles for a document and return the count."""
        document_id = str(document_id or "")
        if not document_id:
            return 0
        rows = [
            (
                document_id,
                str(article.get("article_id", "")),
                position,
                str(article.get("term", "")),
                str(article.get("title", "")),
                str(article.get("summary", "")),
                str(article.get("markdown", "")),
                json.dumps(article.get("sources", []), ensure_ascii=False),
                json.dumps(article.get("links", []), ensure_ascii=False),
                json.dumps(article.get("backlinks", []), ensure_ascii=False),
                1 if article.get("overview") else 0,
            )
            for position, article in enumerate(articles)
            if article.get("article_id")
        ]
        with self._connect() as connection:
            connection.execute("DELETE FROM wiki_articles WHERE document_id = ?", (document_id,))
            connection.executemany(
                """INSERT OR REPLACE INTO wiki_articles
                   (document_id, article_id, position, term, title, summary,
                    markdown, sources, links, backlinks, overview)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                rows,
            )
        return len(rows)

    def get_articles(self, document_id: str) -> list[dict[str, Any]]:
        """Load a document's articles in display order."""
        with self._connect() as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                "SELECT * FROM wiki_articles WHERE document_id = ? ORDER BY position, article_id",
                (document_id,),
            ).fetchall()
        articles: list[dict[str, Any]] = []
        for row in rows:
            articles.append(
                {
                    "article_id": str(row["article_id"]),
                    "term": str(row["term"]),
                    "title": str(row["title"]),
                    "summary": str(row["summary"]),
                    "markdown": str(row["markdown"]),
                    "sources": json.loads(row["sources"] or "[]"),
                    "links": json.loads(row["links"] or "[]"),
                    "backlinks": json.loads(row["backlinks"] or "[]"),
                    "overview": bool(row["overview"]),
                }
            )
        return articles

    def get_wiki(self, document_id: str) -> dict[str, Any]:
        """Load a document's pages and rebuild its interlinks from their terms."""
        with self._connect() as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                "SELECT * FROM wiki_pages WHERE document_id = ? ORDER BY page_number, chunk_index",
                (document_id,),
            ).fetchall()

        pages: list[dict[str, Any]] = [dict(row) for row in rows]
        for page in pages:
            page["terms"] = json.loads(page.get("terms") or "[]")

        term_to_pages: dict[str, list[int]] = {}
        for index, page in enumerate(pages):
            for term in page["terms"]:
                term_to_pages.setdefault(str(term).casefold(), []).append(index)
        shared = {term: indices for term, indices in term_to_pages.items() if len(indices) >= 2}
        for index, page in enumerate(pages):
            targets = {
                other
                for term in page["terms"]
                for other in shared.get(str(term).casefold(), [])
                if other != index
            }
            page["links"] = sorted(targets)[:10]

        return {"document_id": document_id, "pages": pages}

    def list_document_ids(self) -> list[str]:
        """Return the document IDs that have a stored wiki."""
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT DISTINCT document_id FROM wiki_pages ORDER BY document_id"
            ).fetchall()
        return [str(row[0]) for row in rows]

    def delete_document(self, document_id: str) -> None:
        """Remove the stored wiki (pages and articles) for one document."""
        with self._connect() as connection:
            connection.execute("DELETE FROM wiki_pages WHERE document_id = ?", (document_id,))
            connection.execute("DELETE FROM wiki_articles WHERE document_id = ?", (document_id,))

"""SQLite persistence for the evidence-linked knowledge graph."""

from contextlib import contextmanager
from collections.abc import Generator
import os
from pathlib import Path
import sqlite3
from typing import Protocol

try:
    from .extraction import GraphFact
except (ImportError, ValueError):
    from graph.extraction import GraphFact


class GraphStore(Protocol):
    """Operations required by graph indexing and retrieval."""

    def add_facts(self, facts: list[GraphFact]) -> None:
        """Persist facts and their evidence references."""
        ...

    def find_related(
        self,
        entities: list[str],
        *,
        document_id: str | None = None,
        limit: int = 20,
    ) -> list[GraphFact]:
        """Return related facts, optionally restricted to one document."""
        ...


class SQLiteGraphStore:
    """Local graph fact store, isolated by the active vector collection."""

    def __init__(self, path: Path | None = None) -> None:
        if path is None:
            namespace = os.getenv("HYBRID_GRAPH_NAMESPACE", "default").strip() or "default"
            data_dir = Path(os.getenv(
                "HYBRID_DATA_DIR",
                str(Path(__file__).resolve().parents[1] / "data"),
            ))
            path = data_dir / "hybrid" / f"{namespace}.sqlite3"
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute(
                """CREATE TABLE IF NOT EXISTS graph_facts (
                    subject TEXT NOT NULL, predicate TEXT NOT NULL, object TEXT NOT NULL,
                    document_id TEXT NOT NULL, page_number INTEGER NOT NULL,
                    chunk_index INTEGER NOT NULL, filename TEXT NOT NULL, text TEXT NOT NULL,
                    UNIQUE(subject, predicate, object, document_id, page_number, chunk_index)
                )"""
            )
            connection.execute("CREATE INDEX IF NOT EXISTS graph_facts_document ON graph_facts(document_id)")

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection, None, None]:
        connection = sqlite3.connect(self.path)
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def add_facts(self, facts: list[GraphFact]) -> None:
        """Insert or refresh extracted facts and their original evidence."""
        with self._connect() as connection:
            connection.executemany(
                """INSERT OR REPLACE INTO graph_facts VALUES
                   (:subject, :predicate, :object, :document_id, :page_number,
                    :chunk_index, :filename, :text)""",
                facts,
            )

    def find_related(
        self,
        entities: list[str],
        *,
        document_id: str | None = None,
        limit: int = 20,
    ) -> list[GraphFact]:
        """Find facts whose subject or object matches a query entity."""
        normalized = list(dict.fromkeys(entity.casefold() for entity in entities if entity.strip()))
        if not normalized or limit < 1:
            return []
        clauses = " OR ".join("lower(subject) LIKE ? OR lower(object) LIKE ?" for _ in normalized)
        params: list[object] = []
        for entity in normalized:
            params.extend((f"%{entity}%", f"%{entity}%"))
        where = f"({clauses})"
        if document_id is not None:
            where += " AND document_id = ?"
            params.append(document_id)
        params.append(limit)
        with self._connect() as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                f"SELECT * FROM graph_facts WHERE {where} ORDER BY page_number, chunk_index LIMIT ?",
                params,
            ).fetchall()
        return [dict(row) for row in rows]  # type: ignore[return-value]

    def delete_document(self, document_id: str) -> None:
        """Remove graph facts for one document."""
        with self._connect() as connection:
            connection.execute("DELETE FROM graph_facts WHERE document_id = ?", (document_id,))

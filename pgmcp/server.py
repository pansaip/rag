"""MCP server exposing a PostgreSQL database for schema exploration
and read-only queries (PostgreSQL MCP).

Run as a stdio MCP server (from the repository root):

    python -m pgmcp.server

The database is selected with the ``PG_DATABASE_URL`` environment
variable (``postgresql://user:pass@host:5432/db``).  A single
connection is opened lazily on the first tool call and reused; a
failed query never drops it.  Read-only is enforced per statement by
running every query inside a ``BEGIN READ ONLY`` transaction (the
server rejects writes with SQLSTATE 25006) in addition to the
:mod:`pgmcp.sqlguard` gate on free-form SQL.

Tools
-----
- list_schemas   : user-defined schemas
- list_tables    : tables + views in a schema (row estimates, sizes)
- describe_table : columns, keys, constraints, indexes of one table
- sample_rows    : first N rows of a table (LIMIT N SELECT *)
- run_query      : any read-only SELECT / WITH / TABLE (guard-checked)
- explain_query  : execution plan of a read-only query (optional ANALYZE)

All tools are read-only: the session is pinned to ``READ ONLY`` and
every free-form query passes the :mod:`pgmcp.sqlguard` gate.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional

from mcp.server.mcpserver import MCPServer  # MCP SDK v2

try:
    from . import db as db_mod
    from .sqlguard import SqlError, validate_read_only
except (ImportError, ValueError):
    import db as db_mod  # type: ignore[no-redef]
    from sqlguard import SqlError, validate_read_only  # type: ignore[no-redef]

server: Any = MCPServer(
    "rag-postgres-mcp",
    description="Schema exploration + read-only SQL for a PostgreSQL database",
)

_ENV_DSN = "PG_DATABASE_URL"

_conn: Optional[Any] = None


# ---------------------------------------------------------------------------
# Connection handling
# ---------------------------------------------------------------------------

def _dsn() -> str:
    dsn = os.environ.get(_ENV_DSN, "").strip()
    if not dsn:
        raise RuntimeError(
            f"Environment variable {_ENV_DSN} is not set. "
            "Example: postgresql://user:pass@localhost:5432/mydb"
        )
    return dsn


def _get_conn() -> Any:
    """Return the shared read-only connection, opening it if needed.

    The connection is re-created when it was closed by the server
    (network blip) so a single failed query does not kill the session.
    """
    global _conn
    if _conn is not None:
        try:
            if not _conn.closed:  # pg8000: closed is True when gone
                return _conn
        except AttributeError:
            pass
    _conn = db_mod.connect(_dsn())
    return _conn


def _require_conn() -> Any:
    try:
        return _get_conn()
    except Exception as exc:  # psycopg.OperationalError & friends
        raise RuntimeError(
            f"Could not connect to PostgreSQL: {exc}"
        ) from exc


def _json(payload: Any) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=False, default=str)


def _error_message(exc: Exception) -> str:
    """Best-effort human message from a driver exception.

    pg8000 raises a ``ProgrammingError`` (subclass of ``Exception``)
    whose ``args[0]`` is a dict with ``M`` (message) and ``C``
    (SQLSTATE) for server errors.
    """
    detail: Optional[Dict[str, Any]] = None
    if isinstance(exc, dict):
        detail = exc
    else:
        for a in getattr(exc, "args", ()):
            if isinstance(a, dict):
                detail = a
                break
    if detail and detail.get("M"):
        code = detail.get("C")
        return f"[{code}] {detail['M']}" if code else str(detail["M"])
    return str(exc)


def _qualified_ident(table: str) -> str:
    """Validate *table* (``name`` or ``schema.name``) and return it with
    every part double-quoted, e.g. ``public.users`` ->
    ``"public"."users"``.  Rejects anything with characters outside
    letters, digits, underscore and dot so it cannot break out of the
    identifier.
    """
    parts = table.split(".")
    if (
        not table
        or len(parts) > 2  # at most schema.table
        or any(not part for part in parts)
        or not all(
            c.isalnum() or c in "._" for c in table
        )
    ):
        raise SqlError(
            f"Unsafe table identifier: {table!r} "
            "(letters, digits, underscore, dot only)"
        )
    return ".".join(f'"{part}"' for part in parts)


# ---------------------------------------------------------------------------
# Schema-exploration tools
# ---------------------------------------------------------------------------

@server.tool()
def list_schemas() -> str:
    """List the user-defined schemas in the database."""
    conn = _require_conn()
    schemas = db_mod.list_schemas(conn)
    return _json({"schemas": schemas})


@server.tool()
def list_tables(schema: str = "public") -> str:
    """List tables and views in *schema* with row estimates and sizes."""
    conn = _require_conn()
    tables = db_mod.list_tables(conn, schema)
    return _json({"schema": schema, "tables": tables})


@server.tool()
def describe_table(table: str, schema: str = "public") -> str:
    """Describe one table or view: columns (name, type, nullability,
    default), primary/foreign/unique keys, check constraints and
    indexes.  *table* may be schema-qualified (e.g. ``public.users``).
    """
    conn = _require_conn()
    return _json(db_mod.describe_table(conn, table, schema))


@server.tool()
def sample_rows(table: str, schema: str = "public", limit: int = 20) -> str:
    """Return up to *limit* rows from *table* (SELECT * LIMIT n)."""
    conn = _require_conn()
    limit = max(1, min(int(limit), 500))
    try:
        quoted = _qualified_ident(table)
    except SqlError as exc:
        return _json({"error": str(exc)})
    sql = validate_read_only(f"SELECT * FROM {quoted} LIMIT {limit}")
    result = db_mod.execute_query(conn, sql, max_rows=limit)
    result["table"] = table
    return _json(result)


# ---------------------------------------------------------------------------
# Query tools
# ---------------------------------------------------------------------------

@server.tool()
def run_query(sql: str, max_rows: int = 100) -> str:
    """Run a read-only SQL query (SELECT / WITH / TABLE only) and return
    its rows.  At most *max_rows* rows are returned (default 100, cap
    1000).  Data-modifying statements are rejected.
    """
    conn = _require_conn()
    try:
        safe_sql = validate_read_only(sql)
    except SqlError as exc:
        return _json({"error": str(exc)})
    max_rows = max(1, min(int(max_rows), db_mod.MAX_ROWS))
    try:
        result = db_mod.execute_query(conn, safe_sql, max_rows=max_rows)
    except Exception as exc:
        return _json({"error": f"Query failed: {_error_message(exc)}",
                      "sql": safe_sql})
    result["sql"] = safe_sql
    return _json(result)


@server.tool()
def explain_query(sql: str, analyze: bool = False) -> str:
    """Show the PostgreSQL execution plan of a read-only query.
    *analyze* executes the query to collect real timings (still
    read-only for SELECT/WITH/TABLE inputs).
    """
    conn = _require_conn()
    try:
        safe_sql = validate_read_only(sql)
    except SqlError as exc:
        return _json({"error": str(exc)})
    try:
        plan = db_mod.execute_explain(conn, safe_sql, analyze=analyze)
    except Exception as exc:
        return _json({"error": f"EXPLAIN failed: {_error_message(exc)}",
                      "sql": safe_sql})
    return _json({"sql": safe_sql, "analyze": analyze, "plan": plan})


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Run the stdio MCP server."""
    server.run(transport="stdio")


if __name__ == "__main__":
    main()

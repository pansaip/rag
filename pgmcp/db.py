"""Database layer for the PostgreSQL MCP server.

Thin wrapper around a *single* pg8000 connection (pure-Python driver:
no native libpq DLL, so it runs on locked-down Windows machines where
signed-binary policies block psycopg's wheels).  Every statement is run
inside an explicit ``BEGIN READ ONLY`` transaction, which the
PostgreSQL server enforces (error 25006) regardless of the client
driver — so no data-modifying statement can succeed even if the SQL
guard in :mod:`pgmcp.sqlguard` were bypassed.

All functions take a connection (created by :func:`connect`) so the
module stays importable and testable without a live database.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional, Tuple
from urllib.parse import unquote, urlsplit

#: Maximum number of rows returned by :func:`execute_query` /
#: :func:`execute_explain`.
MAX_ROWS = 1000

#: Hard statement timeout (seconds) applied to every connection.
STATEMENT_TIMEOUT_SECONDS = 30


def parse_dsn(dsn: str) -> Dict[str, Any]:
    """Parse ``postgresql://user:pass@host:port/db`` into a kwargs dict
    for :func:`pg8000.connect`.

    User and password are percent-decoded.  ``host``/``port`` are
    optional (pg8000 defaults to the local socket / 5432).
    """
    parts = urlsplit(dsn)
    if parts.scheme not in ("postgresql", "postgres"):
        raise ValueError(f"Unsupported DSN scheme: {parts.scheme!r}")
    db = (parts.path or "").lstrip("/")
    if not db:
        raise ValueError("DSN has no database name")
    kwargs: Dict[str, Any] = {
        "database": db,
        "user": unquote(parts.username) if parts.username else None,
        "password": unquote(parts.password) if parts.password else None,
    }
    if parts.hostname:
        kwargs["host"] = parts.hostname
    if parts.port:
        kwargs["port"] = parts.port
    return {k: v for k, v in kwargs.items() if v is not None}


def connect(dsn: str) -> Any:
    """Open a single PostgreSQL connection for the MCP server.

    Only a hard ``statement_timeout`` is set here; read-only behaviour
    is enforced per statement by :func:`readonly_txn` (an explicit
    ``BEGIN READ ONLY`` transaction, which the server enforces).
    """
    import pg8000  # deferred: keeps the module importable without pg8000

    conn = pg8000.connect(**parse_dsn(dsn))
    with conn.cursor() as cur:
        cur.execute(
            f"SET statement_timeout = {int(STATEMENT_TIMEOUT_SECONDS * 1000)}"
        )
    return conn


@contextmanager
def readonly_txn(conn: Any) -> Iterator[Any]:
    """Run a block of statements inside a ``BEGIN READ ONLY``
    transaction, committing on success and rolling back on error.

    The server rejects any data-modifying statement in such a
    transaction (SQLSTATE 25006), so this is the real read-only wall —
    independent of the client driver's autocommit handling.
    """
    cur = conn.cursor()
    cur.execute("BEGIN READ ONLY")
    try:
        yield cur
        cur.execute("COMMIT")
    except BaseException:
        try:
            cur.execute("ROLLBACK")
        except Exception:
            pass
        raise
    finally:
        try:
            cur.close()
        except Exception:
            pass


def _rows_to_dicts(
    cur: Any,
    max_rows: Optional[int] = None,
) -> Tuple[List[str], List[Dict[str, Any]], int, bool]:
    """Fetch up to *max_rows* (+1 to detect truncation) and return
    ``(columns, rows_as_dicts, count, truncated)``.
    """
    columns = [d[0] for d in cur.description]  # DB-API: name is field 0
    if max_rows is None:
        rows = cur.fetchall()
    else:
        rows = cur.fetchmany(max_rows + 1)
    truncated = max_rows is not None and len(rows) > max_rows
    if truncated:
        rows = rows[:max_rows]
    return columns, [dict(zip(columns, r)) for r in rows], len(rows), truncated


def execute_query(
    conn: Any,
    sql: str,
    max_rows: int = MAX_ROWS,
) -> Dict[str, Any]:
    """Run a validated read-only query and return its result set.

    Returns ``{"columns": [...], "rows": [...], "row_count": n,
    "truncated": bool}``.  ``rows`` holds at most *max_rows* dicts.
    """
    with readonly_txn(conn) as cur:
        cur.execute(sql)
        if cur.description is None:
            return {"columns": [], "rows": [], "row_count": 0,
                    "truncated": False}
        columns, rows, count, truncated = _rows_to_dicts(cur, max_rows)
    return {
        "columns": columns,
        "rows": rows,
        "row_count": count,
        "truncated": truncated,
    }


def execute_explain(
    conn: Any,
    sql: str,
    analyze: bool = False,
) -> List[str]:
    """Return the plan of *sql* as a list of text lines.

    ``analyze=True`` actually executes the query to collect real timings
    (still read-only for SELECT/WITH/TABLE inputs).
    """
    plan_sql = " ".join(
        ("EXPLAIN (ANALYZE, BUFFERS)" if analyze else "EXPLAIN", sql)
    )
    with readonly_txn(conn) as cur:
        cur.execute(plan_sql)
        return [row[0] for row in cur.fetchall()]


def list_schemas(conn: Any) -> List[str]:
    """User-defined schema names (information_schema/pg_catalog excluded)."""
    with readonly_txn(conn) as cur:
        cur.execute(
            "SELECT schema_name FROM information_schema.schemata "
            "WHERE schema_name NOT IN ('pg_catalog','information_schema') "
            "AND schema_name NOT LIKE 'pg_%' "
            "ORDER BY schema_name"
        )
        return [r[0] for r in cur.fetchall()]


def list_tables(conn: Any, schema: str = "public") -> List[Dict[str, Any]]:
    """Tables and views in *schema* with row estimates and sizes."""
    with readonly_txn(conn) as cur:
        cur.execute(
            """
            SELECT t.table_type,
                   t.table_name,
                   c.estimate,
                   pg_size_pretty(pg_total_relation_size(
                       quote_ident(t.table_schema)
                         || '.' || quote_ident(t.table_name)
                   )) AS total_size
              FROM information_schema.tables t
              LEFT JOIN LATERAL (
                    SELECT reltuples::bigint AS estimate
                      FROM pg_class c
                     WHERE c.oid = to_regclass(
                           quote_ident(t.table_schema)
                             || '.' || quote_ident(t.table_name)
                       )
              ) c ON true
             WHERE t.table_schema = %s
             ORDER BY t.table_type, t.table_name
            """,
            (schema,),
        )
        return [
            {
                "table_type": r[0],
                "name": r[1],
                "estimated_rows": r[2],
                "total_size": r[3],
            }
            for r in cur.fetchall()
        ]


def describe_table(conn: Any, table: str, schema: str = "public") -> Dict[str, Any]:
    """Full structural description of one table or view.

    *table* may be schema-qualified (``public.users``); the *schema*
    argument is only the default when it is not.
    """
    if "." in table:
        sch, _, name = table.partition(".")
    else:
        sch, name = schema, table

    with readonly_txn(conn) as cur:
        cur.execute(
            """
            SELECT column_name,
                   data_type,
                   character_maximum_length,
                   numeric_precision,
                   numeric_scale,
                   is_nullable,
                   column_default
              FROM information_schema.columns
             WHERE table_schema = %s AND table_name = %s
             ORDER BY ordinal_position
            """,
            (sch, name),
        )
        column_rows = cur.fetchall()
        columns = [
            {
                "name": r[0],
                "type": r[1],
                "max_length": r[2],
                "numeric_precision": r[3],
                "numeric_scale": r[4],
                "nullable": (r[5] == "YES"),
                "default": r[6],
            }
            for r in column_rows
        ]

        cur.execute(
            """
            SELECT con.contype,
                   con.conname,
                   pg_get_constraintdef(con.oid) AS definition,
                   (SELECT string_agg(a.attname, ', ' ORDER BY a.attnum)
                      FROM unnest(con.conkey) AS k(attnum)
                      JOIN pg_attribute a
                        ON a.attrelid = con.conrelid
                       AND a.attnum = k.attnum) AS columns
              FROM pg_constraint con
             WHERE con.conrelid = to_regclass(
                   quote_ident(%s) || '.' || quote_ident(%s)
               )
               AND con.contype IN ('p', 'u', 'f', 'c')
             ORDER BY con.contype, con.conname
            """,
            (sch, name),
        )
        constraints: Dict[str, Any] = {"primary_key": [], "foreign_keys": [],
                                       "unique": [], "check": []}
        type_to_key = {"p": "primary_key", "u": "unique",
                       "f": "foreign_keys", "c": "check"}
        for contype, conname, definition, con_columns in cur.fetchall():
            constraints[type_to_key[contype]].append(
                {"name": conname,
                 "columns": con_columns,
                 "definition": definition}
            )

        cur.execute(
            """
            SELECT indexname, indexdef
              FROM pg_indexes
             WHERE schemaname = %s AND tablename = %s
             ORDER BY indexname
            """,
            (sch, name),
        )
        indexes = [
            {"name": r[0], "definition": r[1]} for r in cur.fetchall()
        ]

    return {
        "table": f"{sch}.{name}",
        "columns": columns,
        "constraints": constraints,
        "indexes": indexes,
    }

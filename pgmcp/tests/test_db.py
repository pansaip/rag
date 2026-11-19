"""Offline tests for the database layer using a fake connection/cursor.

No PostgreSQL is required: the layer under test only talks to the
cursor interface (execute / fetchall / fetchmany / description), which
the fakes below provide.
"""

from __future__ import annotations

import unittest
from typing import Any, List, Optional, Tuple

try:
    from .. import db as db_mod
except (ImportError, ValueError):
    import db as db_mod  # type: ignore[no-redef]


class FakeDesc:
    """Stand-in for one DB-API description entry (name is field 0)."""

    def __init__(self, name: str) -> None:
        self._tup = (name, None, None, None, None, None, None)

    def __getitem__(self, i: int) -> Any:
        return self._tup[i]


#: Transaction-control statements the read-only wrapper issues; the fake
#: records them without consuming queued query results.
_TXN_STATEMENTS = frozenset({"BEGIN READ ONLY", "COMMIT", "ROLLBACK"})


class FakeCursor:
    """Replays a pre-queued list of (description, rows) per query
    execute(); transaction-control statements are recorded, not queued."""

    def __init__(
        self, results: List[Tuple[Optional[Any], List[Tuple[Any, ...]]]]
    ) -> None:
        self._results = list(results)
        self.last_sql: Optional[str] = None
        self.last_params: Optional[Any] = None
        self.description: Optional[Any] = None
        self._rows: List[Tuple[Any, ...]] = []
        self.executed: List[str] = []

    def __enter__(self) -> "FakeCursor":
        return self

    def __exit__(self, *args: Any) -> bool:
        return False

    def execute(self, sql: str, params: Optional[Any] = None) -> None:
        self.last_sql = sql
        self.executed.append(sql)
        if sql.strip().upper() in _TXN_STATEMENTS:
            return
        self.last_params = params
        self.description, self._rows = self._results.pop(0)

    def close(self) -> None:
        pass

    def fetchall(self) -> List[Tuple[Any, ...]]:
        out, self._rows = list(self._rows), []
        return out

    def fetchmany(self, size: int) -> List[Tuple[Any, ...]]:
        out, self._rows = self._rows[:size], self._rows[size:]
        return out


class FakeConn:
    def __init__(self, cursor: FakeCursor) -> None:
        self.cursor_obj = cursor
        self.closed = False

    def cursor(self) -> FakeCursor:
        return self.cursor_obj


def _desc(*names: str) -> List[FakeDesc]:
    return [FakeDesc(n) for n in names]


class ParseDsnTests(unittest.TestCase):
    def test_full_dsn(self) -> None:
        self.assertEqual(
            db_mod.parse_dsn("postgresql://u:p@h:5433/db"),
            {"database": "db", "user": "u", "password": "p",
             "host": "h", "port": 5433},
        )

    def test_percent_decoding(self) -> None:
        kwargs = db_mod.parse_dsn("postgresql://u:p%40w@h:5432/db")
        self.assertEqual(kwargs["password"], "p@w")

    def test_scheme_alias_and_minimal(self) -> None:
        self.assertEqual(
            db_mod.parse_dsn("postgres:///db"),
            {"database": "db"},
        )

    def test_bad_scheme_rejected(self) -> None:
        with self.assertRaises(ValueError):
            db_mod.parse_dsn("mysql://u:p@h/db")

    def test_missing_database_rejected(self) -> None:
        with self.assertRaises(ValueError):
            db_mod.parse_dsn("postgresql://u:p@h:5432/")


class ExecuteQueryTests(unittest.TestCase):
    def test_returns_dicts_and_count(self) -> None:
        cur = FakeCursor(
            [(_desc("id", "name"), [(1, "ada"), (2, "grace")])]
        )
        conn = FakeConn(cur)
        result = db_mod.execute_query(conn, "SELECT id, name FROM t")
        self.assertEqual(result["columns"], ["id", "name"])
        self.assertEqual(result["rows"], [{"id": 1, "name": "ada"},
                                          {"id": 2, "name": "grace"}])
        self.assertEqual(result["row_count"], 2)
        self.assertFalse(result["truncated"])

    def test_truncates_at_max_rows(self) -> None:
        rows = [(i, f"r{i}") for i in range(1_050)]
        cur = FakeCursor([(_desc("id", "name"), rows)])
        conn = FakeConn(cur)
        result = db_mod.execute_query(conn, "SELECT * FROM t",
                                      max_rows=1000)
        self.assertTrue(result["truncated"])
        self.assertEqual(len(result["rows"]), 1000)
        self.assertEqual(result["rows"][-1]["id"], 999)

    def test_no_description_gives_empty_result(self) -> None:
        cur = FakeCursor([(None, [])])
        conn = FakeConn(cur)
        result = db_mod.execute_query(conn, "WITH x AS (SELECT 1) SELECT * FROM x")
        self.assertEqual(result["rows"], [])
        self.assertEqual(result["row_count"], 0)

    def test_query_wrapped_in_readonly_transaction(self) -> None:
        # Regression: the session-level pin was silently ignored by the
        # driver; the real wall is an explicit BEGIN READ ONLY ... COMMIT
        # around every statement (server-enforced, SQLSTATE 25006).
        cur = FakeCursor([(_desc("id"), [(1,)])])
        conn = FakeConn(cur)
        db_mod.execute_query(conn, "SELECT 1")
        self.assertEqual(
            cur.executed, ["BEGIN READ ONLY", "SELECT 1", "COMMIT"]
        )


class ExplainTests(unittest.TestCase):
    def test_explain_returns_plan_lines(self) -> None:
        cur = FakeCursor([(None, [("Seq Scan on t (cost=0.00..1.02)",)])])
        conn = FakeConn(cur)
        plan = db_mod.execute_explain(conn, "SELECT * FROM t")
        self.assertEqual(plan, ["Seq Scan on t (cost=0.00..1.02)"])
        self.assertIn("EXPLAIN SELECT * FROM t", cur.executed)

    def test_explain_analyze_prefix(self) -> None:
        cur = FakeCursor([(None, [("Seq Scan on t",)])])
        conn = FakeConn(cur)
        db_mod.execute_explain(conn, "SELECT * FROM t", analyze=True)
        self.assertIn("EXPLAIN (ANALYZE, BUFFERS) SELECT * FROM t",
                      cur.executed)


class SchemaTests(unittest.TestCase):
    def test_list_schemas(self) -> None:
        cur = FakeCursor([(None, [("app",), ("public",)])])
        conn = FakeConn(cur)
        self.assertEqual(db_mod.list_schemas(conn), ["app", "public"])
        self.assertTrue(any("information_schema.schemata" in s
                            for s in cur.executed))

    def test_list_tables_shapes_dicts(self) -> None:
        cur = FakeCursor(
            [(
                _desc("table_type", "table_name", "estimate", "total_size"),
                [("BASE TABLE", "users", 42, "16 kB"),
                 ("VIEW", "active_users", None, "8 bytes")],
            )]
        )
        conn = FakeConn(cur)
        tables = db_mod.list_tables(conn, "public")
        self.assertEqual(
            tables,
            [
                {"table_type": "BASE TABLE", "name": "users",
                 "estimated_rows": 42, "total_size": "16 kB"},
                {"table_type": "VIEW", "name": "active_users",
                 "estimated_rows": None, "total_size": "8 bytes"},
            ],
        )
        self.assertEqual(cur.last_params, ("public",))

    def test_describe_table_roundtrip(self) -> None:
        columns = [
            ("id", "integer", None, 32, 0, "NO", "nextval('t_id_seq'::regclass)"),
            ("email", "character varying", 255, None, None, "YES", None),
        ]
        constraints = [
            ("p", "t_pkey", "PRIMARY KEY (id)", "id"),
            ("f", "t_fk", "FOREIGN KEY (owner_id) REFERENCES owners(id)",
             "owner_id"),
        ]
        indexes = [("t_pkey", "CREATE UNIQUE INDEX t_pkey ON t USING btree (id)")]
        cur = FakeCursor([
            (_desc("column_name", "data_type", "character_maximum_length",
                   "numeric_precision", "numeric_scale", "is_nullable",
                   "column_default"), columns),
            (_desc("contype", "conname", "definition", "columns"),
             constraints),
            (_desc("indexname", "indexdef"), indexes),
        ])
        conn = FakeConn(cur)
        info = db_mod.describe_table(conn, "users", "public")
        self.assertEqual(info["table"], "public.users")
        self.assertEqual(len(info["columns"]), 2)
        self.assertEqual(info["columns"][0]["name"], "id")
        self.assertFalse(info["columns"][0]["nullable"])
        self.assertTrue(info["columns"][1]["nullable"])
        self.assertEqual(info["constraints"]["primary_key"][0]["name"],
                         "t_pkey")
        self.assertEqual(info["constraints"]["foreign_keys"][0]["columns"],
                         "owner_id")
        self.assertEqual(len(info["indexes"]), 1)

    def test_describe_table_schema_qualified_name(self) -> None:
        cur = FakeCursor([
            (_desc("column_name", "data_type", "character_maximum_length",
                   "numeric_precision", "numeric_scale", "is_nullable",
                   "column_default"), []),
            (_desc("contype", "conname", "definition", "columns"), []),
            (_desc("indexname", "indexdef"), []),
        ])
        conn = FakeConn(cur)
        info = db_mod.describe_table(conn, "app.users")
        self.assertEqual(info["table"], "app.users")
        # The first (columns) query must use the qualified parts.
        self.assertEqual(cur.last_params, ("app", "users"))


if __name__ == "__main__":
    unittest.main()

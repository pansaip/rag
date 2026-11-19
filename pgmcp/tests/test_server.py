"""Offline tests for the server layer's pure helpers (no PostgreSQL)."""

from __future__ import annotations

import os
import unittest

try:
    from .. import server
    from ..sqlguard import SqlError
except (ImportError, ValueError):
    import server  # type: ignore[no-redef]
    from sqlguard import SqlError  # type: ignore[no-redef]


class QualifiedIdentTests(unittest.TestCase):
    def test_simple_name(self) -> None:
        self.assertEqual(server._qualified_ident("users"), '"users"')

    def test_schema_qualified(self) -> None:
        self.assertEqual(
            server._qualified_ident("public.users"), '"public"."users"'
        )

    def test_rejects_injection(self) -> None:
        for bad in ("users; DROP TABLE x", 'users" OR "1"="1', "users x",
                    "users -- c", "us ers", "", ".", "a.b.c", "a..b"):
            with self.assertRaises(SqlError, msg=bad):
                server._qualified_ident(bad)


class DsnTests(unittest.TestCase):
    def test_missing_env_raises(self) -> None:
        saved = os.environ.pop(server._ENV_DSN, None)
        try:
            with self.assertRaises(RuntimeError):
                server._dsn()
        finally:
            if saved is not None:
                os.environ[server._ENV_DSN] = saved

    def test_env_value_returned(self) -> None:
        saved = os.environ.get(server._ENV_DSN)
        os.environ[server._ENV_DSN] = "postgresql://u:p@h:5432/d"
        try:
            self.assertEqual(server._dsn(), "postgresql://u:p@h:5432/d")
        finally:
            if saved is None:
                os.environ.pop(server._ENV_DSN, None)
            else:
                os.environ[server._ENV_DSN] = saved


class ServerShapeTests(unittest.TestCase):
    """The module wires up a stdio MCP server with the expected tools."""

    def test_main_exists(self) -> None:
        self.assertTrue(callable(server.main))

    def test_server_has_expected_tool_names(self) -> None:
        import asyncio
        tools = asyncio.run(server.server.list_tools())
        names = {t.name for t in tools}
        self.assertEqual(
            names,
            {
                "list_schemas",
                "list_tables",
                "describe_table",
                "sample_rows",
                "run_query",
                "explain_query",
            },
        )


if __name__ == "__main__":
    unittest.main()

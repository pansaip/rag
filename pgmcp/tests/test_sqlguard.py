"""Offline tests for the read-only SQL guard (no PostgreSQL needed)."""

from __future__ import annotations

import unittest

try:
    from ..sqlguard import SqlError, validate_read_only
except (ImportError, ValueError):
    from sqlguard import SqlError, validate_read_only  # type: ignore[no-redef]


class ReadOnlyAcceptTests(unittest.TestCase):
    def test_simple_select(self) -> None:
        self.assertEqual(
            validate_read_only("SELECT id, name FROM users"),
            "SELECT id, name FROM users",
        )

    def test_select_collapses_whitespace_and_newlines(self) -> None:
        self.assertEqual(
            validate_read_only("SELECT\n  id,\n  name\n  FROM   users"),
            "SELECT id, name FROM users",
        )

    def test_select_with_join_and_where(self) -> None:
        sql = (
            "SELECT u.id, c.title FROM users u "
            "JOIN comments c ON c.user_id = u.id WHERE c.active"
        )
        self.assertEqual(validate_read_only(sql), sql)

    def test_with_cte(self) -> None:
        sql = "WITH t AS (SELECT 1 AS x) SELECT x FROM t"
        self.assertEqual(validate_read_only(sql), sql)

    def test_table_command(self) -> None:
        self.assertEqual(validate_read_only("TABLE users"), "TABLE users")

    def test_table_with_limit(self) -> None:
        self.assertEqual(
            validate_read_only("TABLE public.users LIMIT 10"),
            "TABLE public.users LIMIT 10",
        )

    def test_comments_are_stripped(self) -> None:
        sql = "SELECT 1 -- trailing comment"
        self.assertEqual(validate_read_only(sql), "SELECT 1")

    def test_block_comment_stripped(self) -> None:
        sql = "/* header */ SELECT 1"
        self.assertEqual(validate_read_only(sql), "SELECT 1")

    def test_comment_cannot_mask_statement_stack(self) -> None:
        # ';' inside the comment must not look like statement stacking
        # once comments are removed.
        with self.assertRaises(SqlError):
            validate_read_only("SELECT 1; -- note")


class ReadOnlyRejectTests(unittest.TestCase):
    def test_empty(self) -> None:
        with self.assertRaises(SqlError):
            validate_read_only("")

    def test_whitespace_only(self) -> None:
        with self.assertRaises(SqlError):
            validate_read_only("   \n  ")

    def test_comments_only(self) -> None:
        with self.assertRaises(SqlError):
            validate_read_only("-- nothing here")

    def test_insert(self) -> None:
        with self.assertRaises(SqlError):
            validate_read_only("INSERT INTO t (a) VALUES (1)")

    def test_update(self) -> None:
        with self.assertRaises(SqlError):
            validate_read_only("UPDATE t SET a = 1")

    def test_delete(self) -> None:
        with self.assertRaises(SqlError):
            validate_read_only("DELETE FROM t")

    def test_drop(self) -> None:
        with self.assertRaises(SqlError):
            validate_read_only("DROP TABLE t")

    def test_truncate(self) -> None:
        with self.assertRaises(SqlError):
            validate_read_only("TRUNCATE t")

    def test_create(self) -> None:
        with self.assertRaises(SqlError):
            validate_read_only("CREATE TABLE t (a int)")

    def test_alter(self) -> None:
        with self.assertRaises(SqlError):
            validate_read_only("ALTER TABLE t ADD COLUMN b int")

    def test_copy(self) -> None:
        with self.assertRaises(SqlError):
            validate_read_only("COPY t TO STDOUT")

    def test_grant(self) -> None:
        with self.assertRaises(SqlError):
            validate_read_only("GRANT ALL ON t TO x")

    def test_vacuum(self) -> None:
        with self.assertRaises(SqlError):
            validate_read_only("VACUUM t")

    def test_set_command(self) -> None:
        with self.assertRaises(SqlError):
            validate_read_only("SET SESSION AUTHORIZATION x")

    def test_multi_statement(self) -> None:
        with self.assertRaises(SqlError):
            validate_read_only("SELECT 1; SELECT 2")

    def test_trailing_semicolon(self) -> None:
        with self.assertRaises(SqlError):
            validate_read_only("SELECT 1;")

    def test_semicolon_inside_string_is_allowed(self) -> None:
        # A ';' inside a quoted literal is not statement stacking.
        self.assertEqual(
            validate_read_only("SELECT 'a;b' AS x"), "SELECT 'a;b' AS x"
        )

    def test_escaped_quote_in_string(self) -> None:
        self.assertEqual(
            validate_read_only("SELECT 'it''s; fine' AS x"),
            "SELECT 'it''s; fine' AS x",
        )

    def test_unclosed_string_literal_rejected(self) -> None:
        with self.assertRaises(SqlError):
            validate_read_only("SELECT 'unterminated")

    def test_table_with_where_rejected(self) -> None:
        # TABLE does not take a WHERE clause; anything beyond LIMIT is
        # refused so the form cannot be extended into other commands.
        with self.assertRaises(SqlError):
            validate_read_only("TABLE t WHERE id = 1")

    def test_table_with_offset_rejected(self) -> None:
        with self.assertRaises(SqlError):
            validate_read_only("TABLE t LIMIT 1 OFFSET 2")


if __name__ == "__main__":
    unittest.main()

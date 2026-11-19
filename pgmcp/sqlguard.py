"""Read-only SQL guard for the PostgreSQL MCP server.

Pure logic: parses a candidate SQL string with :mod:`sqlparse` and rejects
anything that is not a single read-only statement.  No I/O, so the rules
can be unit-tested offline (no PostgreSQL required).

Allowed
-------
- One ``SELECT`` statement.
- One ``WITH`` statement (CTEs are inherently read-only here because a
  bare ``WITH`` without a data-modifying CTE still ends in SELECT).
- One ``TABLE <name> [LIMIT n]`` statement (the ``TABLE`` command is
  equivalent to ``SELECT * FROM <name>``; only an optional ``LIMIT`` is
  permitted so the form cannot be extended into a DDL).

Rejected
--------
- Empty input, or input that is only comments.
- Any statement whose first keyword is not SELECT / WITH / TABLE
  (covers ``INSERT``, ``UPDATE``, ``DELETE``, ``DROP``, ``CREATE``,
  ``ALTER``, ``TRUNCATE``, ``VACUUM``, ``GRANT``, ``COPY``, ...).
- Multiple statements (statement stacking via ``;``).
- ``COPY`` anywhere in the statement (data can leave or enter the
  database through it).
- Any other clause on a ``TABLE`` statement.
"""

from __future__ import annotations

import re

import sqlparse

#: Statement keywords that are allowed as the first token of a statement.
_READ_ONLY_KEYWORDS = frozenset({"SELECT", "WITH", "TABLE"})


class SqlError(ValueError):
    """Raised when a candidate SQL string fails the read-only guard."""


def _flatten(sql: str) -> str:
    """Collapse all runs of whitespace into single spaces."""
    return " ".join(sql.split())


def _strip_comments(sql: str) -> str:
    """Remove SQL comments using sqlparse (quote-aware).

    A ``--`` inside a string literal is not a comment; sqlparse
    understands that, which a hand-rolled ``--`` split would not.
    """
    return sqlparse.format(sql, strip_comments=True).strip()


def _first_keyword(statement: sqlparse.sql.Statement) -> str:
    """Upper-cased first significant token of *statement* ('' if none)."""
    token = statement.token_first(skip_cm=True)
    if token is None:
        return ""
    return token.normalized.upper()


def _outside_string_semicolon(sql: str) -> bool:
    """True if *sql* contains ``;`` outside single-quoted string
    literals, or has an unclosed string literal.

    A hand-rolled scanner (quote-aware) instead of a plain
    ``";" in sql`` so ``SELECT 'a;b'`` is not confused with statement
    stacking.
    """
    in_string = False
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if in_string:
            if ch == "'":
                if i + 1 < n and sql[i + 1] == "'":
                    i += 2  # escaped quote inside the literal
                    continue
                in_string = False
            i += 1
            continue
        if ch == "'":
            in_string = True
        elif ch == ";":
            return True
        i += 1
    return in_string  # unclosed literal -> treat as unsafe


def validate_read_only(sql: str) -> str:
    """Validate *sql* as a single read-only statement.

    Returns the cleaned, single-line SQL that should be executed.

    Raises
    ------
    SqlError
        If *sql* is not exactly one read-only statement.
    """
    if not sql or not sql.strip():
        raise SqlError("SQL is empty")

    stripped = _strip_comments(sql)
    if not stripped:
        raise SqlError("SQL is empty after removing comments")

    flat = _flatten(stripped)

    # Any semicolon outside string literals (trailing or mid-string)
    # enables statement stacking; an unclosed literal is unsafe too.
    if _outside_string_semicolon(flat):
        raise SqlError(
            "Semicolon is not allowed (statement stacking)"
        )

    parsed = sqlparse.parse(flat)
    statements = [s for s in parsed if s.token_first(skip_cm=True) is not None]
    if len(statements) != 1:
        raise SqlError(f"Expected exactly one statement, got {len(statements)}")

    statement = statements[0]
    keyword = _first_keyword(statement)
    if keyword not in _READ_ONLY_KEYWORDS:
        raise SqlError(
            "Only read-only statements are allowed (SELECT / WITH / TABLE); "
            f"got {keyword!r}"
        )

    # COPY can appear as a top-level command only, and is already
    # rejected by the keyword check; as a belt-and-braces measure also
    # reject it if it somehow appears as a word token elsewhere.
    if re.search(r"\bCOPY\b", flat):
        raise SqlError("COPY is not allowed")

    if keyword == "TABLE":
        # The TABLE command must be exactly ``TABLE <name>`` or
        # ``TABLE <name> LIMIT <n>``.  <name> may be schema-qualified.
        if not re.fullmatch(
            r"TABLE\s+\S+(?:\s+LIMIT\s+\d+)?", flat, re.IGNORECASE
        ):
            raise SqlError(
                "TABLE statements must be of the form "
                "'TABLE <name> [LIMIT n]'"
            )

    return flat


__all__ = ["SqlError", "validate_read_only"]

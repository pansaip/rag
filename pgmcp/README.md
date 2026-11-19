# PostgreSQL MCP Server

An [MCP](https://modelcontextprotocol.io) server for the `rag` monorepo,
implementing the **PostgreSQL MCP** node in `mcp-architecture.html`. It
gives any MCP client (e.g. Claude Code) the ability to **explore the
schema** and **run read-only queries** against a PostgreSQL database
over stdio.

The server is strictly **read-only**, enforced in layers:

- **Server-enforced wall** — every statement runs inside an explicit
  `BEGIN READ ONLY` transaction, which PostgreSQL refuses to write in
  (SQLSTATE `25006: cannot execute INSERT in a read-only transaction`).
  This is enforced by the server, not the client, so it holds even if
  the SQL guard below were bypassed or a write reached the connection
  directly.
- **SQL guard** — every free-form query additionally passes
  `pgmcp/sqlguard.py`, which allows exactly one `SELECT` / `WITH` /
  `TABLE` statement (no `;`, no `COPY`, no DML/DDL).
- **Identifier quoting** — `sample_rows` accepts only
  `[A-Za-z0-9_.]` and double-quotes each part, so a table name cannot
  inject SQL.
- **Bounds** — `statement_timeout` is 30 s and result sets are capped
  (default 100 rows, max 1000).

## Tools

| Tool             | Description                                                     |
| ---------------- | --------------------------------------------------------------- |
| `list_schemas`   | User-defined schemas in the database.                           |
| `list_tables`    | Tables + views of a schema with row estimates and sizes.        |
| `describe_table` | Columns, PK/FK/unique keys, check constraints and indexes.      |
| `sample_rows`    | First N rows of a table (`SELECT * LIMIT N`, N capped at 500).  |
| `run_query`      | Any read-only `SELECT` / `WITH` / `TABLE` (guard-checked).      |
| `explain_query`  | Execution plan of a read-only query (`EXPLAIN`, optional `ANALYZE`). |

## Setup

```powershell
Set-Location .\pgmcp
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Configuration

The database is selected with the `PG_DATABASE_URL` environment
variable (see `.env.example`):

```
PG_DATABASE_URL=postgresql://user:password@localhost:5432/mydb
```

`user`/`password`/`host` may be percent-encoded (URL form, e.g.
`%40` for `@`).  The driver is **pg8000** (pure Python, no native
libpq), which matters on locked-down machines where binary-wheel
policies block psycopg's DLLs.

## Run

From the **repository root** (so the `pgmcp` package resolves):

```powershell
Set-Location ..
$env:PG_DATABASE_URL = "postgresql://user:password@localhost:5432/mydb"
.\pgmcp\.venv\Scripts\python.exe -m pgmcp.server
```

The server speaks the MCP protocol on **stdio** (JSON-RPC), so it is
meant to be launched by an MCP host, not talked to directly.

## Wire it into an MCP client

Example `mcpServers` config (Claude Code / any MCP client):

```json
{
  "mcpServers": {
    "rag-postgres": {
      "command": "C:\\Users\\ASUS\\Documents\\rag\\pgmcp\\.venv\\Scripts\\python.exe",
      "args": ["-m", "pgmcp.server"],
      "cwd": "C:\\Users\\ASUS\\Documents\\rag",
      "env": {
        "PG_DATABASE_URL": "postgresql://user:password@localhost:5432/mydb"
      }
    }
  }
}
```

## Safety model

Read-only is enforced in layers (strongest first) — see the
**Safety** bullets at the top of this file:

1. **Server wall** — every statement runs in `BEGIN READ ONLY`;
   PostgreSQL itself refuses any write (SQLSTATE `25006`). This is the
   guarantee that actually holds.
2. **SQL guard** — `sqlguard.py` allows one `SELECT`/`WITH`/`TABLE`
   only (no `;`, `COPY`, or DML/DDL).
3. **Identifier quoting** — `sample_rows` restricts names to
   `[A-Za-z0-9_.]` and double-quotes each part.
4. **Bounds** — row caps (100 default / 1000 max) + 30 s statement
   timeout.

> **Note for operators:** the server enforces read-only *itself* via
> the read-only transaction, but the cleanest production setup is still
> to point `PG_DATABASE_URL` at a PostgreSQL **role without write
> privileges** — that way even a compromise of the MCP server process
> cannot modify data.

## Tests

Offline `unittest` suite (no network, no PostgreSQL, no LLM) — the
guard and the DB layer are exercised with fakes, so the suite runs
anywhere:

```powershell
Set-Location .
.\pgmcp\.venv\Scripts\python.exe -m unittest discover -s pgmcp/tests -p "test_*.py" -v
```

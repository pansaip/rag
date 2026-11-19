"""End-to-end smoke test: drive the stdio MCP server with a real MCP
client against a live PostgreSQL (Docker container pgmcp-smoke).

Run manually, not part of the offline unit suite:

    set PG_DATABASE_URL=postgresql://postgres:smoke@localhost:55432/smoke
    pgmcp\\.venv\\Scripts\\python.exe pgmcp\\smoke_e2e.py
"""

from __future__ import annotations

import asyncio
import json
import os
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main() -> int:
    dsn = os.environ.get("PG_DATABASE_URL", "")
    if not dsn:
        print("PG_DATABASE_URL not set")
        return 2

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "pgmcp.server"],
        env={**os.environ, "PG_DATABASE_URL": dsn},
    )

    failures = 0
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = (await session.list_tools()).tools
            print("tools:", sorted(t.name for t in tools))

            async def call(name: str, **args) -> dict:
                result = await session.call_tool(name, args)
                text = result.content[0].text
                try:
                    data = json.loads(text)
                except json.JSONDecodeError:
                    print(f"{name}: NOT JSON: {text[:200]}")
                    return {}
                if isinstance(data, dict) and data.get("error"):
                    print(f"{name}: ERROR -> {data['error']}")
                return data

            # 1. list_schemas
            data = await call("list_schemas")
            assert "public" in data.get("schemas", []), data
            print("list_schemas OK:", data["schemas"])

            # 2. list_tables
            data = await call("list_tables")
            names = {t["name"] for t in data.get("tables", [])}
            assert {"users", "orders"} <= names, data
            print("list_tables OK:", sorted(names))

            # 3. describe_table
            data = await call("describe_table", table="users")
            cols = {c["name"] for c in data.get("columns", [])}
            assert {"id", "email", "full_name", "created_at"} <= cols
            pk = data["constraints"]["primary_key"]
            assert pk and pk[0]["columns"] == "id"
            print("describe_table OK: pk =", pk[0]["definition"])

            # 4. describe_table on orders -> must show FK
            data = await call("describe_table", table="orders")
            fks = data["constraints"]["foreign_keys"]
            assert fks and "users" in fks[0]["definition"], fks
            idx = {i["name"] for i in data["indexes"]}
            assert "orders_user_idx" in idx, idx
            print("describe_table(orders) OK: fk =", fks[0]["definition"])

            # 5. sample_rows
            data = await call("sample_rows", table="users", limit=2)
            assert len(data.get("rows", [])) == 2, data
            assert data["rows"][0]["email"], data
            print("sample_rows OK: first =", data["rows"][0]["email"])

            # 6. run_query with join + aggregation
            sql = (
                "SELECT u.full_name, count(o.id) AS n, sum(o.amount) AS total "
                "FROM users u JOIN orders o ON o.user_id = u.id "
                "GROUP BY u.full_name ORDER BY total DESC NULLS LAST"
            )
            data = await call("run_query", sql=sql)
            rows = data.get("rows", [])
            assert rows and rows[0]["full_name"] == "Ada Lovelace", rows
            assert data["rows"][0]["n"] == 2
            print("run_query OK:", rows)

            # 7. run_query: injection attempt must be rejected
            data = await call("run_query", sql="SELECT 1; DROP TABLE users")
            assert data.get("error"), data
            print("run_query(reject) OK:", data["error"])

            # 8. run_query: DML must be rejected
            data = await call("run_query",
                              sql="INSERT INTO users (email) VALUES ('x')")
            assert data.get("error"), data
            print("run_query(reject DML) OK:", data["error"])

            # 9. DB-level wall: even if guard missed it, READ ONLY blocks
            data = await call(
                "run_query",
                sql="SELECT set_config('role', 'x', false)  -- noop",
            )
            # (information; set_config in a read-only txn is refused)
            print("read-only session check:",
                  data.get("error", "allowed (harmless)"))

            # 10. explain_query
            data = await call("explain_query",
                              sql="SELECT * FROM orders WHERE user_id = 1")
            plan = data.get("plan", [])
            assert plan and "plan" not in data.get("error", ""), data
            print("explain_query OK:", plan[-1])

            # 11. explain_query analyze
            data = await call("explain_query",
                              sql="SELECT * FROM orders WHERE user_id = 1",
                              analyze=True)
            assert "Execution Time" in "\n".join(data.get("plan", []))
            print("explain_query(analyze) OK")

            # 12. run_query WITH CTE
            data = await call(
                "run_query",
                sql=("WITH big AS (SELECT amount FROM orders "
                     "WHERE amount > 50) SELECT count(*) AS n FROM big"),
            )
            assert data.get("rows", [{}])[0].get("n") == 2, data
            print("run_query(CTE) OK:", data["rows"])

            # 13. sample_rows rejects bad identifiers
            data = await call("sample_rows", table="users; DROP TABLE x")
            assert data.get("error", "").startswith("Unsafe table"), data
            print("sample_rows(reject) OK:", data["error"])

    print("SMOKE-OK")
    return failures


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))

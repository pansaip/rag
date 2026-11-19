"""PostgreSQL MCP server for the rag monorepo.

Exposes a PostgreSQL database (schema exploration + read-only SQL) to any
MCP client over the Model Context Protocol.
"""

from __future__ import annotations

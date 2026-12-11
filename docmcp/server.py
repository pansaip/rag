"""MCP server exposing the rag monorepo's documents (Document MCP).
Run as a stdio MCP server (from the repository root):
    python -m docmcp.server

Tools
-----
- list_documents : repo-relative paths of all .md/.txt/.pdf files
- search_documents : full-text search across those files
- read_document  : read the full text of a single file by repo-relative path

The server is read-only and strictly restricted to .md / .txt / .pdf files
under the repository root.
"""

from __future__ import annotations

import json
from typing import Any

from mcp.server.mcpserver import MCPServer  # MCP SDK v2

try:
    from .search import default_index
    from .search import read_document as read_doc
    from .search import search
except (ImportError, ValueError):
    from search import default_index  # type: ignore[no-redef]
    from search import read_document as read_doc  # type: ignore[no-redef]
    from search import search  # type: ignore[no-redef]

server: Any = MCPServer("rag-document-mcp")


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

@server.tool()
def list_documents() -> str:
    """List all .md, .txt and .pdf files in the rag monorepo as repo-relative paths."""
    index = default_index()
    paths = [index.relative(p) for p in index.discover()]
    return json.dumps(paths, indent=2)


@server.tool()
def search_documents(query: str, limit: int = 20) -> str:
    """Full-text search across all .md/.txt/.pdf files.
    Returns matching files ranked by relevance, each with short snippets.
    """
    index = default_index()
    hits = search(query, index, limit)
    if not hits:
        return f"No documents matched: {query!r}"
    return json.dumps([h.to_dict() for h in hits], indent=2, ensure_ascii=False)


@server.tool()
def read_document(path: str) -> str:
    """Read and return the full text of a single .md/.txt/.pdf file.
    ``path`` is the repo-relative file path, e.g. "docs/IMPROVEMENT-PLAN.md".
    """
    index = default_index()
    return read_doc(path, index)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Run the stdio MCP server."""
    server.run(transport="stdio")


if __name__ == "__main__":
    main()

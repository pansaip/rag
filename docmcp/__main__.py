"""Allow ``python -m docmcp`` to start the stdio MCP server."""

from __future__ import annotations

try:
    from .server import main
except (ImportError, ValueError):
    from server import main  # type: ignore[no-redef]

if __name__ == "__main__":
    main()

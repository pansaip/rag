# Document MCP Server

An [MCP](https://modelcontextprotocol.io) server for the `rag` monorepo,
implementing the **Document MCP** node in `mcp-architecture.html`. It exposes
the repository's `.md`, `.txt` and `.pdf` files (from `vani/`, `hybrid/`,
`wiki/` and the shared `docs/`) to any MCP client over stdio.

## Tools

| Tool             | Description                                             |
| ---------------- | ------------------------------------------------------- |
| `list_documents` | Repo-relative paths of every `.md`/`.txt`/`.pdf` file.  |
| `search_documents` | Full-text search; returns ranked files + snippets.    |
| `read_document`  | Full text of one file by repo-relative path.            |

The server is **read-only** and only ever serves `.md`, `.txt` or `.pdf`
files located under the repository root. Path traversal outside the root and
other file types are rejected.

## Setup

```powershell
Set-Location .\docmcp
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`pymupdf` is only needed to read PDFs; Markdown and text work without it.

## Run

From the **repository root** (so the `docmcp` package resolves):

```powershell
Set-Location ..
.\docmcp\.venv\Scripts\python.exe -m docmcp.server
```

The server speaks the MCP protocol on **stdio** (JSON-RPC), so it is meant to
be launched by an MCP host, not talked to directly.

## Wire it into an MCP client

Example `mcpServers` config (Claude Code / any MCP client):

```json
{
  "mcpServers": {
    "rag-documents": {
      "command": "C:\\Users\\ASUS\\Documents\\rag\\docmcp\\.venv\\Scripts\\python.exe",
      "args": ["-m", "docmcp.server"],
      "cwd": "C:\\Users\\ASUS\\Documents\\rag"
    }
  }
}
```

## Tests

Offline `unittest` suite (no network, no LLM), run as a package from the
**repository root**:

```powershell
Set-Location .
python -m unittest docmcp.tests.test_docmcp -v
```

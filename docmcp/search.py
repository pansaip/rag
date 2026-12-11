"""File discovery and full-text search over the rag monorepo docs.

The server walks the repository on every call (no stale cache) and ranks
hits with a simple, deterministic word-frequency score: files are ranked
by total number of query-term occurrences, ties broken by path so results
are stable across runs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from docmcp.extract import extract_text, is_allowed_path

try:
    from .extract import extract_text, is_allowed_path
except (ImportError, ValueError):
    from extract import extract_text, is_allowed_path  # type: ignore[no-redef]

#: Directories never worth descending into. ``data`` is excluded so the
#: app workspaces' user-uploaded documents (``<app>/data/``) never leak
#: into this server's repo-docs index.
_SKIP_DIRS: frozenset[str] = frozenset({
    "node_modules", ".venv", "venv", "__pycache__", ".git", ".next", "out",
    "dist", "build", ".idea", ".vscode", "data",
})

_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_SNIPPET_MAX = 300


@dataclass(frozen=True)
class SearchHit:
    """One file's worth of search results."""

    path: str                 # repo-relative posix path
    score: int                # total occurrences of any query term
    snippets: tuple[str, ...]  # lines containing a query term (top matches)

    def to_dict(self) -> dict[str, object]:
        return {
            "path": self.path,
            "score": self.score,
            "snippets": list(self.snippets),
        }


@dataclass
class DocumentIndex:
    """A discovered set of documents rooted at *root*."""

    root: Path

    def __post_init__(self) -> None:
        self.root = Path(self.root).resolve()

    def discover(self) -> list[Path]:
        """Return every readable .md/.txt/.pdf file under root, sorted."""
        found: list[Path] = []
        for path in sorted(self.root.rglob("*")):
            if not path.is_file() or not is_allowed_path(path):
                continue
            if any(part in _SKIP_DIRS for part in path.parts):
                continue
            found.append(path)
        return found

    def relative(self, path: Path) -> str:
        """Repo-relative posix path for *path*."""
        return Path(path).resolve().relative_to(self.root).as_posix()

    def resolve(self, rel_path: str) -> Path:
        """Resolve *rel_path* against root, refusing escapes outside it."""
        candidate = (self.root / rel_path).resolve()
        if candidate != self.root and self.root not in candidate.parents:
            raise FileNotFoundError(f"path outside document root: {rel_path}")
        return candidate


def default_index() -> DocumentIndex:
    """Index rooted at the repository root (the parent of docmcp/)."""
    return DocumentIndex(Path(__file__).resolve().parent.parent)


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens used for matching."""
    return _TOKEN_RE.findall(text)


def search(query: str, index: DocumentIndex | None = None,
           limit: int = 20) -> list[SearchHit]:
    """Full-text search for *query* across the indexed documents.

    Scoring: for each file, score = sum of occurrences of each unique
    query token (case-insensitive whole-word-ish token match). Files with
    score 0 are omitted. Results are sorted by score descending, then
    path ascending, and truncated to *limit*.
    """
    index = index or default_index()
    query_tokens: list[str] = []
    for token in tokenize(query):
        if token not in query_tokens:
            query_tokens.append(token)
    if not query_tokens:
        return []

    hits: list[SearchHit] = []
    for path in index.discover():
        try:
            text = extract_text(path)
        except (OSError, ValueError):
            continue  # unreadable file: skip rather than fail the search
        lowered = text.lower()
        score = 0
        snippets: list[str] = []
        for line in text.splitlines():
            line_lower = line.lower()
            if any(tok in line_lower for tok in query_tokens):
                score += sum(line_lower.count(tok) for tok in query_tokens)
                if len(snippets) < 3 and line.strip():
                    snippets.append(_trim(line.strip(), _SNIPPET_MAX))
        if score <= 0:
            continue
        hits.append(SearchHit(path=index.relative(path), score=score,
                              snippets=tuple(snippets)))

    hits.sort(key=lambda h: (-h.score, h.path))
    return hits[: max(0, limit)]


def read_document(rel_path: str,
                  index: DocumentIndex | None = None) -> str:
    """Read and return the full text of *rel_path* (repo-relative).

    Raises:
        FileNotFoundError: if the file does not exist under the root.
        ValueError: if the file is not an allowed type or is unreadable.
    """
    index = index or default_index()
    path = index.resolve(rel_path)
    if not path.is_file():
        raise FileNotFoundError(rel_path)
    if not is_allowed_path(path):
        raise ValueError(
            f"{rel_path} is not a supported document type "
            f"(.md, .txt, .pdf)"
        )
    return extract_text(path)


def _trim(line: str, max_len: int) -> str:
    return line if len(line) <= max_len else line[: max_len - 1] + "…"

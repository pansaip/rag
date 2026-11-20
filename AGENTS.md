# Repository Guidelines

This monorepo contains three independent document-chat RAG applications, each
with a FastAPI backend and a Next.js frontend:

- `vani/` — **Vanilla RAG**: flat dense-vector retrieval over document chunks.
- `hybrid/` — **Hybrid RAG**: dense vector search + knowledge-graph path, fused
  with reciprocal-rank fusion. Code lives directly under `hybrid/`.
- `wiki/` — **LLM Wiki**: builds a structured, interlinked wiki per document and
  retrieves by navigating it (title-weighted), augmented by dense vectors.

`docs/` holds shared project documentation (see `docs/IMPROVEMENT-PLAN.md`).
Shared infrastructure belongs in `infrastructure/` only where appropriate.

## Backend (Python / FastAPI)

Each app has its own virtualenv under its folder (`<app>/.venv`). Python 3.11.

- **vani** tests import `api.*`, so run from inside `vani/`:
  ```powershell
  Set-Location .\vani
  .\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"
  ```
- **hybrid** and **wiki** tests import `hybrid.*` / `wiki.*`, so run them from
  the **repository root**:
  ```powershell
  .\hybrid\.venv\Scripts\python.exe -m unittest discover -s hybrid/tests -p "test_*.py"
  .\wiki\.venv\Scripts\python.exe -m unittest discover -s wiki/tests -p "test_*.py"
  ```
  (`wiki/` currently shares `hybrid/.venv` if it has no venv of its own.)

## Frontend (Next.js / React)

Each app has its own `package.json`. Run from inside the app folder:

```powershell
Set-Location .\<app>
npm.cmd install
npm.cmd test        # node --test against tests/*.test.mjs
npm.cmd run dev     # http://localhost:3000
```

Node v26 strips TypeScript types natively, so the pure-logic frontend tests run
without a full build.

## Configuration and LLM

Backends load a `.env` from `<app>/.env` (never committed). Safe templates live
at `<app>/.env.example`. The wiki is configured for **Qwen 3.8**
(`ptm-qwen-3.8-27b-vv`) with a Thai-default system instruction; embeddings use
`vllm-BAAI/bge-m3`. LLM sampling is tunable via `LLM_TEMPERATURE` and
`LLM_MAX_OUTPUT_TOKENS`. Set `NEXT_PUBLIC_API_BASE_URL` for the frontend
(default `http://127.0.0.1:8000`).

## LLMOps

Each workspace has privacy-conscious LLMOps (see `wiki/OBSERVABILITY.md` and the
equivalents): local metadata-only JSONL chat traces (on by default, opt out with
`<APP>_ENABLE_OBSERVABILITY=0`), an offline evaluator, an offline trace
summarizer, a read-only retrieval collector, and (wiki) an offline trend report.
Traces never store questions, answers, passages, filenames, document IDs, or
credentials.

## Coding Style

- Python: type hints on public functions, `from __future__ import annotations`,
  and the repo's `try: from .x import ... except (ImportError, ValueError): from x import ...`
  pattern so modules work both as a package and standalone.
- Lint (wiki backend): `ruff` with a pinned rule set in `wiki/ruff.toml` — run
  `uvx ruff check wiki/` or `npm run lint:py` from `wiki/`. Keep it clean; the
  rule selection is pinned there deliberately so a newer ruff default can't
  silently change what lint enforces.
- Frontend: functional React, Tailwind utility classes, `@/` path alias.
- Keep retrieval logic deterministic and dependency-free where possible so it is
  reproducible and offline-testable.

## Testing

- Python: `unittest`, one suite per app as above. Name tests for the behavior
  they check. Prefer deterministic, offline fixtures; keep network-dependent
  behavior (the real LLM / embeddings) out of unit tests.
- Frontend: `node --test` against `tests/*.test.mjs`.
- The wiki ships a **real Thai golden set** (`wiki/evaluation/thai_dataset.json`)
  and a committed retrieval baseline guarded by offline tests — run
  `python -m wiki.evaluation.run_baseline` to regenerate it after a retrieval
  change (needs the embeddings endpoint; no LLM).

## Commits and Pull Requests

- Write concise, imperative commit subjects, grouped by app (e.g.
  `feat(wiki): ...`, `refactor(vani): ...`, `docs: ...`).
- Do **not** commit credentials, tokens, or machine-specific secrets. Keep local
  config in gitignored `.env` files and provide safe `.env.example` templates.
- End commit messages with:
  `Co-Authored-By: Claude Code <noreply@anthropic.com>`
- End pull-request descriptions with:
  `🤖 Generated with [Claude Code](https://claude.com/claude-code)`

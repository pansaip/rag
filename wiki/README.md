# Wiki — LLM Wiki

Independent document-chat application using the **LLM Wiki** approach.
Upload PDF papers, ask questions in Thai or English, and review the retrieved
passages with page-level citations.

Where the other two workspaces retrieve over *flat* evidence (Vanilla RAG's
dense vectors, Hybrid RAG's vector + knowledge graph fused with RRF), the LLM
Wiki builds a **structured, interlinked wiki** of each document and retrieves by
*navigating* it.

## How the LLM Wiki strategy works

1. **Build** (`build.py`) — on upload, each indexed chunk becomes a titled wiki
   *page*; pages that mention the same salient terms are *interlinked*. The wiki
   is built deterministically (no model), so it is reproducible and fully testable.
2. **Synthesize articles** (`article_synthesis.py`) — the per-chunk pages are
   grouped by the salient terms that recur across them into the document's
   *concepts*, and the LLM writes one encyclopedic **Markdown article per concept**
   (plus a document **overview**) that synthesizes the concept's findings,
   methodology, and related claims across its source pages, citing them with
   `[S1]`-style markers. Articles are interlinked by shared sources and terms
   (each with backlinks), forming a **semantic knowledge graph**. Synthesis is
   lazy — the articles are written the first time the document's wiki is opened,
   then cached — so uploads stay fast. If no LLM is configured (or a call fails),
   a deterministic fallback still assembles a citable article, so the wiki is
   always populated and fully testable offline.
3. **Navigate** (`navigation.py`) — a question is scored against the selected
   document's pages, weighting **page-title matches** most heavily (a title is the
   strongest signal of what a page is about), then salient terms, then body text.
   Scoring is multilingual via `tokens.py`: Latin text matches by word, Thai text
   by 4-character n-grams (Thai has no whitespace word boundaries), so Thai and
   bilingual questions rank relevant pages with real scores instead of page order.
4. **Augment** (`pipeline.py`) — the wiki-navigated pages lead the evidence;
   dense vector search fills in any relevant chunk the navigation did not surface.
5. **Answer** (`qa.py`) — the selected passages are sent to the LLM, which returns
   a grounded answer with `[S1]`-style source markers that map back to citations.

The **Built wiki** UI (the "Wiki" button) opens the synthesized articles: a
searchable article directory, the selected article rendered as Markdown with
clickable PDF citations, "See also" internal links, and backlinks — plus a **Graph**
tab that draws the articles as a force-directed semantic graph (one node per
article, edges = "see also" links).

## Structure

- `server.py` — FastAPI app: document upload, deduplication, listing, deletion,
  PDF viewing, `POST /search`, and `POST /chat` (default port `8000`).
- `ingestion.py` — PDF text extraction and chunking with source metadata.
- `vector/store.py` — isolated Qdrant dense index and retrieval (`wiki_documents`).
- `build.py`, `navigation.py`, `store.py` — the LLM Wiki model (build, navigate,
  persist pages **and** the synthesized articles).
- `article_synthesis.py` — turns the chunk pages into interlinked, cited Markdown
  articles (one per important concept + an overview), with a deterministic
  offline fallback.
- `llm_client.py` — shared OpenAI-compatible client + provider-error mapping, used
  by both `qa.py` and `article_synthesis.py`.
- `tokens.py` — shared multilingual tokenization (Latin words + Thai n-grams) used
  by both `build.py` and `navigation.py`.
- `pipeline.py` — coordinates wiki navigation with vector augmentation.
- `qa.py` — grounded answer generation with citation canonicalization.
- `schemas.py` — API request/response models.
- `app/` & `lib/` — Next.js document-chat UI with a continuous PDF reader, inline
  citation markers, the **Built wiki** reader (searchable article directory,
  rendered Markdown, clickable citations, internal links + backlinks), and a
  semantic article **graph**.
- `tests/` — backend suite (wiki build/navigation/store, pipeline, grounded QA,
  FastAPI endpoints) plus frontend logic tests.

## Configuration

Copy `.env.example` to `.env` in `wiki/` and set:

- `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL` — OpenAI-compatible endpoint used to
  generate grounded answers. The default is **Qwen 3.8** (multilingual, Thai-capable)
  at `https://tokenmind.pathumma.in.th/v1` with model `ptm-qwen-3.8-27b-vv`; the system
  instruction answers in Thai by default. Keep the key in the backend `.env`; never a
  `NEXT_PUBLIC_` var. Sampling is tunable via `LLM_TEMPERATURE` (default `0.7`) and
  `LLM_MAX_OUTPUT_TOKENS` (default `4096`). The default model is a *reasoning* model
  whose internal thinking shares that budget with the final answer, so a low value
  (e.g. `1024`) makes answers come back empty; keep it at `4096` or higher.
- `EMBEDDING_*` — embeddings run through a remote OpenAI-compatible embeddings
  service (no local model); set the base URL / key / model / dimensions
  (the provided `.env` uses `vllm-BAAI/bge-m3`, 1024-dim).
- `WIKI_DATA_DIR` — optional override for the local data directory (SQLite wiki, Qdrant,
  PDFs, and observability traces).
- `WIKI_ENABLE_OBSERVABILITY` — set to `1` to enable local JSONL chat traces (see below).
- `NEXT_PUBLIC_API_BASE_URL` — backend URL for the frontend (default `http://127.0.0.1:8000`).

## Running the application

### 1. Backend (FastAPI)

```powershell
Set-Location .\wiki
python -m venv .venv
& .venv\Scripts\python.exe -m pip install -r requirements.txt
Set-Location ..
.\wiki\.venv\Scripts\python.exe -m uvicorn wiki.server:app --port 8000 --reload
```

The backend runs at `http://127.0.0.1:8000` (docs at `/docs`). It must be started
from the **repository root** so the `wiki` package resolves.

### 2. Frontend (Next.js)

```powershell
Set-Location .\wiki
npm.cmd install
$env:NEXT_PUBLIC_API_BASE_URL = "http://127.0.0.1:8000"
npm.cmd run dev
```

The frontend runs at `http://localhost:3000`.

## LLMOps

The workspace includes privacy-conscious LLMOps tooling: local request
traces (on by default, opt out with `WIKI_ENABLE_OBSERVABILITY=0`), an offline trace summarizer, and an offline RAG
evaluator — plus a read-only retrieval collector that samples a running API.
See **[OBSERVABILITY.md](OBSERVABILITY.md)** for enable/disable steps, the
`summarize_observability` / `evaluator` / `collect_retrieval` commands, and the
interpretation limits.

- `observability.py` — JSONL chat traces (metadata only; no user/document content).
- `evaluation/evaluator.py` — offline retrieval/citation/answerability metrics.
- `evaluation/summarize_observability.py` — aggregate latency/outcome/token reports.
- `evaluation/collect_retrieval.py` — read-only `/search` trace collector (no LLM).
- `evaluation/example_dataset.json`, `evaluation/example_trace.json` — illustrative
  (non-ground-truth) inputs for the evaluator.
- `evaluation/fixture/sea_lex_paper.pdf` + `make_fixture.py` — a self-authored Thai
  fixture (one topic per page), regenerated deterministically.
- `evaluation/thai_dataset.json` — the **real** golden set (page-labelled,
  `illustrative: false`) over the fixture, keyed by `document_fixture`.
- `evaluation/run_baseline.py` — boots the real API in-process and collects a
  reproducible baseline (real embeddings, no LLM/chat, no Qdrant client).
  Committed baseline in `evaluation/real_retrieval_baseline/`
  (`page_hit_rate_at_k = 1.000`, wiki path on top).

## Running tests

### Backend

```powershell
# From the repository root (imports the `wiki` package):
.\wiki\.venv\Scripts\python.exe -m unittest discover -s wiki/tests -p "test_*.py"
```

### Frontend

```powershell
Set-Location .\wiki
npm test
```

# LLM Wiki — LLMOps

The LLM Wiki workspace ships with the same privacy-conscious LLMOps tooling as
the other workspaces: local request traces (on by default, opt-out), an offline
trace summarizer, and an offline RAG evaluator. Nothing here phones home, and the trace files
contain **operational metadata only** — never questions, answers, passages,
prompts, filenames, document IDs, credentials, or exception messages.

## 1. Request traces (on by default)

Request-level JSONL traces are **on by default**, recording operational
metadata only. Disable them in the shell that starts the API with:

```powershell
$env:WIKI_ENABLE_OBSERVABILITY = "0"
.\wiki\.venv\Scripts\python.exe -m uvicorn wiki.server:app --port 8000 --reload
```

Only the exact value `0` disables writes; any other value (or none) traces. The
trace file is `wiki/data/observability/chat_traces.jsonl` (or under
`WIKI_DATA_DIR` when that is set). The file is append-only with no automatic
rotation or retention; review and remove old traces per your data-retention needs.

Each line is a single request record with these fields:

- `timestamp_utc`, `request_id` — trace timestamp and random per-request ID.
- `session_id` — the client-minted session ID (one per browser tab / page load)
  used to group a conversation's requests; `anonymous` when the request had no
  valid ID.
- `overall_duration_ms`, `retrieval_duration_ms`, `llm_duration_ms` — measured
  durations; `null` when that operation did not run.
- `retrieval_path` — `wiki`, `wiki_plus_vector`, `vector`, or `none`.
- `retrieved_chunk_count`, `citations_returned` — counts only.
- `used_fallback`, `fallback_reason`, `outcome` — classification without
  exception details.
- `model` — configured model ID if it matches a conservative safe-character
  allowlist; otherwise `null`.
- `prompt_tokens`, `completion_tokens`, `total_tokens` — provider-reported
  values only; absent values are `null`. The total is never calculated locally.

Token labels map the Responses API `input_tokens`/`output_tokens` to
prompt/completion.

Tracing is best-effort: a process-local lock prevents interleaving among request
threads in one API process, but it does not coordinate multiple worker processes.
Run one local API process for this sink.

## 2. Offline trace summary

Summarize the trace file into aggregate reports without contacting the API, the
LLM, or Qdrant. By default it reads `wiki/data/observability/chat_traces.jsonl`
and writes `summary.json` and `summary.md` beside it:

```powershell
.\wiki\.venv\Scripts\python.exe -m wiki.evaluation.summarize_observability
```

To choose paths explicitly:

```powershell
.\wiki\.venv\Scripts\python.exe -m wiki.evaluation.summarize_observability `
  --input wiki\data\observability\chat_traces.jsonl `
  --json-out wiki\data\observability\summary.json `
  --markdown-out wiki\data\observability\summary.md
```

The report contains aggregates only (outcome counts, retrieval-path counts,
latency distributions, fallback/citation-presence rates, token usage) and omits
model names, request IDs, and all request/document content. The tool refuses to
use the input trace as an output path, counts malformed lines, and reports
`null` rates for empty denominators.

The report also includes a **Sessions** section: requests are grouped by
`session_id` (one per browser tab / page load), with per-session request count,
outcome split, first/last request time, and total tokens, so a whole
conversation's behavior can be reviewed at a glance. The table is bounded to the
ten most recently active sessions; the full count is always reported.

**Interpretation limits:** citation presence is not citation validity or
faithfulness, and a successful request does not establish answer correctness.

## 3. Offline RAG evaluation

The evaluator scores a labeled dataset against a recorded retrieval trace,
offline and dependency-free (no LLM call, no Qdrant client). It reports
retrieval hit rate, chunk recall, page hit rate, supporting-page accuracy,
citation-ID validity, answerability accuracy, and response latency, plus
explicit sample counts and limitations.

An illustrative dataset and matching trace are provided under
`wiki/evaluation/` (clearly labeled **illustrative** — not ground truth). To run
the evaluator on them:

```powershell
.\wiki\.venv\Scripts\python.exe -m wiki.evaluation.evaluator `
  --dataset wiki\evaluation\example_dataset.json `
  --trace wiki\evaluation\example_trace.json `
  --json-out wiki\data\eval\report.json `
  --markdown-out wiki\data\eval\report.md
```

### The real Thai golden set and committed baseline

`wiki/evaluation/` ships a reproducible, human-verifiable **real** golden set
(`illustrative: false`) over a self-authored 6-page Thai fixture PDF
(`evaluation/fixture/sea_lex_paper.pdf`, one topic per page so each label maps
1:1 to a page). The cases in `evaluation/thai_dataset.json` are keyed by
`document_fixture` (no UUID in the labels), and a committed baseline
(`evaluation/real_retrieval_baseline/`) records the measured retrieval:
`page_hit_rate_at_k = 1.000 (7/7)`, with the **wiki** path on top.

To regenerate the baseline (needs the embeddings endpoint for the vector half of
`/search`; no LLM/chat, no Qdrant client) from the repository root:

```powershell
.\wiki\.venv\Scripts\python.exe -m wiki.evaluation.run_baseline
.\wiki\.venv\Scripts\python.exe -m wiki.evaluation.evaluator `
  --dataset wiki\evaluation\thai_dataset.json `
  --trace wiki\evaluation\real_retrieval_baseline\retrieval_trace.json `
  --json-out wiki\data\eval\report.json --markdown-out wiki\data\eval\report.md
```

`POST /search` returns `retrieval_path` per result (`wiki` vs `vector`), and the
collector records the real per-result path rather than a single hard-coded one.

### Collecting a trace for an arbitrary uploaded document

While the local API is running, `collect_retrieval.py` queries only
`GET /health` and `POST /search` (read-only, no `/chat`, no LLM, no local
Qdrant client) and discards passage text, keeping only page/chunk/rank/score and
the retrieval path:

```powershell
.\wiki\.venv\Scripts\python.exe -m wiki.evaluation.collect_retrieval `
  --dataset wiki\evaluation\example_dataset.json `
  --document-id <uploaded-document-uuid> `
  --base-url http://127.0.0.1:8000 `
  --output-dir wiki\data\eval\baseline
```

## 4. Running the LLMOps tests

The tracing, summarizer, and evaluator each have unit tests (no network):

```powershell
# From the repository root:
.\wiki\.venv\Scripts\python.exe -m unittest discover -s wiki/tests -p "test_*.py"
```

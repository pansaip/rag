# RAG Workspaces — Improvement Plan

Working improvement plan for the three document-chat workspaces
(`vani/` Vanilla RAG, `hybrid/` Hybrid RAG, `wiki/` LLM Wiki). Items are
prioritized by impact on the actual goal — a **Thai-first, citation-grounded**
document assistant — and each is tied to concrete code and a verifiable
acceptance criterion.

## Current state (verified, 2026-07-08)

- All three apps run end-to-end and are green: **vani 86 / hybrid 22 / wiki 73**
  backend tests and **24 / 24 / 11** frontend tests pass.
- The **wiki** strategy is genuinely distinct: deterministic interlinked titled
  pages (`build.py`) → title-weighted navigation (`navigation.py`) → dense-vector
  fusion (`pipeline.py`) → grounded `[S#]`-cited answers (`qa.py`), with opt-in
  LLMOps (`observability.py`, `evaluation/`).
- The wiki LLM is configured for **Qwen 3.8** (`ptm-qwen-3.8-27b-vv`) with a
  Thai-default system instruction. A real end-to-end Thai question returns a
  correct, cited Thai answer.
- LLMOps is offline and privacy-conscious: metadata-only JSONL traces, an
  offline evaluator + summarizer, and a read-only retrieval collector.
- Retrieval is now Thai-capable too (P0 below): the wiki shares one
  multilingual unit space (Latin words + Thai character n-grams) between
  build and navigation, so Thai questions rank relevant pages with real
  scores. Backend tests: **vani 86 / hybrid 22 / wiki 76**.
- The wiki is now measured on a **real Thai golden set** (P1 below): the
  offline evaluator reports `page_hit_rate_at_k = 1.000 (7/7)` on the
  committed baseline, with the wiki path on top.
- Multi-document retrieval is now order-independent: per-document rankings
  are fused with RRF when no `document_id` is pinned (P1 cross-document item).

---

## P0 — Fix the Thai tokenization gap in wiki navigation — ✅ DONE (2026-07-08)

**Resolution.** Added `wiki/tokens.py` (dependency-free, deterministic):
Thai text is represented by fixed-size (4-char) character n-grams per
Thai run, Latin text keeps word tokenization, and both share one unit
space for salient terms and navigation scoring. `build.py` and
`navigation.py` now import it (previously each kept its own Latin-only
regex). A Thai question now ranks its page first with a positive score
instead of falling back to document order; Thai pages gain salient terms
and interlinks. Verified: wiki-only navigation ranks the architecture
page first on a real upload, and a real Thai E2E against Qwen 3.8
returns a cited Thai answer. 13 new tests in `wiki/tests/test_thai_tokens.py`.

**Known limitation (carried to P2):** common Thai subword fragments
(e.g. the nominalizer `ความมั`) can produce weak cross-topic matches;
the semantic-linking item below addresses this.

<details><summary>Original analysis (pre-fix)</summary>

**Problem (empirically confirmed).** `wiki/build.py` and `wiki/navigation.py`
tokenize with `_WORD = re.compile(r"[A-Za-z][A-Za-z0-9'-]*")` — Latin words only.
Thai text has no word-boundary spaces and no Latin letters, so:

```
_tokens("สถาปัตยกรรม การสืบค้น ใช้กระบวนการจัดอันดับแบบสองขั้น") -> []
_salient_terms(<thai page>)        -> []
_question_terms("สถาปัตยกรรม ... ทำงานอย่างไร") -> []
_title_candidates(<all-thai heading>) -> []
```

Consequences for a Thai question:
1. `navigate_wiki` (`navigation.py:47`) finds **no question terms** and falls
   back to `pages[:top_k]` — i.e. "the first six pages in document order," with
   **no relevance ranking at all**.
2. `_salient_terms` in `build.py` is empty, so the **interlink graph is empty** —
   the thing that makes it a *wiki* is inactive.
3. Title-weighted ranking (the strategy's headline feature) never fires for Thai.

The vector path (`vector/store.py`, bge-m3) *does* understand Thai, which is why
the app still works — but it means the distinctive wiki path is silently
degraded to "vector search + a page-order tie-break," not "wiki navigation +
vector."

**Change.**
- Add a Thai-capable tokenizer shared by `build.py` and `navigation.py`
  (e.g. `pythainlp` word segmentation, or a `Thai` regex fallback for when the
  optional dep is absent). Keep Latin tokenization as one branch so bilingual
  content still works.
- Add a small Thai stop-word list alongside the English one.
- Make the two files import one tokenizer module rather than each defining
  `_WORD` / `_STOP_WORDS` independently (they currently duplicate it).

**Acceptance.** A test where a Thai question about a specific page ranks that
page first (not page order); and a Thai page gains non-empty `terms` and at
least one interlink to a related Thai page.

**Effort.** S–M. Highest-leverage single change for the stated goal.

</details>

---

## P1 — Make evaluation reflect reality (Thai golden set) — ✅ DONE (2026-07-08)

**Resolution.** Added a reproducible, **real** Thai golden set over a
self-authored fixture:

- `evaluation/fixture/sea_lex_paper.pdf` — a 6-page synthetic Thai "paper"
  (SEA-LEX benchmark), one topic per page, regenerated deterministically by
  `evaluation/fixture/make_fixture.py` (fixed font + creation date →
  byte-identical). Self-authored, so labels are verifiable and copyright-clean.
- `evaluation/thai_dataset.json` — 8 cases (`illustrative: false`): 7 page-
  labelled (5 Thai, 2 English) + 1 unanswerable, keyed by `document_fixture`
  so no UUID is needed in the labels.
- `evaluation/run_baseline.py` — boots the real local API in-process, uploads
  the fixture, and runs the read-only collector (real bge-m3 embeddings, **no
  LLM/chat, no Qdrant client**) → committed `evaluation/real_retrieval_baseline/`.
- `POST /search` now returns `retrieval_path` per result, and
  `collect_retrieval.py` records the real per-result path (wiki vs vector)
  instead of a hard-code — the collector also accepts `document_fixture`
  datasets.
- 6 offline guard tests (`tests/test_thai_golden_set.py`) pin the committed
  baseline in CI with no network/Qdrant.

**Measured result (committed baseline):** `page_hit_rate_at_k = 1.000 (7/7)`,
and the **wiki path is the top result for all 8 cases** — i.e. the distinctive
navigation, not the vector fallback, is surfacing the right pages.

**Known limitation:** the committed baseline's top-k is `top_k=10`; the
overview case surfaces the right page (p1) but not at rank 1 (p6 leads). A
tighter top-k or the cross-document/per-page-weighting item could move it.
The illustrative set is kept for quick offline runs.

---

## P1 — Cross-document ranking when no `document_id` is pinned — ✅ DONE (2026-07-08)

**Resolution.** `retrieve_wiki` now collects a *separate* per-document navigation
ranking and, when more than one document is considered, fuses them with
reciprocal-rank fusion (`_reciprocal_rank_fuse`, `RRF_K=60` — the same technique
`hybrid/fusion/rank.py` uses) instead of concatenating in `list_document_ids()`
order and truncating. A page ranked highly in two documents outranks a page ranked
highly in only one, so the global top is order-independent. For a single document
(fine-tuned or not) RRF is a no-op and the navigated page order is preserved.
Per-document navigation is capped at `MAX_PER_DOC_PAGES=12` so a long document
cannot dominate the global top.

**Acceptance (met).** A genuine regression test in `tests/test_pipeline.py`
(`CrossDocumentTest`): a strong page in the **second-listed** document plus two
weaker pages in the first-listed one — under the old concat-then-truncate logic the
first document's three pages fill the window and the second document's strong page
is dropped purely by list order; under RRF both strong pages make the top-2.
Also verified: a page relevant in both documents outranks a single-document page,
and single-document order is preserved. 3 new tests; suite **76** OK.

---

## P2 — Richer page linking + whole-word Thai matching (semantic, not just shared-fragment)

**Problem.** `build.py`/`tokens.py` interlink and score by shared salient terms
(Latin words + Thai 4-grams). Two known limits: (a) it misses links where pages
are related without sharing exact tokens (synonyms, "see also," causal
references); and (b) Thai character n-grams can match on a common *subword
fragment* across unrelated topics (e.g. the nominalizer `ความมั`), producing a
weak low-score hit that a whole-word match would not make.

**Change.** Layer a light semantic signal: embed page titles/summaries
(bge-m3 is already available) and add links for high-similarity page pairs,
keeping the deterministic term/fragment links as the backbone. For scoring,
prefer whole-word Thai segmentation (e.g. an optional `pythainlp` path with the
current n-gram fallback) so Thai matches behave like English word matches and
the subword artifact largely disappears.

**Acceptance.** Interlink density is higher on a real multi-page document;
navigation to a synonym-phrased question still lands on the right page; and the
`ความมั`-style cross-topic match from P0's known-limitation no longer fires.

**Effort.** M.

---

## P2 — Online-ish monitoring on top of offline LLMOps — ✅ DONE (2026-07-08)

**Resolution.** Added `evaluation/trend_report.py`: given one trace file or a
directory of `*.jsonl` traces, it buckets records by time and reports per-bucket
request volume, success/fallback/error split and error rate, retrieval-path mix,
p50/p95 overall latency, citations returned, and provider-reported token totals —
to JSON + sparkline-free markdown. Purely offline and dependency-free (no API,
LLM, or Qdrant); aggregates metadata only, never request/document content. Refuses
to overwrite its input. 8 tests in `tests/test_trend_report.py`.

```powershell
.\wiki\.venv\Scripts\python.exe -m wiki.evaluation.trend_report `
  --input wiki\data\observability --markdown-out wiki\data\observability\trend.md `
  --json-out wiki\data\observability\trend.json
```

---

## P2 — Frontend Thai typographic polish — ✅ DONE (2026-07-08)

**Resolution.** In `wiki/app/`: the answer box now sets `lang="th"` and
`spellCheck={false}` (screen-reader pronunciation + no Thai spellcheck underline)
and uses a `.answer-thai` class (`app/globals.css`) with a Thai-capable font stack
(Noto Sans Thai → Leelawadee UI → Tahoma → Sarabun) and `line-height: 1.9` so
stacked vowels/tone marks are not clipped. Cosmetic/UX; no retrieval impact.
(The other two frontends can get the same treatment if wanted.)

---

## Housekeeping — ✅ DONE (2026-07-08)

- **`AGENTS.md` rewritten** to reflect the three-workspace layout, the canonical
  per-app run/test commands (vani runs from inside `vani/`; hybrid/wiki from the
  repo root), the Qwen 3.8 config, LLMOps, and the commit/PR conventions.
- **`docs/` seeded** by this plan; future shared docs belong here.

---

## Suggested sequencing

1. ~~**P0 Thai tokenizer**~~ — ✅ done (2026-07-08).
2. ~~**P1 real Thai golden set**~~ — ✅ done (2026-07-08). The offline evaluator
   now measures the wiki on a real Thai fixture (page_hit_rate 1.0, wiki path on
   top), with the baseline committed and guarded by offline tests.
3. ~~**P1 cross-doc ranking**~~ — ✅ done (2026-07-08). Per-document rankings are
   fused with RRF when no `document_id` is pinned (order-independent), guarded by
   a regression test that fails under the old concat-then-truncate logic.
4. ~~**P2 offline trend report**~~ — ✅ done (2026-07-08) (`trend_report.py`).
5. ~~**P2 Thai frontend typography**~~ — ✅ done (2026-07-08) (answer box).
6. ~~**Housekeeping** (AGENTS.md, docs/)~~ — ✅ done (2026-07-08).

**Remaining (P2):** richer page linking + whole-word Thai matching (removes the
`ความมั` subword-fragment artifact).

**Not in scope (for now):** adding an LLM-in-the-loop re-ranker (cost/latency),
fine-tuning embeddings for Thai, or a hosted monitoring backend — all can be
revisited once P0/P1 are measured.

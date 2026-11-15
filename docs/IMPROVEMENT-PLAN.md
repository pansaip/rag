# RAG Workspaces — Improvement Plan

Working improvement plan for the three document-chat workspaces
(`vani/` Vanilla RAG, `hybrid/` Hybrid RAG, `wiki/` LLM Wiki). Items are
prioritized by impact on the actual goal — a **Thai-first, citation-grounded**
document assistant — and each is tied to concrete code and a verifiable
acceptance criterion.

## Current state (verified, 2026-07-08)

- All three apps run end-to-end and are green: **vani 86 / hybrid 22 / wiki 54**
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
  scores. Backend tests: **vani 86 / hybrid 22 / wiki 67**.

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

## P1 — Make evaluation reflect reality (Thai golden set)

**Problem.** `wiki/evaluation/example_dataset.json` is three **illustrative**
cases with a placeholder `document_id` and `illustrative: true`. There is no
real, human-verified Thai golden set, so the offline evaluator cannot measure
the system on actual content — and cannot have caught the P0 gap (a Thai
unanswerable/overview case would only "pass" retrieval by accident of page order).

**Change.**
- Add a small **real** Thai dataset (`evaluation/thai_dataset.json`) over an
  actual uploaded document, with human-verified `expected_support` pages and
  `label_status`. Keep the illustrative one for CI-only/offline use.
- Extend `collect_retrieval.py` to also capture the **wiki navigation** path
  (currently it only records `POST /search` vector results, so it cannot tell
  whether a hit came from the wiki or the vector path — see its
  `retrieval_path: "wiki_search_top10"` hard-code at `collect_retrieval.py:131`).

**Acceptance.** Running the evaluator on the real Thai set surfaces the P0
regression (retrieval hit rate drops / wrong page first) *before* the P0 fix
and improves *after*.

**Effort.** M (dataset authoring dominates).

---

## P1 — Cross-document ranking when no `document_id` is pinned

**Problem.** `pipeline.retrieve_wiki` (`pipeline.py:48`) loops over documents and
`extend`s their pages, then truncates with `ranked_pages[: top_k * 2]`. The wiki
`_score` from `navigate_wiki` is only meaningful *within* one document, so when
multiple documents are uploaded and the question is broad, the top-N is biased
toward whichever documents appear first in `list_document_ids()` order rather
than being ranked *across* documents by relevance.

**Change.** Compute a cross-document comparable score (e.g. normalize each doc's
page scores, or run vector+wiki jointly and RRF-fuse like `hybrid/fusion/rank.py`
already does) so the best pages win regardless of document order.

**Acceptance.** A test with two documents where the relevant page is in the
second-listed document still ranks it in the top results.

**Effort.** M.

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

## P2 — Online-ish monitoring on top of offline LLMOps

**Problem.** LLMOps is fully offline (traces, summarizer, evaluator, collector).
That's the right privacy posture, but there is no lightweight **dashboard or
periodic report** that turns the JSONL into a trend (outcome/error rate over
time, retrieval-path mix, p50/p95 latency, token spend per session).

**Change.** Add a `evaluation/trend_report.py` (or extend
`summarize_observability.py`) that, given a range of trace files or a time
window, emits a small trend table + sparkline-free markdown. No new services, no
network.

**Acceptance.** Running it over N days of traces shows latency and error-rate
trends; stays offline and content-free.

**Effort.** S.

---

## P2 — Frontend Thai typographic polish

**Problem.** The wiki (and other) frontends are functional but not tuned for
Thai display: no Thai-optimized font stack, no `line-height` adjustment for
stacked vowels, no explicit `lang="th"` on the answer region (affects spellcheck
and screen-reader pronunciation).

**Change.** In `wiki/app/` (and, if wanted, the other two): set a Thai-capable
font stack, bump line-height on the answer/citation blocks, add `lang="th"` to
the answer container, and turn off client-side spellcheck on the answer.

**Acceptance.** Thai answers render with correct stacking and no squashed
vowels; accessibility tree exposes the answer as Thai.

**Effort.** S. Cosmetic/UX, no retrieval impact.

---

## Housekeeping

- **`AGENTS.md` is stale.** It still says the repo "contains no application
  source, tests, or assets" and "no build system." Update it to reflect the
  three-workspace layout, the canonical run/test commands (from repo root for
  `hybrid.*`/`wiki.*`; from inside `vani/` for `api.*`), and the Qwen 3.8 config.
- **`docs/` was empty** — this plan seeds it. Future shared docs belong here.

---

## Suggested sequencing

1. ~~**P0 Thai tokenizer**~~ — ✅ done (2026-07-08).
2. **P1 real Thai golden set** — next: author it over a real document and run
   the offline evaluator; it is the first thing that will *measure* the P0 fix
   (and any Thai regression) instead of unit tests alone.
3. **P1 cross-doc ranking** — once the golden set exists, this is the next
   correctness win.
4. **P2** items in any order; P2 monitoring pairs well with the LLMOps already
   in place.
5. **Housekeeping** anytime.

**Not in scope (for now):** adding an LLM-in-the-loop re-ranker (cost/latency),
fine-tuning embeddings for Thai, or a hosted monitoring backend — all can be
revisited once P0/P1 are measured.

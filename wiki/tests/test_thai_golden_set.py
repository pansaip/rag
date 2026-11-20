"""Offline guard for the LLM Wiki real Thai golden set (P1).

Runs the evaluator on the committed dataset + committed real baseline trace,
so the repo pins the retrieval quality it was actually measured at. No network,
no Qdrant, no LLM.
"""

import unittest
from pathlib import Path

from wiki.evaluation.evaluator import (
    evaluate,
    load_dataset,
    load_trace,
    render_markdown,
)

EVAL = Path(__file__).resolve().parents[1] / "evaluation"
DATASET = EVAL / "thai_dataset.json"
FIXTURE = EVAL / "fixture" / "sea_lex_paper.pdf"
TRACE = EVAL / "real_retrieval_baseline" / "retrieval_trace.json"


class ThaiGoldenSetTests(unittest.TestCase):
    def setUp(self):
        self.dataset = load_dataset(DATASET)
        self.case_ids = {case["case_id"] for case in self.dataset["cases"]}
        self.trace = load_trace(TRACE, self.case_ids)

    def test_dataset_is_real_not_illustrative(self):
        self.assertFalse(self.dataset["illustrative"])
        self.assertEqual(len(self.dataset["cases"]), 8)
        self.assertEqual({case["language"] for case in self.dataset["cases"]}, {"th", "en"})
        self.assertTrue(all(case.get("document_fixture") for case in self.dataset["cases"]))
        self.assertTrue(all("document_id" not in case for case in self.dataset["cases"]))

    def test_fixture_exists_and_has_one_chunk_per_page(self):
        self.assertTrue(FIXTURE.is_file(), "committed fixture PDF must be present")
        from wiki.ingestion import extract_and_chunk_pdf

        page_count, chunks = extract_and_chunk_pdf(FIXTURE.read_bytes(), "fixture", "fixture.pdf")
        self.assertEqual(page_count, 6)
        # Labels rely on page N being exactly one chunk.
        from collections import Counter

        per_page = Counter(c["metadata"]["page_number"] for c in chunks)
        self.assertEqual(per_page, {p: 1 for p in range(1, 7)})

    def test_committed_baseline_reaches_page_hit_rate_one(self):
        report = evaluate(self.dataset, self.trace, k=5)
        metric = report["metrics"]["page_hit_rate_at_k"]
        self.assertEqual(metric["denominator"], 7)  # all answerable cases are page-labelled
        self.assertEqual(metric["value"], 1.0)
        self.assertEqual(report["illustrative_labels"], False)
        self.assertEqual(report["sample_counts"]["missing_trace_cases"], 0)

    def test_unanswerable_case_has_no_supporting_page_label(self):
        case = next(c for c in self.dataset["cases"] if c["case_id"] == "sea-lex-authors-unanswerable-th")
        self.assertFalse(case["answerable"])
        self.assertIsNone(case["expected_support"])
        # The evaluator must not count it toward page metrics: page-labelled
        # cases are exactly the ones that actually carry page labels.
        report = evaluate(self.dataset, self.trace, k=5)
        self.assertEqual(
            report["sample_counts"]["page_relevance_labelled_cases"],
            sum(1 for c in self.dataset["cases"] if (c.get("expected_support") or {}).get("pages")),
        )

    def test_trace_records_distinct_retrieval_paths(self):
        # The trace must carry per-result retrieval_path so wiki vs vector can
        # be distinguished (the point of the /search enhancement).
        paths = {r.get("retrieval_path") for entry in self.trace.values() for r in entry["retrieval"]}
        self.assertTrue(paths)
        self.assertTrue(paths.issubset({"wiki", "vector"}))

    def test_markdown_renders(self):
        report = evaluate(self.dataset, self.trace, k=5)
        markdown = render_markdown(report)
        self.assertIn("page_hit_rate_at_k", markdown)
        self.assertIn("Illustrative labels: **no**", markdown)


if __name__ == "__main__":
    unittest.main()

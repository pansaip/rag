"""Offline tests for the LLM Wiki chat observability trend report."""

import json
import tempfile
import unittest
from pathlib import Path

from wiki.evaluation import trend_report as trend


def _record(ts: str, *, outcome="success", path="wiki", overall=100.0, llm=40.0,
            citations=1, total=None, error=False) -> dict:
    return {
        "timestamp_utc": ts,
        "request_id": "r",
        "overall_duration_ms": overall,
        "retrieval_duration_ms": 10.0,
        "llm_duration_ms": llm,
        "retrieval_path": path,
        "retrieved_chunk_count": 1,
        "citations_returned": citations,
        "used_fallback": outcome == "fallback",
        "fallback_reason": "empty_retrieval" if outcome == "fallback" else None,
        "outcome": "error" if error else outcome,
        "model": "ptm-qwen-3.8",
        "prompt_tokens": 5,
        "completion_tokens": 3,
        "total_tokens": total,
    }


class TrendReportTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _write_trace(self, records, name="traces.jsonl"):
        path = self.tmp / name
        path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
        return path

    def test_empty_input_yields_zero_buckets(self):
        report = trend.summarize([], bucket_seconds=86400)
        self.assertEqual(report["trace_records"], 0)
        self.assertEqual(report["buckets"], [])
        self.assertIsNone(report["overall"]["error_rate"])

    def test_buckets_and_error_rate(self):
        records = [
            _record("2026-01-01T00:00:00Z", outcome="success", llm=100.0),
            _record("2026-01-01T00:00:10Z", outcome="error", error=True, llm=200.0),
            _record("2026-01-01T00:00:20Z", outcome="fallback"),
        ]
        report = trend.summarize(records, bucket_seconds=86400)
        self.assertEqual(report["trace_records"], 3)
        self.assertEqual(len(report["buckets"]), 1)
        bucket = report["buckets"][0]
        self.assertEqual(bucket["requests"], 3)
        self.assertEqual(bucket["success"], 1)
        self.assertEqual(bucket["error"], 1)
        self.assertEqual(bucket["fallback"], 1)
        self.assertAlmostEqual(bucket["error_rate"], 1 / 3)
        # p50 of overall [100,100,100] is 100.
        self.assertAlmostEqual(bucket["overall_ms_p50"], 100.0)

    def test_multiple_buckets_sorted_ascending(self):
        records = [
            _record("2026-01-01T00:00:00Z"),
            _record("2026-01-03T05:00:00Z"),
            _record("2026-01-02T05:00:00Z"),
        ]
        report = trend.summarize(records, bucket_seconds=86400)
        self.assertEqual(len(report["buckets"]), 3)
        keys = [b["bucket"] for b in report["buckets"]]
        self.assertEqual(keys, sorted(keys))

    def test_retrieval_path_mix(self):
        records = [
            _record("2026-01-01T00:00:00Z", path="wiki"),
            _record("2026-01-01T00:00:10Z", path="wiki_plus_vector"),
            _record("2026-01-01T00:00:20Z", path="vector"),
        ]
        report = trend.summarize(records, bucket_seconds=86400)
        self.assertEqual(report["buckets"][0]["retrieval_paths"]["wiki"], 1)
        self.assertEqual(report["buckets"][0]["retrieval_paths"]["wiki_plus_vector"], 1)
        self.assertEqual(report["buckets"][0]["retrieval_paths"]["vector"], 1)

    def test_malformed_lines_are_skipped_not_fatal(self):
        path = self.tmp / "mixed.jsonl"
        good = json.dumps(_record("2026-01-01T00:00:00Z"))
        path.write_text(good + "\nnot-json\n" + json.dumps({"bad": "no-ts"}) + "\n", encoding="utf-8")
        records = list(trend._iter_records(path))
        self.assertEqual(len(records), 2)  # both lines parse as objects
        report = trend.summarize(records, bucket_seconds=86400)
        self.assertEqual(report["trace_records"], 1)
        self.assertEqual(report["malformed_records"], 1)

    def test_directory_input_reads_all_jsonl(self):
        (self.tmp / "sub").mkdir()
        self._write_trace([_record("2026-01-01T00:00:00Z")], "a.jsonl")
        self._write_trace([_record("2026-01-01T00:00:10Z")], "sub/b.jsonl")
        records = list(trend._iter_records(self.tmp))
        self.assertEqual(len(records), 2)

    def test_markdown_renders_with_no_crash(self):
        report = trend.summarize(
            [_record("2026-01-01T00:00:00Z"), _record("2026-01-01T00:00:10Z", outcome="error", error=True)],
            bucket_seconds=86400,
        )
        markdown = trend.render_markdown(report)
        self.assertIn("LLM Wiki chat observability trend", markdown)
        self.assertIn("Error", markdown)
        self.assertIn("Retrieval-path mix", markdown)

    def test_cli_writes_reports_and_refuses_overwrite(self):
        trace = self._write_trace([_record("2026-01-01T00:00:00Z")])
        j_out = self.tmp / "out.json"
        m_out = self.tmp / "out.md"
        # Drive main() via argv.
        import sys

        argv = ["trend_report", "--input", str(trace), "--json-out", str(j_out),
                "--markdown-out", str(m_out), "--bucket-hours", "24"]
        old = sys.argv
        sys.argv = argv
        try:
            code = trend.main()
        finally:
            sys.argv = old
        self.assertEqual(code, 0)
        self.assertTrue(j_out.is_file())
        self.assertTrue(m_out.is_file())
        # Refuses to write a report onto the input trace file.
        sys.argv = ["trend_report", "--input", str(trace), "--json-out", str(trace),
                    "--markdown-out", str(m_out)]
        try:
            code = trend.main()
        finally:
            sys.argv = old
        self.assertEqual(code, 2)

    def test_cli_missing_input_is_a_clean_error(self):
        import sys

        sys.argv = ["trend_report", "--input", str(self.tmp / "nope.jsonl"),
                    "--json-out", str(self.tmp / "x.json"), "--markdown-out", str(self.tmp / "x.md")]
        old = sys.argv
        try:
            code = trend.main()
        finally:
            sys.argv = old
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()

"""Offline trend report for LLM Wiki chat observability traces.

Takes one or more JSONL chat-trace files (or a directory of them) and produces a
trend over time: request volume, outcome mix, error rate, retrieval-path mix,
latency percentiles, and token usage per bucket. Purely offline and dependency-
free — it reads the already-written metadata-only traces and never contacts the
API, the LLM, or Qdrant. The output contains aggregates only (no request IDs,
model names, or any request/document content).

Run from the repository root:

    .\\wiki\\.venv\\Scripts\\python.exe -m wiki.evaluation.trend_report `
      --input wiki\\data\\observability\\chat_traces.jsonl `
      --markdown-out wiki\\data\\observability\\trend.md `
      --json-out wiki\\data\\observability\\trend.json

If ``--input`` is a directory, every ``*.jsonl`` file in it (recursively) is
read. With no ``--input``, the default trace path is used if it exists.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

DEFAULT_INPUT = Path(__file__).resolve().parents[1] / "data" / "observability" / "chat_traces.jsonl"
OUTCOMES = ("success", "fallback", "error")
RETRIEVAL_PATHS = ("wiki", "wiki_plus_vector", "vector", "none")


def _parse_ts(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


def _iter_records(input_path: Path) -> Iterable[dict[str, Any]]:
    if input_path.is_dir():
        files = sorted(input_path.rglob("*.jsonl"))
    else:
        files = [input_path]
    for path in files:
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(record, dict):
                    yield record


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lower = int(math.floor(rank))
    upper = int(math.ceil(rank))
    if lower == upper:
        return ordered[lower]
    weight = rank - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _bucket_key(ts: datetime, bucket_seconds: int) -> str:
    epoch = ts.timestamp()
    bucket = int(epoch // bucket_seconds) * bucket_seconds
    return datetime.fromtimestamp(bucket, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def summarize(records: list[dict[str, Any]], *, bucket_seconds: int) -> dict[str, Any]:
    """Aggregate trace records into per-time-bucket trends (metadata only)."""
    buckets: dict[str, dict[str, Any]] = {}
    malformed = 0
    total = 0
    for record in records:
        ts = _parse_ts(record.get("timestamp_utc"))
        if ts is None:
            malformed += 1
            continue
        total += 1
        key = _bucket_key(ts, bucket_seconds)
        bucket = buckets.setdefault(key, {
            "requests": 0, "outcomes": {o: 0 for o in OUTCOMES},
            "retrieval_paths": {p: 0 for p in RETRIEVAL_PATHS},
            "overall_ms": [], "retrieval_ms": [], "llm_ms": [],
            "citations_returned": 0, "retrieved_chunks": 0,
            "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
            "token_samples": 0, "sessions": set(),
        })
        bucket["requests"] += 1
        session_id = record.get("session_id")
        if isinstance(session_id, str) and session_id:
            bucket["sessions"].add(session_id)
        outcome = str(record.get("outcome"))
        if outcome in bucket["outcomes"]:
            bucket["outcomes"][outcome] += 1
        path = str(record.get("retrieval_path"))
        if path in bucket["retrieval_paths"]:
            bucket["retrieval_paths"][path] += 1
        for source, sink in (("overall_duration_ms", "overall_ms"),
                             ("retrieval_duration_ms", "retrieval_ms"),
                             ("llm_duration_ms", "llm_ms")):
            value = record.get(source)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
                bucket[sink].append(float(value))
        citations = record.get("citations_returned")
        if isinstance(citations, int) and not isinstance(citations, bool):
            bucket["citations_returned"] += max(0, citations)
        chunks = record.get("retrieved_chunk_count")
        if isinstance(chunks, int) and not isinstance(chunks, bool):
            bucket["retrieved_chunks"] += max(0, chunks)
        if isinstance(record.get("total_tokens"), int) and not isinstance(record.get("total_tokens"), bool):
            bucket["total_tokens"] += record["total_tokens"]
            bucket["token_samples"] += 1
        for source in ("prompt_tokens", "completion_tokens"):
            value = record.get(source)
            if isinstance(value, int) and not isinstance(value, bool):
                bucket[source] += value

    rows: list[dict[str, Any]] = []
    for key in sorted(buckets):
        bucket = buckets[key]
        requests = bucket["requests"]
        errors = bucket["outcomes"]["error"]
        fallbacks = bucket["outcomes"]["fallback"]
        successes = bucket["outcomes"]["success"]
        rows.append({
            "bucket": key,
            "requests": requests,
            "sessions": len(bucket["sessions"]),
            "success": successes,
            "fallback": fallbacks,
            "error": errors,
            "error_rate": (errors / requests) if requests else None,
            "fallback_rate": (fallbacks / requests) if requests else None,
            "retrieval_paths": {p: bucket["retrieval_paths"][p] for p in RETRIEVAL_PATHS},
            "overall_ms_p50": _percentile(bucket["overall_ms"], 50),
            "overall_ms_p95": _percentile(bucket["overall_ms"], 95),
            "llm_ms_p50": _percentile(bucket["llm_ms"], 50),
            "citations_returned": bucket["citations_returned"],
            "total_tokens": bucket["total_tokens"] if bucket["token_samples"] else None,
            "token_sample_count": bucket["token_samples"],
        })

    all_overall: list[float] = []
    error_total = 0
    all_sessions: set[str] = set()
    for record in records:
        value = record.get("overall_duration_ms")
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            all_overall.append(float(value))
        if record.get("outcome") == "error":
            error_total += 1
        session_id = record.get("session_id")
        if isinstance(session_id, str) and session_id:
            all_sessions.add(session_id)
    overall = {
        "requests": total,
        "sessions": len(all_sessions),
        "error_rate": (error_total / total) if total else None,
        "overall_ms_p50": _percentile(all_overall, 50),
        "overall_ms_p95": _percentile(all_overall, 95),
    }
    return {
        "report_version": 1,
        "bucket_seconds": bucket_seconds,
        "trace_records": total,
        "malformed_records": malformed,
        "overall": overall,
        "buckets": rows,
        "limitations": [
            "Aggregates metadata-only traces; it never reads request or document content.",
            "Latency percentiles are computed only over buckets with enough samples to be meaningful.",
            "Token totals are provider-reported values only; absent values are excluded, not assumed zero.",
        ],
    }


def render_markdown(report: dict[str, Any]) -> str:
    overall = report["overall"]
    err = "n/a" if overall["error_rate"] is None else f"{overall['error_rate'] * 100:.1f}%"
    lines = [
        "# LLM Wiki chat observability trend",
        "",
        f"- Bucket: **{report['bucket_seconds']}s**",
        f"- Trace records: **{report['trace_records']}** (malformed: {report['malformed_records']})",
        f"- Distinct sessions: **{report['overall']['sessions']}** (client-minted session IDs)",
        f"- Overall error rate: **{err}**",
    ]
    lines.extend(["", "| Bucket | Requests | Sessions | Success | Fallback | Error | Error% | P50 ms | P95 ms | Citations | Tokens |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for row in report["buckets"]:
        def cell(value: Any, fmt: str = "{}") -> str:
            return "n/a" if value is None else fmt.format(value)
        lines.append(
            f"| {row['bucket']} | {row['requests']} | {row['sessions']} | {row['success']} | {row['fallback']} | "
            f"{row['error']} | {cell(row['error_rate'], '{:.1%}')} | "
            f"{cell(row['overall_ms_p50'], '{:.0f}')} | {cell(row['overall_ms_p95'], '{:.0f}')} | "
            f"{row['citations_returned']} | {cell(row['total_tokens'], '{:d}')} |"
        )
    if not report["buckets"]:
        lines.append("| (no trace data) | | | | | | | | | | |")
    lines.extend(["", "## Retrieval-path mix (all buckets)", ""])
    mix = {p: 0 for p in RETRIEVAL_PATHS}
    for row in report["buckets"]:
        for path, count in row["retrieval_paths"].items():
            mix[path] += count
    for path in RETRIEVAL_PATHS:
        lines.append(f"- `{path}`: {mix[path]}")
    lines.extend(["", "## Limitations", ""])
    lines.extend(f"- {limitation}" for limitation in report["limitations"])
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=None,
                        help="A JSONL trace file or a directory of them (default: the wiki data trace).")
    parser.add_argument("--bucket-hours", type=float, default=24.0, help="Bucket size in hours (default 24).")
    parser.add_argument("--json-out", type=Path, required=True)
    parser.add_argument("--markdown-out", type=Path, required=True)
    args = parser.parse_args()

    input_path = args.input or DEFAULT_INPUT
    if not input_path.exists():
        print(f"No trace data at {input_path}. Enable WIKI_ENABLE_OBSERVABILITY and generate chat requests first.", file=sys.stderr)
        return 2
    if input_path.is_file() and (args.json_out.resolve() == input_path.resolve() or args.markdown_out.resolve() == input_path.resolve()):
        print("Refusing to overwrite the input trace file.", file=sys.stderr)
        return 2

    records = list(_iter_records(input_path))
    bucket_seconds = max(1, int(round(args.bucket_hours * 3600)))
    report = summarize(records, bucket_seconds=bucket_seconds)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.markdown_out.write_text(render_markdown(report), encoding="utf-8")
    print(f"Wrote trend report: {args.json_out} and {args.markdown_out}")
    print(f"Trace records: {report['trace_records']} across {len(report['buckets'])} bucket(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

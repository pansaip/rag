"""Collect read-only retrieval traces from an already-running local LLM Wiki API.

The collector only queries ``GET /health`` and ``POST /search``. It never invokes
``/chat``, makes no LLM request, and creates no local Qdrant client. Retrieved
passage *text* is discarded; only location metadata (page, chunk, rank, score)
and a non-empty flag are kept, so the collected trace is safe to inspect.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

try:
    from .evaluator import evaluate, load_dataset, render_markdown
except (ImportError, ValueError):
    from evaluator import evaluate, load_dataset, render_markdown

VECTOR_TOP_K = 10
REQUEST_TIMEOUT_SECONDS = 15


class CollectionError(ValueError):
    """Sanitized local collection failure; never includes response bodies."""

    def __init__(self, error_type: str, http_status: int | None = None) -> None:
        super().__init__(error_type)
        self.error_type = error_type
        self.http_status = http_status


def _validate_local_base_url(base_url: str) -> str:
    parsed = urlsplit(base_url)
    if (
        parsed.scheme != "http"
        or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise CollectionError("non_local_base_url")
    return base_url.rstrip("/")


def _request_json(
    base_url: str,
    path: str,
    *,
    payload: dict[str, Any] | None = None,
    opener: Callable[..., Any] = urlopen,
) -> dict[str, Any]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    request = Request(
        base_url + path,
        data=data,
        headers={"Accept": "application/json", **({"Content-Type": "application/json"} if data is not None else {})},
        method="POST" if data is not None else "GET",
    )
    try:
        with opener(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            parsed = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        exc.close()
        raise CollectionError("http_error", exc.code) from None
    except (URLError, TimeoutError, OSError):
        raise CollectionError("connection_error") from None
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise CollectionError("invalid_json_response") from None
    if not isinstance(parsed, dict):
        raise CollectionError("invalid_response_shape")
    return parsed


def _valid_integer(value: Any, minimum: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def _safe_search_results(response: dict[str, Any], document_id: str) -> list[dict[str, Any]]:
    results = response.get("results")
    if not isinstance(results, list):
        raise CollectionError("invalid_search_results")
    safe: list[dict[str, Any]] = []
    for item in results[:VECTOR_TOP_K]:
        if not isinstance(item, dict):
            raise CollectionError("invalid_search_result")
        if item.get("document_id") != document_id:
            raise CollectionError("document_isolation_violation")
        if not _valid_integer(item.get("page_number"), 1) or not _valid_integer(item.get("chunk_index"), 0):
            raise CollectionError("invalid_search_location")
        if not isinstance(item.get("text"), str):
            raise CollectionError("invalid_search_text_field")
        record: dict[str, Any] = {
            "rank": len(safe) + 1,
            "document_id": document_id,
            "page_number": item["page_number"],
            "chunk_index": item["chunk_index"],
            "retrieval_path": str(item.get("retrieval_path", "wiki")),
            "_has_text": bool(item["text"].strip()),
        }
        score = item.get("score")
        if score is not None:
            if not isinstance(score, (int, float)) or isinstance(score, bool) or not math.isfinite(score):
                raise CollectionError("invalid_search_score")
            record["score"] = score
        safe.append(record)
    return safe


def _failure(case_id: str, error: CollectionError) -> dict[str, Any]:
    failure: dict[str, Any] = {"case_id": case_id, "error_type": error.error_type}
    if error.http_status is not None:
        failure["http_status"] = error.http_status
    return failure


def _result(case_id: str, document_id: str, retrieval: list[dict[str, Any]]) -> dict[str, Any]:
    safe_retrieval = []
    for item in retrieval:
        record = {
            key: item[key]
            for key in ("rank", "document_id", "page_number", "chunk_index", "score", "retrieval_path")
            if key in item
        }
        safe_retrieval.append(record)
    return {
        "case_id": case_id,
        "selected_document_id": document_id,
        "retrieval_path": "wiki_search_top10",
        "retrieval": safe_retrieval,
    }


def collect_baselines(
    dataset: dict[str, Any],
    *,
    base_url: str = "http://127.0.0.1:8000",
    document_id: str,
    opener: Callable[..., Any] = urlopen,
) -> dict[str, Any]:
    """Query only the running local API; never create a Qdrant client or invoke /chat."""
    local_url = _validate_local_base_url(base_url)
    try:
        health = _request_json(local_url, "/health", opener=opener)
    except CollectionError as exc:
        raise CollectionError(f"backend_unavailable:{exc.error_type}", exc.http_status) from None
    if health.get("status") != "ok":
        raise CollectionError("backend_health_not_ok")

    results: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for case in dataset["cases"]:
        case_id = case["case_id"]
        # document_fixture cases carry no dataset-level id; the runtime
        # --document-id is what we query, and _safe_search_results enforces
        # document isolation per result. Only enforce a mismatch when a case
        # actually pins a document_id.
        case_document_id = case.get("document_id")
        if case_document_id is not None and case_document_id != document_id:
            failures.append(_failure(case_id, CollectionError("dataset_document_id_mismatch")))
            continue
        try:
            response = _request_json(
                local_url,
                "/search",
                payload={"question": case["question"], "top_k": VECTOR_TOP_K, "document_id": document_id},
                opener=opener,
            )
            safe = _safe_search_results(response, document_id)
            results.append(_result(case_id, document_id, safe))
        except CollectionError as exc:
            failures.append(_failure(case_id, exc))

    return {
        "trace": {
            "trace_version": 1,
            "retrieval_path": "wiki_search_top10",
            "source_endpoint": "POST /search",
            "document_id": document_id,
            "results": results,
            "failed_cases": failures,
        },
        "coverage": {
            "dataset_cases": len(dataset["cases"]),
            "search_succeeded": len(results),
            "search_failed": len(failures),
        },
    }


def _make_report(dataset: dict[str, Any], trace: dict[str, Any]) -> tuple[dict[str, Any], str]:
    case_ids = {case["case_id"] for case in dataset["cases"]}
    trace_by_case = {entry["case_id"]: entry for entry in trace["results"]}
    report = evaluate(dataset, trace_by_case, k=VECTOR_TOP_K)
    report["retrieval_path"] = trace["retrieval_path"]
    report["retrieval_coverage"] = {
        "dataset_cases": len(case_ids),
        "successful_cases": len(trace_by_case),
        "failed_or_missing_cases": len(case_ids) - len(trace_by_case),
    }
    report["failed_cases"] = trace["failed_cases"]
    report["limitations"].append(
        "Retrieval rows were collected from the already-running local API; collection used read-only endpoints, made no LLM request, and created no local Qdrant client."
    )
    return report, render_markdown(report)


def write_baselines(dataset: dict[str, Any], collection: dict[str, Any], output_dir: Path) -> None:
    if output_dir.exists():
        raise CollectionError("output_dir_exists")
    output_dir.mkdir(parents=True, exist_ok=False)
    trace = collection["trace"]
    (output_dir / "retrieval_trace.json").write_text(
        json.dumps(trace, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    report, markdown = _make_report(dataset, trace)
    (output_dir / "retrieval_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "retrieval_report.md").write_text(markdown, encoding="utf-8")
    (output_dir / "collection_summary.json").write_text(
        json.dumps(collection["coverage"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--document-id", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        print("Collection stopped safely: output_dir_exists", file=sys.stderr)
        return 2
    try:
        dataset = load_dataset(args.dataset)
        pinned = [case for case in dataset["cases"] if case.get("document_id") is not None]
        if pinned and any(case.get("document_id") != args.document_id for case in pinned):
            raise CollectionError("dataset_document_id_mismatch")
        collection = collect_baselines(dataset, base_url=args.base_url, document_id=args.document_id)
    except (ValueError, CollectionError) as exc:
        safe = exc.error_type if isinstance(exc, CollectionError) else "invalid_dataset"
        status = f" HTTP {exc.http_status}" if isinstance(exc, CollectionError) and exc.http_status else ""
        print(f"Collection stopped safely: {safe}{status}", file=sys.stderr)
        return 2
    write_baselines(dataset, collection, args.output_dir)
    print(json.dumps(collection["coverage"], ensure_ascii=False))
    print(f"Wrote retrieval trace and report under {args.output_dir}")
    print("No chat request, LLM call, or local Qdrant client was used.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Offline, dependency-free metrics for LLM Wiki *articles* and the article graph.

The wiki's other LLMOps (``evaluator.py`` for retrieval, ``observability.py`` /
``trend_report.py`` for chat) measure finding and answering questions. This
module measures a different surface — the **synthesized "Built wiki"** itself:
the set of articles shown to the user and the "see also" graph linking them.

It is deliberately offline and deterministic (no LLM, no Qdrant, no network) so
it can run in a unit test or over a committed fixture. It scores the *shape and
sanity* of the article set, not its semantic correctness:

- **article health** — empties, number-dominated bodies (the "wall of table
  numbers" failure mode), citation-marker validity, near-duplicate bodies
  (a near-identical concept collapsing into several articles).
- **graph health** — orphaned articles, link/reciprocal-backlink consistency,
  connectivity, and degree spread.

It operates on the article records the API returns (see
:func:`wiki.server._article_payload`): ``article_id``, ``term``, ``title``,
``summary``, ``markdown``, ``overview``, ``sources`` (a list with
``page_number`` / ``chunk_index``), ``links``, and ``backlinks``.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

# A prose body must have at least this many letters (any script) to count as
# real content. Below this an article is "empty" (e.g. a bare "###" shell).
MIN_BODY_LETTERS = 40
# Fraction of digit characters over (digits + letters) at which a body is
# "number-heavy" — the same threshold the synthesizer uses to reject table
# chunks. See article_synthesis._TABLE_DIGIT_RATIO.
DIGIT_HEAVY_RATIO = 0.12
# Two concept bodies whose leading normalized window is identical are near-duplicate.
DUP_BODY_WINDOW = 60
CITATION_MARKER = re.compile(r"\[S(\d+)\]")
_LETTERS = re.compile(r"[A-Za-z฀-๛]")
_DIGITS = re.compile(r"[0-9]")


def _letter_count(text: str) -> int:
    return len(_LETTERS.findall(text))


def _digit_ratio(text: str) -> float:
    digits = len(_DIGITS.findall(text))
    letters = _letter_count(text)
    total = digits + letters
    return digits / total if total else 0.0


def _normalized_body(markdown: str) -> str:
    """Whitespace-collapsed, casefolded body for near-duplicate detection."""
    return re.sub(r"\s+", " ", markdown).strip().casefold()


def _valid_citations(article: dict[str, Any]) -> int:
    """Count [S#] markers in the body that point at a real (1..N) source."""
    n_sources = len(article.get("sources", []))
    if n_sources == 0:
        return 0
    return sum(1 for match in CITATION_MARKER.findall(article.get("markdown", "")) if 1 <= int(match) <= n_sources)


def _total_markers(article: dict[str, Any]) -> int:
    return len(CITATION_MARKER.findall(article.get("markdown", "")))


def evaluate_articles(articles: list[dict[str, Any]]) -> dict[str, Any]:
    """Score the shape/sanity of an article set and its see-also graph.

    Pure function over the public article records; no network, LLM, or Qdrant.
    Returns a versioned report with sample counts, metrics, and limitations.
    """
    count = len(articles)
    if count == 0:
        return {
            "report_version": 1,
            "sample_counts": {"articles": 0},
            "metrics": {},
            "limitations": _LIMITATIONS,
        }

    # --- per-article health ---
    body_ratios: list[float] = []
    empty = 0
    digit_heavy = 0
    markers_total = 0
    markers_valid = 0
    cited = 0
    bodies: list[tuple[str, str]] = []
    for article in articles:
        body = str(article.get("markdown", ""))
        ratio = _digit_ratio(body)
        body_ratios.append(ratio)
        if _letter_count(body) < MIN_BODY_LETTERS:
            empty += 1
        if ratio >= DIGIT_HEAVY_RATIO:
            digit_heavy += 1
        n_markers = _total_markers(article)
        n_valid = _valid_citations(article)
        markers_total += n_markers
        markers_valid += n_valid
        if n_valid > 0:
            cited += 1
        if not article.get("overview"):
            bodies.append((str(article.get("article_id", "")), _normalized_body(body)))

    # Near-duplicate concept bodies: same leading window as an earlier concept.
    dup = 0
    seen_windows: set[str] = set()
    for _article_id, body in bodies:
        window = body[:DUP_BODY_WINDOW]
        if not window:
            continue
        if window in seen_windows:
            dup += 1
        else:
            seen_windows.add(window)

    mean_digit_ratio = sum(body_ratios) / count
    max_digit_ratio = max(body_ratios)

    # --- graph health ---
    by_id = {str(article.get("article_id", "")): article for article in articles}
    node_ids = set(by_id)
    degree: dict[str, int] = {node_id: 0 for node_id in node_ids}
    edges: set[tuple[str, str]] = set()
    links_out = 0
    reciprocal_ok = 0
    for article in articles:
        src = str(article.get("article_id", ""))
        for target in article.get("links", []):
            target = str(target)
            links_out += 1
            if target in node_ids:
                degree[src] += 1
                if target != src:
                    degree[target] += 1
                    pair = tuple(sorted((src, target)))
                    edges.add(pair)
                # Reciprocal consistency: a link A->B should appear in B's backlinks.
                target_article = by_id.get(target)
                if target_article is not None and src in [str(b) for b in target_article.get("backlinks", [])]:
                    reciprocal_ok += 1

    max_possible = count * (count - 1) // 2 if count > 1 else 0
    edge_density = (len(edges) / max_possible) if max_possible else 0.0
    # A lone node (overview only, no concepts) is not "orphaned" — there is
    # nothing to be isolated from. Orphans are only meaningful with 2+ nodes.
    orphans = 0 if count <= 1 else sum(1 for node_id in node_ids if degree[node_id] == 0)

    # Connectivity (undirected) via BFS, meaningful only for 2+ nodes.
    connected = True
    if count > 1:
        adjacency: dict[str, set[str]] = {node_id: set() for node_id in node_ids}
        for a, b in edges:
            adjacency[a].add(b)
            adjacency[b].add(a)
        start = next(iter(node_ids))
        reachable = {start}
        stack = [start]
        while stack:
            node = stack.pop()
            for neighbor in adjacency[node]:
                if neighbor not in reachable:
                    reachable.add(neighbor)
                    stack.append(neighbor)
        connected = len(reachable) == count

    degree_values = list(degree.values())
    metrics: dict[str, Any] = {
        "article_count": {"value": count, "unit": "articles in the set"},
        "overview_present": {"value": any(bool(a.get("overview")) for a in articles), "unit": "document-level article"},
        "empty_body_rate": _rate(empty, count, "articles with < " + str(MIN_BODY_LETTERS) + " letters"),
        "digit_heavy_body_rate": _rate(digit_heavy, count, "articles whose body digit ratio >= " + f"{DIGIT_HEAVY_RATIO}"),
        "mean_digit_ratio": {"value": mean_digit_ratio, "max": max_digit_ratio, "unit": "digits / (digits + letters) over body"},
        "citation_marker_validity": _rate(markers_valid, markers_total, "[S#] markers pointing at a real source"),
        "cited_article_rate": _rate(cited, count, "articles with >= 1 valid citation marker"),
        "duplicate_concept_rate": _rate(dup, len(bodies), "concept articles near-identical to an earlier one"),
        "graph_edge_density": {"value": edge_density, "unit": f"unique edges / {max_possible} possible"},
        "graph_orphan_rate": _rate(orphans, count, "articles with degree 0"),
        "graph_link_consistency": _rate(reciprocal_ok, links_out, "links mirrored by a reciprocal backlink"),
        "graph_connected": {"value": connected, "unit": "undirected single component"},
        "graph_max_degree": {"value": max(degree_values) if degree_values else 0, "unit": "highest node degree"},
        "graph_min_degree": {"value": min(degree_values) if degree_values else 0, "unit": "lowest node degree"},
    }
    return {
        "report_version": 1,
        "sample_counts": {
            "articles": count,
            "concepts": len(bodies),
            "edges": len(edges),
            "links_observed": links_out,
            "citation_markers": markers_total,
        },
        "metrics": metrics,
        "limitations": _LIMITATIONS,
    }


def _rate(numerator: int, denominator: int, unit: str) -> dict[str, Any]:
    return {
        "value": (numerator / denominator) if denominator else None,
        "numerator": numerator,
        "denominator": denominator,
        "unit": unit,
    }


_LIMITATIONS = [
    "Scores article shape and sanity (empties, number-dominance, citation validity, near-duplicate bodies) and graph structure; it does not judge factual correctness, completeness, or faithfulness of an article.",
    "digit_heavy_body_rate uses a fixed digit-ratio threshold; a legitimate numeric paper may exceed it and should be reviewed, not auto-failed.",
    "duplicate_concept_rate flags near-identical leading windows only; genuinely short concepts may collide without being wrong.",
    "graph metrics are computed on the undirected, de-duplicated edge set; edge density for a small single-document set is expected to be high.",
    "No LLM, Qdrant, or network is used; the input articles are supplied as-is.",
]


def render_markdown(report: dict[str, Any]) -> str:
    if not report.get("metrics"):
        return "# Article & Graph Evaluation\n\nNo articles to evaluate.\n"
    lines = [
        "# LLM Wiki — Article & Graph Evaluation",
        "",
        f"- Articles: **{report['sample_counts']['articles']}** (concepts: {report['sample_counts']['concepts']}, edges: {report['sample_counts']['edges']}, citation markers: {report['sample_counts']['citation_markers']})",
        "",
        "| Metric | Value | Detail |",
        "|---|---:|---|",
    ]
    for name, metric in report["metrics"].items():
        value = metric.get("value")
        if isinstance(value, bool):
            shown = "yes" if value else "no"
        elif value is None:
            shown = "n/a"
        elif isinstance(value, float):
            shown = f"{value:.3f}"
        else:
            shown = str(value)
        detail = metric.get("unit", "")
        if "numerator" in metric and "denominator" in metric:
            detail = f"{metric['numerator']}/{metric['denominator']} — {detail}"
        if "max" in metric:
            detail = f"max {metric['max']:.3f} — {detail}"
        lines.append(f"| {name} | {shown} | {detail} |")
    lines.extend(["", "## Limitations", ""])
    lines.extend(f"- {item}" for item in report["limitations"])
    return "\n".join(lines) + "\n"


def _load_articles(path: Path) -> list[dict[str, Any]]:
    """Load articles from a file that is either a raw list or an API `/wiki` body."""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read articles JSON: {path}") from exc
    if isinstance(value, dict) and isinstance(value.get("articles"), list):
        value = value["articles"]
    if not isinstance(value, list):
        raise ValueError("Articles file must be a list, or an object with an 'articles' array")
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--articles", required=True, type=Path, help="JSON: an article list, or a /wiki response body.")
    parser.add_argument("--json-out", required=True, type=Path)
    parser.add_argument("--markdown-out", required=True, type=Path)
    args = parser.parse_args()
    try:
        articles = _load_articles(args.articles)
    except ValueError as exc:
        parser.error(str(exc))
    report = evaluate_articles(articles)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.markdown_out.write_text(render_markdown(report), encoding="utf-8")
    print(f"Wrote article & graph evaluation: {args.json_out} and {args.markdown_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

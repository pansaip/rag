"""Generate the LLM Wiki article + graph baseline over the committed Thai fixture.

Where the retrieval baseline (``run_baseline.py``) needs the embeddings endpoint,
this one is **fully offline**: it builds the fixture's wiki pages and runs the
*deterministic* article synthesis (no LLM, no network, no Qdrant client), so the
produced articles are byte-for-byte reproducible on any machine with the fixture.

That makes it the right baseline for the article + graph surface: a fresh clone
re-runs synthesis and must reproduce the committed articles, and the guard tests
pin the quality gates (no empty / number-heavy bodies, a connected graph, no
near-duplicate concepts, valid citations) so a regression in concept selection or
linking is caught before it ships.

Run from the repository root:

    .\\wiki\\.venv\\Scripts\\python.exe -m wiki.evaluation.run_article_baseline

Writes the article set and the evaluator report under ``wiki/evaluation/
real_article_baseline/`` (committed). Re-run after a change to
``article_synthesis.py`` or the fixture to refresh it.
"""

from __future__ import annotations

import json

# Point local storage at a temp dir so no real wiki data is touched.
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("WIKI_DATA_DIR", tempfile.mkdtemp(prefix="wiki_article_baseline_"))

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from .article_evaluator import evaluate_articles, render_markdown
    from .fixture.make_fixture import build_pdf
except (ImportError, ValueError):
    from article_evaluator import evaluate_articles, render_markdown  # type: ignore
    from fixture.make_fixture import build_pdf  # type: ignore  # noqa: F401

FIXTURE = ROOT / "wiki" / "evaluation" / "fixture" / "sea_lex_paper.pdf"
DEFAULT_OUTPUT = ROOT / "wiki" / "evaluation" / "real_article_baseline"


def build_fixture_articles() -> list[dict[str, Any]]:
    """Build the fixture's articles via the deterministic (offline) synthesis path."""
    from wiki.article_synthesis import synthesize_articles
    from wiki.build import build_wiki
    from wiki.ingestion import extract_and_chunk_pdf

    page_count, chunks = extract_and_chunk_pdf(FIXTURE.read_bytes(), "article-baseline", "sea_lex_paper.pdf")
    pages = build_wiki(chunks)["pages"]
    # llm_enabled=False forces the deterministic fallback: reproducible, offline.
    return synthesize_articles(pages, llm_enabled=False)


def write_baseline(articles: list[dict[str, Any]], output_dir: Path) -> dict[str, Any]:
    report = evaluate_articles(articles)
    if output_dir.exists():
        # Refresh in place: this is a regenerable baseline, not an append-only trace.
        for child in output_dir.iterdir():
            child.unlink()
    else:
        output_dir.mkdir(parents=True)
    (output_dir / "articles.json").write_text(
        json.dumps(articles, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "report.md").write_text(render_markdown(report), encoding="utf-8")
    return report


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    if not FIXTURE.is_file():
        print(f"Fixture not found: {FIXTURE}", file=sys.stderr)
        return 2

    articles = build_fixture_articles()
    report = write_baseline(articles, args.output_dir)
    metrics = report["metrics"]
    print(f"Built {report['sample_counts']['articles']} fixture articles (deterministic, offline).")
    print(
        "  gates: empty={:.0%}  digit_heavy={:.0%}  dup_concepts={:.0%}  "
        "citations={:.0%}  graph_connected={}  orphans={:.0%}".format(
            metrics["empty_body_rate"]["value"] or 0.0,
            metrics["digit_heavy_body_rate"]["value"] or 0.0,
            metrics["duplicate_concept_rate"]["value"] or 0.0,
            metrics["citation_marker_validity"]["value"] or 0.0,
            metrics["graph_connected"]["value"],
            metrics["graph_orphan_rate"]["value"] or 0.0,
        )
    )
    print(f"Wrote article + graph baseline under {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

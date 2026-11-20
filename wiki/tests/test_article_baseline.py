"""Offline guard for the LLM Wiki article + graph baseline (deterministic, no network).

Mirrors ``test_thai_golden_set.py`` but for the "Built wiki" surface. It re-runs the
*deterministic* article synthesis over the committed Thai fixture and asserts:

- the run **reproduces** the committed baseline articles (reproducibility), and
- the baseline **passes the quality gates** (no empty/number-heavy bodies, valid
  citations, a connected graph, no orphans, no near-duplicate concepts).

The Thai fixture is the canary: before the language-aware table fix, synthesis
collapsed it to a single article (no concept articles, no graph), which these
gates would flag as a hard regression.
"""

import json
import unittest
from pathlib import Path

from wiki.evaluation.article_evaluator import evaluate_articles, render_markdown
from wiki.evaluation.run_article_baseline import build_fixture_articles

EVAL = Path(__file__).resolve().parents[1] / "evaluation"
FIXTURE = EVAL / "fixture" / "sea_lex_paper.pdf"
BASELINE = EVAL / "real_article_baseline" / "articles.json"


def _stable(articles: list[dict]) -> list[dict]:
    """Drop any non-serialised helper keys so committed vs. fresh can be compared."""
    return [{k: v for k, v in article.items() if not k.startswith("_")} for article in articles]


class ArticleBaselineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.assertTrue(FIXTURE.is_file(), "committed fixture PDF must be present")
        self.assertTrue(BASELINE.is_file(), "committed article baseline must be present")
        self.committed = json.loads(BASELINE.read_text(encoding="utf-8"))
        self.fresh = build_fixture_articles()

    def test_fixture_builds_more_than_the_overview(self) -> None:
        # The regression this guard exists for: a language bug collapsed the Thai
        # fixture to a single (overview-only) article with an empty graph.
        self.assertGreaterEqual(len(self.committed), 3, "fixture must yield concept articles, not just the overview")
        self.assertTrue(any(article["overview"] for article in self.committed))

    def test_synthesis_reproduces_committed_baseline(self) -> None:
        # Deterministic synthesis must be byte-stable: same fixture -> same articles.
        self.assertEqual(_stable(self.committed), _stable(self.fresh))

    def test_baseline_passes_quality_gates(self) -> None:
        report = evaluate_articles(self.committed)
        m = report["metrics"]
        self.assertEqual(m["empty_body_rate"]["value"], 0.0, "no article body may be an empty shell")
        self.assertEqual(m["digit_heavy_body_rate"]["value"], 0.0, "no article body may be a wall of numbers")
        self.assertEqual(m["citation_marker_validity"]["value"], 1.0, "every [S#] must cite a real source")
        self.assertGreaterEqual(m["cited_article_rate"]["value"], 1.0, "every article must carry a citation")
        self.assertEqual(m["duplicate_concept_rate"]["value"], 0.0, "no near-duplicate concept articles")
        self.assertTrue(m["graph_connected"]["value"], "the article graph must be connected")
        self.assertEqual(m["graph_orphan_rate"]["value"], 0.0, "no article may be orphaned")
        self.assertEqual(m["graph_link_consistency"]["value"], 1.0, "every link must have a reciprocal backlink")

    def test_graph_has_real_edges(self) -> None:
        report = evaluate_articles(self.committed)
        self.assertGreaterEqual(report["sample_counts"]["edges"], 1, "concept articles must interlink")

    def test_report_matches_committed_report_file(self) -> None:
        # The committed report.json must reflect a fresh evaluation of the baseline.
        committed_report = json.loads((EVAL / "real_article_baseline" / "report.json").read_text(encoding="utf-8"))
        fresh_report = evaluate_articles(self.committed)
        self.assertEqual(committed_report["metrics"], fresh_report["metrics"])

    def test_markdown_renders(self) -> None:
        markdown = render_markdown(evaluate_articles(self.committed))
        self.assertIn("Article & Graph Evaluation", markdown)


if __name__ == "__main__":
    unittest.main()

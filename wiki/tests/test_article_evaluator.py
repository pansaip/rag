"""Offline unit tests for the article + graph evaluator (no network, LLM, or Qdrant)."""

import unittest

from wiki.evaluation.article_evaluator import evaluate_articles, render_markdown


def article(
    article_id: str,
    *,
    title: str = "Title",
    summary: str = "A summary sentence for the article.",
    markdown: str = "The body synthesizes the concept across several pages of the document, summarizing the method and the reported results [S1].",
    sources: list | None = None,
    links: list | None = None,
    backlinks: list | None = None,
    overview: bool = False,
) -> dict:
    return {
        "article_id": article_id,
        "term": article_id,
        "title": title,
        "summary": summary,
        "markdown": markdown,
        "overview": overview,
        "sources": sources if sources is not None else [
            {"page_number": 1, "chunk_index": 0, "excerpt": "Excerpt."},
        ],
        "links": links or [],
        "backlinks": backlinks or [],
    }


def healthy_articles() -> list[dict]:
    return [
        article("overview", overview=True, title="Overview",
                markdown="This document studies skill learning for agents [S1]. It reports gains on two benchmarks [S2].",
                sources=[{"page_number": 1, "chunk_index": 0, "excerpt": "e"}, {"page_number": 2, "chunk_index": 0, "excerpt": "e"}],
                links=["skill", "policy"], backlinks=["skill", "policy"]),
        article("skill", title="Skill", markdown="A skill is a reusable policy fragment that the agent applies across tasks [S1].",
                links=["overview", "policy"], backlinks=["overview"]),
        article("policy", title="Policy", markdown="The policy is learned by the agent through repeated interactions [S1].",
                links=["overview"], backlinks=["overview", "skill"]),
    ]


class EvaluateArticlesTests(unittest.TestCase):
    def test_healthy_set_passes_all_gates(self) -> None:
        report = evaluate_articles(healthy_articles())
        m = report["metrics"]
        self.assertEqual(m["article_count"]["value"], 3)
        self.assertTrue(m["overview_present"]["value"])
        self.assertEqual(m["empty_body_rate"]["value"], 0.0)
        self.assertEqual(m["digit_heavy_body_rate"]["value"], 0.0)
        self.assertEqual(m["citation_marker_validity"]["value"], 1.0)
        self.assertEqual(m["graph_orphan_rate"]["value"], 0.0)
        self.assertTrue(m["graph_connected"]["value"])
        self.assertEqual(m["graph_link_consistency"]["value"], 1.0)

    def test_empty_body_is_detected(self) -> None:
        articles = healthy_articles()
        articles[1]["markdown"] = "###"  # an LLM shell with no real content
        report = evaluate_articles(articles)
        self.assertEqual(report["metrics"]["empty_body_rate"]["numerator"], 1)

    def test_digit_heavy_body_is_detected(self) -> None:
        articles = healthy_articles()
        # A wall of bare numbers (a table dumped into an article) must be flagged.
        articles[1]["markdown"] = "Condition Vrf Soft Hard +22.83 +3.77 +5.87 -1.70 +8.66 +9.53 +4.00 +2.06 +9.64 +6.79"
        report = evaluate_articles(articles)
        self.assertGreaterEqual(report["metrics"]["digit_heavy_body_rate"]["numerator"], 1)
        self.assertGreaterEqual(report["metrics"]["mean_digit_ratio"]["value"], 0.12)

    def test_invalid_citation_marker_is_detected(self) -> None:
        articles = healthy_articles()
        # Only one source, but the body cites [S3].
        articles[0]["markdown"] = "The agent improves recall [S3]. See also [S1]."
        articles[0]["sources"] = [{"page_number": 1, "chunk_index": 0, "excerpt": "e"}]
        report = evaluate_articles(articles)
        self.assertLess(report["metrics"]["citation_marker_validity"]["value"], 1.0)

    def test_near_duplicate_concepts_are_detected(self) -> None:
        body = "We propose a method that consolidates trajectories into a unified skill directory across many tasks [S1]."
        articles = [
            article("overview", overview=True, markdown=body + " Overview lead sentence [S1]."),
            article("skill", markdown=body),
            article("skill-2", markdown=body),  # near-identical to "skill"
        ]
        report = evaluate_articles(articles)
        self.assertGreaterEqual(report["metrics"]["duplicate_concept_rate"]["numerator"], 1)

    def test_orphaned_article_is_detected(self) -> None:
        articles = [
            article("overview", overview=True, links=["a", "b"], backlinks=[]),
            article("a", links=["overview"], backlinks=["overview"]),
            article("b", links=["overview"], backlinks=["overview"]),
            article("isolated", links=[], backlinks=[]),  # degree 0
        ]
        report = evaluate_articles(articles)
        self.assertEqual(report["metrics"]["graph_orphan_rate"]["numerator"], 1)
        self.assertFalse(report["metrics"]["graph_connected"]["value"])

    def test_broken_backlink_consistency_is_detected(self) -> None:
        # a links to overview, but overview does not record a as a backlink.
        articles = [
            article("overview", overview=True, links=["a"], backlinks=[]),
            article("a", links=["overview"], backlinks=["overview"]),
        ]
        report = evaluate_articles(articles)
        self.assertLess(report["metrics"]["graph_link_consistency"]["value"], 1.0)

    def test_single_article_graph_is_connected_and_no_orphans(self) -> None:
        report = evaluate_articles([article("overview", overview=True, links=[], backlinks=[])])
        self.assertTrue(report["metrics"]["graph_connected"]["value"])
        self.assertEqual(report["metrics"]["graph_orphan_rate"]["numerator"], 0)

    def test_empty_list_yields_empty_metrics(self) -> None:
        report = evaluate_articles([])
        self.assertEqual(report["sample_counts"]["articles"], 0)
        self.assertEqual(report["metrics"], {})

    def test_markdown_renders_metric_rows(self) -> None:
        markdown = render_markdown(evaluate_articles(healthy_articles()))
        self.assertIn("Article & Graph Evaluation", markdown)
        self.assertIn("citation_marker_validity", markdown)
        self.assertIn("graph_connected", markdown)

    def test_no_thai_regression_prose_is_not_digit_heavy(self) -> None:
        # A Thai prose body must not be misclassified as a table (the regression
        # that dropped the Thai fixture to a single article).
        thai = article("concept", markdown="SEA-LEX เป็นเบนช์มาร์กสำหรับประเมินโมเดลภาษาหลายภาษา ครอบคลุม 12 ภาษา และ 5 งาน ได้แก่ การแปล [S1].")
        report = evaluate_articles([article("overview", overview=True), thai])
        self.assertEqual(report["metrics"]["digit_heavy_body_rate"]["value"], 0.0)


if __name__ == "__main__":
    unittest.main()

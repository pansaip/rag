"""Tests for the LLM Wiki article synthesis (offline fallback path)."""

import tempfile
import unittest
from pathlib import Path

from wiki.article_synthesis import _group_concepts, _parse_article, synthesize_articles
from wiki.build import build_wiki
from wiki.store import WikiStore

DOC = "22222222-2222-2222-2222-222222222222"


def chunk(page, index, text):
    return {
        "text": text,
        "metadata": {"document_id": DOC, "filename": "paper.pdf", "page_number": page, "chunk_index": index},
    }


def sample_pages():
    chunks = [
        chunk(1, 0, "Introduction. This paper studies skill learning for agents on the ALFWorld and WebShop benchmarks. The method uses reinforcement learning to acquire skills."),
        chunk(2, 1, "Methods. The agent learns a policy through reinforcement learning. Each skill is a reusable policy fragment."),
        chunk(3, 2, "Experiments. The skill-based agent improves success rate on ALFWorld. The policy transfers to WebShop with additional training."),
    ]
    wiki = build_wiki(chunks)
    return wiki["pages"]


class ParseArticleTest(unittest.TestCase):
    def test_parse_title_summary_body(self) -> None:
        text = (
            "TITLE: Reinforcement Learning\n"
            "SUMMARY: How the agent learns.\n"
            "### Approach\n"
            "The agent uses RL [S1].\n"
            "### Results\n"
            "It improves recall [S2]."
        )
        title, summary, body = _parse_article(text, "fallback")
        self.assertEqual(title, "Reinforcement Learning")
        self.assertEqual(summary, "How the agent learns.")
        self.assertNotIn("TITLE:", body)
        self.assertNotIn("SUMMARY:", body)
        self.assertIn("### Approach", body)
        self.assertIn("[S1]", body)

    def test_parse_without_directives_uses_body_and_fallback_title(self) -> None:
        body = "A plain paragraph with no directives at all in the generated article body text."
        title, summary, out = _parse_article(body, "The Concept")
        self.assertEqual(title, "The Concept")
        self.assertEqual(out, body)
        self.assertTrue(summary)


class ConceptGroupingTest(unittest.TestCase):
    def test_concepts_require_multiple_pages(self) -> None:
        concepts = _group_concepts(sample_pages())
        self.assertTrue(concepts)
        for concept in concepts:
            self.assertGreaterEqual(concept["count"], 2)

    def test_most_frequent_concept_first(self) -> None:
        concepts = _group_concepts(sample_pages())
        self.assertGreaterEqual(concepts[0]["count"], concepts[-1]["count"])


class SynthesizeArticlesTest(unittest.TestCase):
    def test_fallback_builds_overview_plus_concept_articles(self) -> None:
        articles = synthesize_articles(sample_pages(), llm_enabled=False)
        self.assertGreaterEqual(len(articles), 2)
        # The overview article is first.
        self.assertTrue(articles[0]["overview"])
        for article in articles[1:]:
            self.assertFalse(article["overview"])
            self.assertTrue(article["title"])
            self.assertTrue(article["markdown"])
            self.assertTrue(article["sources"])

    def test_every_article_has_citations_to_real_pages(self) -> None:
        articles = synthesize_articles(sample_pages(), llm_enabled=False)
        valid_pages = {(p["page_number"], p["chunk_index"]) for p in sample_pages()}
        for article in articles:
            for source in article["sources"]:
                self.assertIn((source["page_number"], source["chunk_index"]), valid_pages)

    def test_links_are_mutual_backlinks(self) -> None:
        articles = synthesize_articles(sample_pages(), llm_enabled=False)
        by_id = {a["article_id"]: a for a in articles}
        for article in articles:
            for target_id in article["links"]:
                self.assertIn(article["article_id"], by_id[target_id]["backlinks"])
            for back_id in article["backlinks"]:
                self.assertIn(article["article_id"], by_id[back_id]["links"])

    def test_article_ids_are_unique(self) -> None:
        articles = synthesize_articles(sample_pages(), llm_enabled=False)
        ids = [a["article_id"] for a in articles]
        self.assertEqual(len(ids), len(set(ids)))

    def test_empty_pages_yield_no_articles(self) -> None:
        self.assertEqual(synthesize_articles([], llm_enabled=False), [])

    def test_no_internal_helpers_leak(self) -> None:
        articles = synthesize_articles(sample_pages(), llm_enabled=False)
        for article in articles:
            self.assertNotIn("_source_keys", article)
            self.assertNotIn("_terms", article)


class ArticleStoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = WikiStore(Path(self._tmp.name) / "wiki.sqlite3")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_articles_roundtrip_in_display_order(self) -> None:
        articles = synthesize_articles(sample_pages(), llm_enabled=False)
        self.assertEqual(self.store.upsert_articles(DOC, articles), len(articles))
        loaded = self.store.get_articles(DOC)
        self.assertEqual(len(loaded), len(articles))
        self.assertEqual([a["article_id"] for a in loaded], [a["article_id"] for a in articles])
        self.assertEqual(loaded[0]["title"], articles[0]["title"])
        self.assertTrue(loaded[0]["markdown"])
        # Sources and links survive the round trip.
        self.assertEqual(loaded[0]["sources"], articles[0]["sources"])
        self.assertEqual(loaded[0]["links"], articles[0]["links"])

    def test_upsert_replaces_previous_articles(self) -> None:
        self.store.upsert_articles(DOC, synthesize_articles(sample_pages(), llm_enabled=False))
        self.store.upsert_articles(DOC, synthesize_articles(sample_pages()[:2], llm_enabled=False))
        self.assertEqual(len(self.store.get_articles(DOC)), len(synthesize_articles(sample_pages()[:2], llm_enabled=False)))

    def test_delete_document_removes_articles(self) -> None:
        self.store.upsert_articles(DOC, synthesize_articles(sample_pages(), llm_enabled=False))
        self.store.delete_document(DOC)
        self.assertEqual(self.store.get_articles(DOC), [])


if __name__ == "__main__":
    unittest.main()

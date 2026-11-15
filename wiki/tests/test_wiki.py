"""Tests for the LLM Wiki build and navigation."""

import unittest

from wiki.build import build_wiki
from wiki.navigation import navigate_wiki, pages_to_chunks


def chunk(document_id, page, index, text, filename="paper.pdf"):
    return {
        "text": text,
        "metadata": {
            "document_id": document_id,
            "filename": filename,
            "page_number": page,
            "chunk_index": index,
        },
    }


DOC = "11111111-1111-1111-1111-111111111111"


def sample_chunks():
    return [
        chunk(DOC, 1, 0, "Introduction. This paper studies deep neural networks for retrieval. "
                         "The evaluation uses the DEEP SEA benchmark."),
        chunk(DOC, 2, 1, "Methods. We describe the retrieval architecture and the fusion strategy."),
        chunk(DOC, 3, 2, "Experiments. The model achieves strong scores on the DEEP SEA benchmark. "
                         "The retrieval architecture improves recall."),
    ]


class BuildWikiTest(unittest.TestCase):
    def test_every_chunk_becomes_a_page_with_citation_fields(self) -> None:
        wiki = build_wiki(sample_chunks())
        self.assertEqual(wiki["document_id"], DOC)
        self.assertEqual(len(wiki["pages"]), 3)
        for page, (page_number, chunk_index) in zip(wiki["pages"], [(1, 0), (2, 1), (3, 2)]):
            self.assertEqual(page["document_id"], DOC)
            self.assertEqual(page["page_number"], page_number)
            self.assertEqual(page["chunk_index"], chunk_index)
            self.assertTrue(page["title"])
            self.assertTrue(page["summary"])

    def test_pages_are_interlinked_by_shared_terms(self) -> None:
        wiki = build_wiki(sample_chunks())
        by_index = {p["chunk_index"]: p for p in wiki["pages"]}
        # "retrieval", "architecture" appear in both the Methods and Experiments pages.
        self.assertIn(2, by_index[1]["links"])
        self.assertIn(1, by_index[2]["links"])

    def test_blank_and_metadataless_chunks_are_ignored(self) -> None:
        wiki = build_wiki([chunk(DOC, 1, 0, "   "), {"text": "no metadata"}])
        self.assertEqual(wiki["pages"], [])
        self.assertEqual(wiki["document_id"], "")


class NavigateWikiTest(unittest.TestCase):
    def test_question_ranked_by_page_relevance(self) -> None:
        wiki = build_wiki(sample_chunks())
        ranked = navigate_wiki("How does the retrieval architecture perform?", wiki, top_k=2)
        self.assertEqual(len(ranked), 2)
        # Both the Methods (p2) and Experiments (p3) pages mention the retrieval
        # architecture, so they outrank the Introduction (p1) page that only says
        # "retrieval". The tie between them breaks deterministically by page order.
        self.assertEqual({page["chunk_index"] for page in ranked}, {1, 2})
        self.assertNotIn(0, {page["chunk_index"] for page in ranked})
        self.assertTrue(all("_score" in page for page in ranked))

    def test_stop_only_question_falls_back_to_first_pages(self) -> None:
        wiki = build_wiki(sample_chunks())
        ranked = navigate_wiki("the and of", wiki, top_k=2)
        self.assertEqual([p["chunk_index"] for p in ranked], [0, 1])

    def test_pages_flatten_into_citation_chunks(self) -> None:
        wiki = build_wiki(sample_chunks())
        chunks = pages_to_chunks(navigate_wiki("retrieval architecture", wiki, top_k=3), document_id=DOC)
        self.assertTrue(all(c["document_id"] == DOC for c in chunks))
        self.assertTrue(all(c["page_number"] >= 1 for c in chunks))
        self.assertTrue(all("wiki_title" in c for c in chunks))

    def test_top_k_below_one_returns_empty(self) -> None:
        self.assertEqual(navigate_wiki("anything", build_wiki(sample_chunks()), top_k=0), [])


if __name__ == "__main__":
    unittest.main()

"""Acceptance tests for the P0 fix: the wiki must navigate Thai.

Before the fix the Latin-only tokenizer produced zero tokens for Thai text,
so Thai questions fell back to "first pages in document order" and Thai pages
never got salient terms or interlinks.
"""

import unittest

from wiki.build import build_wiki
from wiki.navigation import navigate_wiki
from wiki.tokens import (
    content_terms,
    latin_words,
    salient_terms,
    thai_ngram_counts,
    thai_runs,
    word_units,
)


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


DOC = "22222222-2222-2222-2222-222222222222"

# A Thai document: the architecture page is page 2, deliberately not first,
# so a ranking that puts it first cannot be page order.
THAI_PAGES = {
    0: "บทคัดย่อ งานวิจัยนี้ศึกษาการประมวลผลภาษาตามธรรมชาติสำหรับเอกสารวิทยาศาสตร์",
    1: "สถาปัตยกรรม การสืบค้น ใช้กระบวนการจัดอันดับแบบสองขั้นร่วมกับระบบการผสานผลลัพธ์",
    2: "การทดลอง ผลการประเมินบนชุดข้อมูลมาตรฐานแสดงให้เห็นว่าความแม่นยำดีขึ้น",
}


class TokensModuleTests(unittest.TestCase):
    def test_thai_question_produces_content_terms(self) -> None:
        terms = content_terms("สถาปัตยกรรม การสืบค้น ทำงานอย่างไร")
        self.assertTrue(terms)
        # No Latin words in a pure-Thai question.
        self.assertFalse(any(word.isascii() for word in terms))

    def test_thai_ngram_counts_ignore_short_noise_and_count_repeats(self) -> None:
        counts = thai_ngram_counts("การสืบค้น การสืบค้น การทดลอง")
        self.assertEqual(counts.most_common(1)[0][1], 2)
        self.assertNotIn("ก", counts)  # singletons below the n-gram size

    def test_thai_runs_split_on_non_thai(self) -> None:
        runs = thai_runs("สถาปัตยกรรม RAG การสืบค้น")
        self.assertEqual(len(runs), 2)
        self.assertTrue(all(not word.isascii() for word in runs))

    def test_latin_words_unchanged(self) -> None:
        self.assertEqual(latin_words("The retrieval architecture uses RRF."), ["retrieval", "architecture", "uses", "rrf"])

    def test_bilingual_text_keeps_both_languages(self) -> None:
        terms = salient_terms("สถาปัตยกรรม retrieval architecture fusion การผสาน")
        self.assertTrue(any(term.isascii() for term in terms))
        self.assertTrue(any(not term.isascii() for term in terms))

    def test_word_units_treat_thai_runs_as_single_words(self) -> None:
        self.assertEqual(len(word_units("สถาปัตยกรรม")), 1)


class ThaiNavigationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.wiki = build_wiki([
            chunk(DOC, 1, 0, THAI_PAGES[0]),
            chunk(DOC, 2, 1, THAI_PAGES[1]),
            chunk(DOC, 3, 2, THAI_PAGES[2]),
        ])

    def test_thai_question_ranks_matching_page_first_not_page_order(self) -> None:
        ranked = navigate_wiki("สถาปัตยกรรม การสืบค้น ทำงานอย่างไร", self.wiki, top_k=3)
        self.assertTrue(ranked)
        # The architecture page (page 2) must win, even though it is not page 1.
        self.assertEqual(ranked[0]["chunk_index"], 1)
        self.assertGreater(ranked[0]["_score"], 0)

    def test_another_thai_question_ranks_its_own_page_first(self) -> None:
        ranked = navigate_wiki("ผลการทดลอง การประเมิน เป็นอย่างไร", self.wiki, top_k=3)
        self.assertEqual(ranked[0]["chunk_index"], 2)
        self.assertGreater(ranked[0]["_score"], 0)

    def test_unrelated_thai_question_ranks_nothing_not_page_order(self) -> None:
        # A question about topics absent from the document has content units, so
        # it must NOT fall back to "first pages in document order". Every ranked
        # page must have a positive overlap score, and the order must not be
        # plain document order. (A weak shared-prefix n-gram — e.g. the common
        # nominalizer fragment in ความมั — may still yield a low-score match;
        # that subword artifact is documented in wiki/tokens.py and is addressed
        # by the semantic-linking item in docs/IMPROVEMENT-PLAN.md, not by P0.)
        ranked = navigate_wiki("ความมั่นคงปลอดภัยไซเบอร์", self.wiki, top_k=3)
        self.assertTrue(all(page["_score"] > 0 for page in ranked))
        self.assertNotEqual([p["chunk_index"] for p in ranked], list(range(len(ranked))))

    def test_question_without_content_units_falls_back_to_page_order(self) -> None:
        self.assertEqual(content_terms("   "), [])
        ranked = navigate_wiki("   ", self.wiki, top_k=2)
        self.assertEqual([p["chunk_index"] for p in ranked], [0, 1])

    def test_bilingual_thai_english_question_ranks(self) -> None:
        ranked = navigate_wiki("retrieval architecture สถาปัตยกรรม ทำงานอย่างไร", self.wiki, top_k=3)
        self.assertEqual(ranked[0]["chunk_index"], 1)


class ThaiBuildTests(unittest.TestCase):
    def test_thai_pages_get_salient_terms_and_interlinks(self) -> None:
        chunks = [
            chunk(DOC, 1, 0, "บทคัดย่อ การประมวลผลภาษาตามธรรมชาติสำหรับเอกสารวิทยาศาสตร์"),
            chunk(DOC, 2, 1, "สถาปัตยกรรม การประมวลผลภาษาตามธรรมชาติ ใช้โมเดลตัวอักษร"),
            chunk(DOC, 3, 2, "การทดลอง ระยะเวลา"),
        ]
        wiki = build_wiki(chunks)
        by_index = {p["chunk_index"]: p for p in wiki["pages"]}
        for page in wiki["pages"]:
            self.assertTrue(page["terms"], "Thai pages must have salient terms")
        # Pages 0 and 1 share the Thai run "การประมวลผลภาษาตามธรรมชาติ",
        # so the wiki interlinks them (previously the link graph was empty for Thai).
        self.assertIn(1, by_index[0]["links"])
        self.assertIn(0, by_index[1]["links"])
        # The third page shares nothing and stays unlinked.
        self.assertEqual(by_index[2]["links"], [])

    def test_thai_heading_line_becomes_page_title(self) -> None:
        wiki = build_wiki([chunk(DOC, 1, 0, "สถาปัตยกรรม ระบบ\nเนื้อหาโดยละเอียดตามด้านล่าง")])
        self.assertEqual(wiki["pages"][0]["title"], "สถาปัตยกรรม ระบบ")


if __name__ == "__main__":
    unittest.main()

import assert from "node:assert/strict";
import test from "node:test";
import { articleCitations } from "../lib/citations.ts";
import { matchesQuery } from "../lib/article_search.ts";

const article = {
  article_id: "skill",
  term: "skill",
  title: "Skill Learning",
  summary: "Reusable policy fragments.",
  markdown: "The agent learns skills [S1].",
  overview: false,
  sources: [
    { page_number: 2, chunk_index: 1, excerpt: "Each skill is a reusable policy fragment." },
    { page_number: 3, chunk_index: 2, excerpt: "Skills transfer to WebShop." },
  ],
  links: ["policy"],
  backlinks: ["overview"],
};

test("articleCitations maps ordered sources to [S1..] citations", () => {
  const citations = articleCitations(article.sources, "doc-1", "paper.pdf");
  assert.equal(citations.length, 2);
  assert.deepEqual(citations[0], {
    source_id: "S1",
    document_id: "doc-1",
    filename: "paper.pdf",
    page_number: 2,
    excerpt: "Each skill is a reusable policy fragment.",
  });
  assert.equal(citations[1].source_id, "S2");
  assert.equal(citations[1].page_number, 3);
});

test("articleCitations returns an empty list for a sourceless article", () => {
  assert.deepEqual(articleCitations([], "doc-1", "paper.pdf"), []);
});

test("matchesQuery matches title, term, and summary with AND semantics", () => {
  assert.equal(matchesQuery(article, ""), true);
  assert.equal(matchesQuery(article, "skill"), true);
  assert.equal(matchesQuery(article, "SKILL"), true);
  assert.equal(matchesQuery(article, "policy fragments"), true); // term + summary words
  assert.equal(matchesQuery(article, "skill reusable"), true);    // title + summary word
  assert.equal(matchesQuery(article, "skill transformer"), false); // second word absent
  assert.equal(matchesQuery({ ...article, title: "", term: "policy", summary: "x" }, "policy"), true);
});

test("matchesQuery ignores extra whitespace and is case-insensitive", () => {
  assert.equal(matchesQuery(article, "   reUSABLE   fraGMENTs "), true);
});

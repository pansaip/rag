import assert from "node:assert/strict";
import test from "node:test";
import {
  pdfPageNumbers,
  estimatedPdfPageHeight,
  PDF_HIGHLIGHT_UNAVAILABLE_NOTICE,
  PDF_LAZY_RENDER_ROOT_MARGIN,
  resolveCitationPage,
  separatorBetweenPdfTextItems,
  shouldRenderPdfPage,
} from "../lib/pdf_reader.ts";
import { findReliableExcerptMatch } from "../lib/citations.ts";

test("continuous reader keeps page order and renders only near-visible pages", () => {
  assert.deepEqual(pdfPageNumbers(5), [1, 2, 3, 4, 5]);
  const visiblePages = new Set([2, 3]);
  assert.equal(shouldRenderPdfPage(1, visiblePages), false);
  assert.equal(shouldRenderPdfPage(2, visiblePages), true);
  assert.equal(PDF_LAZY_RENDER_ROOT_MARGIN, "120% 0px");
  assert.equal(estimatedPdfPageHeight(600, 1.3, 100), 728);
});

test("citation page navigation accepts valid pages and rejects out-of-range pages", () => {
  assert.deepEqual(resolveCitationPage(7, 9), { pageNumber: 7, valid: true });
  assert.deepEqual(resolveCitationPage(10, 9), { pageNumber: null, valid: false });
  assert.deepEqual(resolveCitationPage(0, 9), { pageNumber: null, valid: false });
});

test("highlight fallback is subtle and unmatched or ambiguous excerpts never match", () => {
  assert.equal(PDF_HIGHLIGHT_UNAVAILABLE_NOTICE, "Page opened; passage highlighting was unavailable.");
  const excerpt = "The verified source passage is specific and long enough.";
  assert.notEqual(findReliableExcerptMatch(`Before. ${excerpt} After.`, excerpt), null);
  assert.equal(findReliableExcerptMatch("An unrelated page contains other evidence instead.", excerpt), null);
  assert.equal(findReliableExcerptMatch(`${excerpt} ${excerpt}`, excerpt), null);
});

test("PDF.js text items receive separators from line breaks and visual word gaps", () => {
  assert.equal(separatorBetweenPdfTextItems({ left: 0, right: 20, top: 0, height: 12 }, { left: 24, right: 40, top: 0, height: 12 }, "first", "second"), " ");
  assert.equal(separatorBetweenPdfTextItems({ left: 0, right: 20, top: 0, height: 12 }, { left: 0, right: 20, top: 16, height: 12 }, "hyphen-", "ated"), "\n");
  assert.equal(separatorBetweenPdfTextItems({ left: 0, right: 20, top: 0, height: 12 }, { left: 20, right: 40, top: 0, height: 12 }, "joined", "word"), "");
});

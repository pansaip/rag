import assert from "node:assert/strict";
import test from "node:test";
import {
  mergeIndexedDocuments,
  mergeUploadedDocument,
  documentPdfUrl,
} from "../lib/api.ts";

const indexed = {
  document_id: "doc-1",
  filename: "one.pdf",
  chunk_count: 4,
  pdf_available: true,
};
const indexedOther = {
  document_id: "doc-2",
  filename: "two.pdf",
  chunk_count: 7,
  pdf_available: false,
};

test("mergeIndexedDocuments adds persisted documents and keeps session uploads", () => {
  const current = [
    { ...indexed, file: "in-session" },
    { document_id: "session-only", filename: "s.pdf", chunk_count: 1, pdf_available: true, file: "pending" },
  ];
  const merged = mergeIndexedDocuments(current, [indexedOther]);
  assert.equal(merged.length, 3);
  // Session uploads are retained; the new persisted document is appended.
  assert.equal(merged.find((d) => d.document_id === "session-only")?.file, "pending");
  assert.ok(merged.find((d) => d.document_id === "doc-2"));
});

test("mergeIndexedDocuments does not duplicate an already-known document", () => {
  const merged = mergeIndexedDocuments([{ ...indexed }], [indexed]);
  assert.equal(merged.length, 1);
});

test("mergeUploadedDocument adds a fresh upload with its file", () => {
  const uploaded = { document_id: "doc-9", filename: "nine.pdf", status: "stored", page_count: 3, chunk_count: 9 };
  const file = { name: "nine.pdf" };
  const merged = mergeUploadedDocument([], uploaded, file);
  assert.equal(merged.length, 1);
  assert.equal(merged[0].pdf_available, true);
  assert.equal(merged[0].file, file);
});

test("mergeUploadedDocument marks a duplicate upload as reused", () => {
  const uploaded = { document_id: "doc-1", filename: "one.pdf", status: "reused", page_count: 0, chunk_count: 4, duplicate: true };
  const merged = mergeUploadedDocument([{ ...indexed }], uploaded, { name: "one.pdf" });
  assert.equal(merged.length, 1);
  assert.equal(merged[0].pdf_available, true);
});

test("documentPdfUrl encodes the document id against the base URL", () => {
  assert.equal(documentPdfUrl("doc-1"), "http://127.0.0.1:8000/documents/doc-1/pdf");
});

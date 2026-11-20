import assert from "node:assert/strict";
import test from "node:test";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";

// Regression guard for a one-character regex bug in INLINE_PATTERN
// (lib/answer_presentation.ts). The emphasis alternative was once written
// `\\*([^*]+)\\*` (a *double* backslash). In a JS regex literal `\\` is a literal
// backslash, so `\\*` means "zero or more backslashes" — and the whole alternative
// collapsed to "any non-`*` text". It then matched the plain text preceding the
// first `**`, which parseInline re-parsed identically, recursing until
// `RangeError: Maximum call stack size exceeded`. Rendering any **bold** answer
// threw that, unmounting the whole chat (the "page reloads" symptom).
//
// The module itself imports React, so it can't run under bare `node --test`.
// Instead we extract the exact regex that ships and prove it no longer has the
// pathological behaviour.
const here = path.dirname(fileURLToPath(import.meta.url));
const source = readFileSync(path.join(here, "..", "lib", "answer_presentation.ts"), "utf8");

function extractInlinePattern() {
  const match = source.match(/const INLINE_PATTERN = (\/.*?\/)g;/);
  assert.ok(match, "INLINE_PATTERN definition not found in answer_presentation.ts");
  return new RegExp(match[1].slice(1, -1), "g");
}

test("INLINE_PATTERN does not match a plain-text run (the old bug's signature)", () => {
  // The buggy `\\*([^*]+)\\*` matched this whole run (zero backslashes on each
  // side). The fixed `\*([^*]+)\*` requires literal asterisks, so plain text
  // matches nothing and parseInline has nothing to re-parse.
  const pattern = extractInlinePattern();
  const plain = "วิธีทำงานคือ ";
  assert.deepEqual([...plain.matchAll(pattern)], [], "plain text must not match the inline pattern");
});

test("INLINE_PATTERN still recognizes bold, underscore emphasis, and citations", () => {
  // Use a fresh pattern each time (the pattern is /g, so lastIndex is stateful
  // across .exec() calls).
  const strong = extractInlinePattern().exec("x **Trace2Skill** y");
  assert.equal(strong?.[4], "Trace2Skill");
  const emph = extractInlinePattern().exec("x _emph_ y");
  assert.equal(emph?.[7], "emph");
  const cite = extractInlinePattern().exec("x [S1] y");
  assert.equal(cite?.[1], "S1");
});

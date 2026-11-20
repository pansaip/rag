"""Shared multilingual tokenization for the LLM Wiki build and navigation.

The wiki must rank titled pages against questions in the document's own
language. The corpus is expected to be Thai first, English second, and
bilingual, so tokenization must produce content units for *both*.

Latin text is tokenized into words as before. Thai has no whitespace word
boundaries, so a Thai run is represented by its fixed-size character
n-grams: a question and a page that talk about the same thing share many
of the same 4-grams, while unrelated text shares almost none. This is
deterministic and dependency-free, which keeps the wiki reproducible and
offline-testable (the same property ``build.py`` relies on).
"""

import os
import re
from collections import Counter

LATIN_WORD = re.compile(r"[A-Za-z][A-Za-z0-9'-]*")
# Full Thai Unicode block (U+0E00-U+0E5B): letters, loop/tonemark vowels,
# Thai numerals, and end-of-text marks. Unassigned code points in the range
# never occur in text, so the contiguous range is safe.
THAI_RUN = re.compile("[฀-๛]+")

THAI_NGRAM_SIZE = 4
MIN_LATIN_TERM = 3
MIN_THAI_RUN = 2

# Union of the stop lists previously duplicated in build.py and navigation.py.
STOP_WORDS = {
    "the", "and", "for", "are", "was", "were", "this", "that", "with", "from",
    "has", "have", "had", "not", "but", "all", "each", "also", "than", "such",
    "into", "over", "under", "when", "which", "where", "while", "there",
    "their", "them", "then", "its", "per", "via", "due", "however", "therefore",
    "what", "who", "whose", "why", "how", "does", "did", "do", "is", "it",
    "about", "tell", "give", "list", "paper", "document", "please", "can",
    "you",
}

# Thai function words (conjunctions, particles, copulas, pronouns, prepositions
# and generic quantifiers) excluded from word-level node selection. These are
# extremely frequent in any Thai text, so without a stop list the single most
# "salient" Thai units would be "and" / "that" / "is" rather than the document's
# actual topics. The English STOP_WORDS above does not cover them.
THAI_STOP_WORDS = {
    # conjunctions / connectives
    "และ", "หรือ", "แต่", "ทั้งที่", "เมื่อ", "จน", "จนกว่า", "เพราะ", "เนื่องจาก", "เนื่องจากว่า", "ดังนั้น",
    "ดังนั้นจึง", "ซึ่ง", "ทั้ง", "ทั้งนี้",
    # pronouns / demonstratives / interrogatives
    "นี้", "นั้น", "นี่", "นั่น", "เหล่า", "ต่าง", "อะไร", "อย่างไร", "เช่นใด", "ที่ไหน", "เมื่อใด", "ผู้ใด",
    # particles / auxiliaries / copulas
    "เป็น", "คือ", "ไม่", "ไม่ได้", "ได้", "ก็", "ว่า", "จึง", "จะ", "ยัง", "อาจ", "ต้อง", "ควร", "แล้ว",
    "เลย", "เอง",
    # prepositions
    "ของ", "กับ", "ใน", "จาก", "ที่", "ด้วย", "ต่อ", "บน", "ใต้", "ข้าง", "ระหว่าง", "เกี่ยวกับ", "โดย",
    "ตาม", "เพื่อ", "สำหรับ",
    # generic nominalizer / quantifiers / bare adverbs
    "การ", "ทุก", "มาก", "น้อย", "อย่าง", "ว่า",
    # Thai number words (FMM segments them out; they are counts, not topics)
    "หนึ่ง", "สอง", "สาม", "สี่", "ห้า", "หก", "เจ็ด", "แปด", "เก้า", "สิบ", "ร้อย", "พัน",
    "ล้าน", "ครึ่ง", "เท่า",
}


def latin_words(text: str, *, minimum: int = MIN_LATIN_TERM) -> list[str]:
    """Casefolded Latin words, stop words removed, deduplicated in order."""
    words: list[str] = []
    for match in LATIN_WORD.finditer(text):
        word = match.group(0).casefold().strip("'")
        if len(word) >= minimum and word not in STOP_WORDS and word not in words:
            words.append(word)
    return words


def thai_runs(text: str) -> list[str]:
    """Contiguous Thai character runs, each treated as one word unit."""
    return [run for run in THAI_RUN.findall(text) if len(run) >= MIN_THAI_RUN]


def thai_ngram_counts(text: str, n: int = THAI_NGRAM_SIZE) -> Counter[str]:
    """Frequency of fixed-size character n-grams within each Thai run."""
    counts: Counter[str] = Counter()
    for run in THAI_RUN.findall(text):
        if len(run) <= n:
            if len(run) >= MIN_THAI_RUN:
                counts[run] += 1
        else:
            counts.update(run[i:i + n] for i in range(len(run) - n + 1))
    return counts


def word_units(text: str) -> list[str]:
    """Coarse word units (Latin words + Thai runs) for title heuristics."""
    return latin_words(text, minimum=1) + thai_runs(text)


def content_terms(text: str, *, n: int = THAI_NGRAM_SIZE) -> list[str]:
    """All content units (Latin words + Thai n-grams), deduplicated in order.

    This is the query side of navigation: a question and a page live in the
    same unit space, so overlap between the two means real topical overlap.
    """
    terms: list[str] = []
    for term in latin_words(text):
        if term not in terms:
            terms.append(term)
    for term in thai_ngram_counts(text, n):
        if term not in terms:
            terms.append(term)
    return terms


def content_term_set(text: str, *, n: int = THAI_NGRAM_SIZE) -> set[str]:
    """Set form of :func:`content_terms` for the document/page side."""
    return set(content_terms(text, n=n))


def salient_terms(text: str, *, limit: int = 12, n: int = THAI_NGRAM_SIZE) -> list[str]:
    """Most frequent content terms (Latin words + Thai n-grams), top ``limit``.

    Interlinks and salient-term scoring use this. Latin and Thai share one
    frequency ranking so a bilingual page contributes both signals; on a
    single-language page the behavior matches the previous Latin-only builder.
    """
    counts: Counter[str] = Counter(latin_words(text, minimum=4))
    counts.update(thai_ngram_counts(text, n))
    return [term for term, _ in counts.most_common(limit)]


# --- Word-level Thai units -------------------------------------------------
# The n-gram functions above are the *retrieval* unit space: they keep a
# question and a page in a shared overlapping space, which is what navigation
# and dense retrieval need. But n-gram fragments (``งานน``, ``นนี้``) are not
# readable words, so they make poor *article-graph nodes*. The node/concept
# layer therefore segments Thai into real words instead, using a committed
# word list and forward-maximum-matching — a dependency-free, deterministic,
# offline replacement for a word-segmentation package. The word list ships with
# the repo (see ``wiki/corpus/thai_words.txt``), so no runtime dependency and no
# model download are required, and the article baseline pins the output.

_CORPUS_WORDLIST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "corpus", "thai_words.txt")
_MAX_WORD_LEN = 15
_wordlist_cache: frozenset[str] | None = None


def _load_thai_wordlist() -> frozenset[str]:
    """Load the committed Thai word list once (empty if the file is missing).

    Returning an empty set rather than raising keeps the module importable in a
    bare checkout that lacks the corpus file: word-level Thai units then simply
    fall back to no Thai words, and Latin terms still become nodes.
    """
    global _wordlist_cache
    if _wordlist_cache is None:
        words: set[str] = set()
        try:
            with open(_CORPUS_WORDLIST, encoding="utf-8") as handle:
                for line in handle:
                    word = line.strip()
                    if len(word) >= 2 and not word.isdigit():
                        words.add(word)
        except OSError:
            pass
        _wordlist_cache = frozenset(words)
    return _wordlist_cache


def _fmm_segment(run: str, wordlist: frozenset[str]) -> list[str]:
    """Split one contiguous Thai run into words via forward-maximum-matching.

    Greedily take the longest wordlist entry at each position; on a miss, emit a
    single character (an OOV run of unknown characters). Deterministic and
    order-independent.
    """
    words: list[str] = []
    i = 0
    length = len(run)
    while i < length:
        longest = 0
        for size in range(min(_MAX_WORD_LEN, length - i), 1, -1):
            if run[i : i + size] in wordlist:
                longest = size
                break
        if longest:
            words.append(run[i : i + longest])
            i += longest
        else:
            words.append(run[i])
            i += 1
    return words


def thai_words(text: str) -> list[str]:
    """Segmented Thai words (real words, not n-grams), stop words removed.

    Latin words and punctuation are ignored here; :func:`content_words` combines
    the Latin and Thai sides. Words in ``THAI_STOP_WORDS`` and single characters
    (OOV residue) are dropped so the result is a list of candidate content words.
    """
    wordlist = _load_thai_wordlist()
    if not wordlist:
        return []
    words: list[str] = []
    for run in THAI_RUN.findall(text):
        for word in _fmm_segment(run, wordlist):
            # Word-list words are always >=2 chars, so a 1-char result is OOV
            # residue (an unmatched glyph, e.g. a Thai numeral) — drop it.
            if len(word) < 2 or word in THAI_STOP_WORDS or word in words:
                continue
            words.append(word)
    return words


def content_words(text: str) -> list[str]:
    """Word-level content units (Latin words + segmented Thai words), in order.

    The *node/concept* unit space: real words an article can be named for, unlike
    :func:`content_terms` which is the n-gram retrieval space. Latin words use
    the same stop-word filter as elsewhere; Thai words use
    :data:`THAI_STOP_WORDS`.
    """
    words: list[str] = []
    for word in latin_words(text):
        if word not in words:
            words.append(word)
    for word in thai_words(text):
        if word not in words:
            words.append(word)
    return words

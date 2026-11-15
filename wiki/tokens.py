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

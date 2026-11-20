"""Synthesize meaningful wiki *articles* from a document's pages.

The old wiki exposed one card per source chunk. This module turns the chunk
pages into a small set of **articles about the document's important concepts**:

1. **Concepts** — salient terms that recur across at least two pages (the
   document's actual topics, e.g. "skill", "reinforcement learning").
2. **Articles** — for each concept, an LLM-written Markdown article that
   synthesizes the concept's findings, methodology, and related claims across
   its source pages, citing them with ``[S1]``-style markers that map back to
   real PDF pages. A "Document overview" article synthesizes the whole paper.
3. **Links** — each article links to its closest related articles (shared
   source pages + shared terms), and backlinks are the reverse, so the article
   set forms a semantic knowledge graph.

The LLM is optional at runtime: if it is unavailable or a call fails, a
deterministic fallback still assembles a citable Markdown article from the
source sentences, so the wiki is always populated and testable.
"""

import hashlib
import os
import re
from collections.abc import Callable
from typing import Any

try:
    from .llm_client import LLMServiceError, call_llm
    from .tokens import content_words
except (ImportError, ValueError):
    from llm_client import LLMServiceError, call_llm  # type: ignore
    from tokens import content_words  # type: ignore

Page = dict[str, Any]

# How many concept articles to synthesize (plus the overview article).
# Bounded to keep the one-time synthesis cost (a few LLM calls) reasonable.
MAX_ARTICLES = 6
# A concept must appear on at least this many pages to deserve its own article.
MIN_CONCEPT_PAGES = 2
# Source passages attached to a single article (bound prompt size + cost).
MAX_SOURCES_PER_ARTICLE = 6
# Cap each source excerpt so prompts stay bounded and highlights stay tight.
EXCERPT_CHARS = 240
# Each article links to at most this many related articles.
MAX_ARTICLE_LINKS = 5
# A "term" that is a Thai n-gram is not a clean title; the LLM writes the
# real title. Keep the raw key only as a stable id + fallback.
_THAI_RUN = re.compile("[฀-๿]{4,}")

SynthFn = Callable[[], str]

_OVERVIEW_ID = "overview"

_ARTICLE_INSTRUCTIONS = """You are writing a precise, encyclopedic reference article for a document knowledge base.
Rules:
- Synthesize only from the numbered source passages supplied. Do not invent facts.
- Write in the primary language of the source passages (English if English, Thai if Thai). Keep model names, acronyms, and numbers exactly as in the sources.
- Cite every factual claim with its source marker, e.g. [S1], immediately after the claim. Only use markers for sources that were provided.
- Structure: a short lead paragraph, then 1-3 Markdown sections with a "### " heading each. 2-5 sentences per section. No tables.
- Output strictly in this format, nothing before or after:
TITLE: <one clear line naming the article's concept>
SUMMARY: <one or two sentences that stand alone>
<the Markdown body>"""


def _is_thai(text: str) -> bool:
    return bool(re.search("[฀-๿]", text))


def _excerpt(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= EXCERPT_CHARS:
        return text
    cut = text[:EXCERPT_CHARS].rsplit(" ", 1)[0]
    return cut + "…"


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text).strip())
    return [p for p in (part.strip() for part in parts) if len(p) >= 25]


def _digit_ratio(text: str) -> float:
    """Fraction of letter-or-digit characters that are digits, any script.

    Latin and Thai letters are both counted, so the ratio is the same signal in
    either language. Prose sits near 0 (digits only in dates/refs); tables and
    figure axes sit far higher (the value is the point of the chunk).
    """
    letters = len(re.findall(r"[A-Za-z฀-๛]", text))
    digits = len(re.findall(r"[0-9]", text))
    if letters + digits == 0:
        return 0.0
    return digits / (letters + digits)


# A chunk is a table/figure once digits are >=12% of its letter+digit characters.
# Measured: prose pages max out around 0.08 (English) / 0.05 (Thai); real table
# and figure chunks range 0.15-0.63. 0.12 sits in the clear gap between them.
_TABLE_DIGIT_RATIO = 0.12
_MIN_PROSE_LETTERS = 20


def _is_table_heavy(text: str) -> bool:
    """True when a chunk is dominated by numbers (a table/figure), not prose.

    Tables and figures extract as runs of bare values (``+22.83 +3.77 -1.70``)
    with few real words. Such chunks are poor article material: as *concepts*
    their header cells (``error``, ``user``, ``webshop``) become fake salient
    terms, and as *sources* they turn an article into a wall of numbers.

    Language-agnostic: letters from either script count as prose, so a Thai
    prose page is never mistaken for a table, while an English table (many
    digits) is still caught.
    """
    if len(re.findall(r"[A-Za-z฀-๛]", text)) < _MIN_PROSE_LETTERS:
        return True  # too little prose in any language
    return _digit_ratio(text) >= _TABLE_DIGIT_RATIO


def _is_acceptable_body(body: str) -> bool:
    """Guard for LLM output: enough real prose (any language), not number-heavy."""
    if len(re.findall(r"[A-Za-z฀-๛]", body)) < 120:
        return False
    return not _is_table_heavy(body)


def _is_number_heavy_sentence(sentence: str) -> bool:
    """True for a single sentence that is a figure axis/table row, not prose.

    Stricter than the chunk-level check: a sentence is flagged only when it
    has several digits *and* they dominate it, so a prose sentence that merely
    cites a few numbers (e.g. "reaches 48.63% and 32.25%") is kept.
    """
    digits = len(re.findall(r"[0-9]", sentence))
    if digits < 5:
        return False
    return _digit_ratio(sentence) >= 0.40


def _concept_rank(term: str) -> int:
    # Prefer short, clean Latin terms over long Thai n-grams as concept keys.
    return (1 if _THAI_RUN.search(term) else 0, len(term))


def _title_hits(term: str, page_indexes: list[int], pages: list[Page]) -> int:
    """How many of a term's pages carry it as a whole word in their title.

    A page title is the strongest signal of what the page is about (the strategy
    the whole wiki is built on), so a term that *names* pages is a better concept
    than one that merely repeats in their body. This is what separates a real
    topic (``skill`` appears in page titles) from a generic function word
    (``same``, ``across`` appears nowhere as a title).
    """
    # Compile case-insensitive: the flag must be baked in at compile time. (The
    # previous code passed ``re.IGNORECASE`` to ``pattern.search(title, ...)`` —
    # where that argument is the *start offset*, not a flag — so the match was
    # case-sensitive and also skipped the first two characters, under-counting
    # title prominence for most terms.)
    pattern = re.compile(r"(?<![A-Za-z])" + re.escape(term) + r"(?![A-Za-z])", re.IGNORECASE)
    hits = 0
    for index in page_indexes:
        title = str(pages[index].get("title", ""))
        if term.isascii():
            if pattern.search(title):
                hits += 1
        elif term in title:
            hits += 1
    return hits


def _evidence_signature(term: str, page_sentences: list[str]) -> set[str]:
    """Normalized set of the sentences that ground a concept (mention the term).

    A concept's *evidence* is the set of passages that actually talk about it.
    Two concepts with the same evidence would yield near-identical articles, so
    the evidence set is what distinguishes one real topic from another (see
    :func:`_group_concepts`). Normalized (whitespace-collapsed, casefolded,
    truncated) so a trivial rephrase or citation marker can't break equality.
    """
    sig: set[str] = set()
    for sentence in page_sentences:
        if _is_number_heavy_sentence(sentence):
            continue
        if _mentions_term(sentence, term):
            sig.add(re.sub(r"\s+", " ", sentence).strip().casefold()[:80])
    return sig


def _group_concepts(pages: list[Page]) -> list[dict[str, Any]]:
    """Return concepts (word -> the pages that mention it), strongest first.

    A concept is a real content word (Latin word or segmented Thai word) that
    recurs across pages, so the article-graph nodes are the document's actual
    topics rather than retrieval n-gram fragments. Frequency is counted over
    prose pages only: table/figure chunks would otherwise promote their header
    cells (``error``, ``user``, ``table``) into fake concepts just because the
    same cells repeat across many rows.

    Concepts are ranked by title-prominence first (a page's title is the
    strongest signal of its topic), then by page frequency, then by term
    cleanliness, then filtered for **distinctness**: a candidate is dropped when
    it is a morphological variant of a stronger kept term (``ประเมิน`` inside
    ``การประเมิน``) or when every sentence grounding it also grounds a stronger
    kept concept. The second rule is what keeps the nodes distinct *topics*
    rather than a cluster of co-occurring generic words (``งาน`` "work",
    ``ชุด`` "set") that all ride on the same shared abstract sentence — and it
    is the same near-duplicate condition the article evaluator's
    ``duplicate_concept_rate`` gate measures, applied preventively.
    """
    term_pages: dict[str, list[int]] = {}
    for index, page in enumerate(pages):
        if _is_table_heavy(str(page.get("text", ""))):
            continue
        seen: set[str] = set()
        for term in content_words(str(page.get("title", "")) + " " + str(page.get("text", ""))):
            if term in seen:
                continue
            seen.add(term)
            term_pages.setdefault(term, []).append(index)

    concepts: list[dict[str, Any]] = []
    for term, indices in term_pages.items():
        if len(indices) < MIN_CONCEPT_PAGES:
            continue
        page_sentences: list[str] = []
        for i in sorted(indices):
            if _is_table_heavy(str(pages[i].get("text", ""))):
                continue
            page_sentences.extend(_sentences(str(pages[i].get("text", ""))))
        concepts.append(
            {
                "term": term,
                "page_indexes": sorted(indices),
                "count": len(indices),
                "title_hits": _title_hits(term, sorted(indices), pages),
                "page_sentences": page_sentences,
            }
        )
    # Strongest concepts first: most title-prominent, then most frequent, then
    # short/clean terms, then alpha.
    concepts.sort(key=lambda c: (-c["title_hits"], -c["count"], _concept_rank(c["term"]), c["term"]))
    # Collapse near-duplicate concepts (same backing pages), then drop concepts
    # that are not distinct from a stronger kept one (morphological variants and
    # evidence-identical co-occurring words).
    distinct = _dedupe_concepts(concepts)
    kept = _distinct_concepts(distinct)
    # Drop the internal helper before returning.
    for concept in kept:
        concept.pop("page_sentences", None)
    return kept[:MAX_ARTICLES]


def _distinct_concepts(concepts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep only concepts that add a distinct topic over the stronger ones.

    ``concepts`` must be strongest-first. Two rules, both language-agnostic:

    - **Morphological** — a term that is a proper substring of a kept term
      (``ประเมิน`` ⊂ ``การประเมิน``) is a fragment of that topic, not a new one.
    - **Evidence** — a concept whose grounding sentences are all already
      covered by a kept concept re-says that topic; it would yield a
      near-identical article, which is the failure ``duplicate_concept_rate``
      exists to catch. A concept that grounds in a *different* sentence is kept,
      even if it co-occurs with the kept one elsewhere.
    """
    kept: list[dict[str, Any]] = []
    kept_sigs: list[set[str]] = []
    for concept in concepts:
        term = concept["term"]
        if any(term != other["term"] and term in other["term"] for other in kept):
            continue
        sig = _evidence_signature(term, concept["page_sentences"])
        if sig and any(sig <= existing for existing in kept_sigs):
            continue
        kept.append(concept)
        kept_sigs.append(sig)
    return kept


def _dedupe_concepts(concepts: list[dict[str, Any]], *, jaccard: float = 0.7) -> list[dict[str, Any]]:
    """Drop a concept whose page set is nearly identical to one already kept.

    ``concepts`` must be strongest-first so the most frequent term survives. Two
    concepts backed by the same pages would yield near-identical articles, so the
    weaker one is dropped.
    """
    kept: list[dict[str, Any]] = []
    for concept in concepts:
        pages_here = set(concept["page_indexes"])
        duplicate = False
        for other in kept:
            pages_other = set(other["page_indexes"])
            union = pages_here | pages_other
            if union and len(pages_here & pages_other) / len(union) >= jaccard:
                duplicate = True
                break
        if not duplicate:
            kept.append(concept)
    return kept


def _select_sources(pages: list[Page], page_indexes: list[int]) -> list[dict[str, Any]]:
    """Pick the best source passages for an article, in document order.

    Table/figure chunks are skipped when prose is available, so an article is
    grounded in sentences rather than a wall of bare numbers.
    """
    def _source(index: int) -> dict[str, Any]:
        page = pages[index]
        return {
            "page_number": int(page.get("page_number", 0)),
            "chunk_index": int(page.get("chunk_index", 0)),
            "excerpt": _excerpt(str(page.get("text", ""))),
        }

    prose_indexes = [i for i in page_indexes if not _is_table_heavy(str(pages[i].get("text", "")))]
    # Fall back to the raw order only if every page is a table/figure.
    indexes = prose_indexes or list(page_indexes)
    sources = [_source(index) for index in indexes[:MAX_SOURCES_PER_ARTICLE]]
    return sources


def _prompt(term: str, sources: list[dict[str, Any]], *, overview: bool = False) -> str:
    lines: list[str] = []
    focus = (
        "the document as a whole: its topic, approach, and main findings"
        if overview
        else f"the concept '{term}' across the document: what it is, how it is used, and the key findings"
    )
    lines.append(f"Write an article about {focus}.")
    lines.append("")
    for position, source in enumerate(sources, start=1):
        lines.append(f"[S{position}] (page {source['page_number']}): {source['excerpt']}")
    return "\n".join(lines)


def _parse_article(text: str, fallback_title: str) -> tuple[str, str, str]:
    """Split the LLM output into (title, summary, markdown_body)."""
    title = fallback_title
    summary = ""
    body = text
    title_match = re.search(r"^TITLE:\s*(.+)$", text, re.MULTILINE)
    summary_match = re.search(r"^SUMMARY:\s*(.+)$", text, re.MULTILINE)
    if title_match:
        title = title_match.group(1).strip()
    if summary_match:
        summary = summary_match.group(1).strip()
    # The body is everything after the SUMMARY line (if present).
    if summary_match:
        body = text[summary_match.end():].strip()
    if not body:
        body = text
    body = re.sub(r"^TITLE:.*$", "", body, flags=re.MULTILINE).strip()
    body = re.sub(r"^SUMMARY:.*$", "", body, flags=re.MULTILINE).strip()
    if not summary:
        first = body.split("\n", 1)[0].strip()
        summary = first if len(first) >= 20 else (title or "Article")
    if not title:
        title = fallback_title or "Untitled"
    return title, summary, body


def _mentions_term(sentence: str, term: str) -> bool:
    """True when a sentence references the concept term (whole word, any case)."""
    if not term or not term.strip():
        return True
    if term.isascii():
        return re.search(r"(?<![A-Za-z])" + re.escape(term) + r"(?![A-Za-z])", sentence, re.IGNORECASE) is not None
    return term in sentence


def _fallback_article(
    term: str,
    sources: list[dict[str, Any]],
    pages: list[Page],
    page_indexes: list[int],
    *,
    overview: bool = False,
    concept_terms: list[str] | None = None,
) -> tuple[str, str, str]:
    """Deterministic article when the LLM is unavailable.

    Only prose pages are mined for sentences (table/figure chunks are skipped),
    and a final guard demotes a number-dominated result to a clean stub. Sentences
    are collected concept-aware: those that actually mention the term come first,
    so a weak term (present on many pages) is grounded in *its own* passages
    rather than the shared introduction, which is what made near-duplicate
    concept articles.

    On top of that, the concept's on-topic sentences are ordered most-*specific*
    first: a sentence that mentions the term together with the fewest other
    selected topics is the best statement of *this* concept. Without this, every
    concept in a dense document leads with the one shared sentence (often the
    abstract) that names all of them, so the articles look alike.
    """
    title = "Document overview" if overview else term
    co_terms = [t for t in (concept_terms or []) if t and t != term]

    def _specificity(sentence: str) -> int:
        """How many other selected topics this sentence also mentions (lower = more specific)."""
        if not co_terms:
            return 0
        return sum(1 for t in co_terms if _mentions_term(sentence, t))

    mention: list[tuple[int, int, str]] = []
    other: list[tuple[int, str]] = []
    for index in page_indexes:
        text = str(pages[index].get("text", ""))
        if _is_table_heavy(text):
            continue
        clean = [s for s in _sentences(text) if not _is_number_heavy_sentence(s)][:2]
        for sentence in clean:
            marker = [s for s in sources if s["chunk_index"] == int(pages[index].get("chunk_index", 0))]
            suffix = f" [S{1 + sources.index(marker[0])}]" if marker else ""
            if _mentions_term(sentence, term):
                mention.append((index, _specificity(sentence), sentence + suffix))
            else:
                other.append((index, sentence + suffix))

    # Concept articles lead with the most specific on-topic sentence, then the
    # rest in document order, then context; the overview's term is empty so every
    # sentence is "on-topic" and this is just the document-order lead sentences.
    mention.sort(key=lambda item: (item[1], item[0]))
    ordered = [sentence for _index, _specific, sentence in mention] + [sentence for _index, sentence in other]
    ordered = ordered[:8]

    unique: list[str] = []
    seen: set[str] = set()
    for sentence in ordered:
        key = sentence.lower()[:48]
        if key not in seen:
            seen.add(key)
            unique.append(sentence)
    body = "\n\n".join(unique[:6]) or "The document does not provide enough detail for this article yet."
    if not _is_acceptable_body(body):
        body = f"{title} is discussed across the document; see the cited sources for the supporting passages."
    lead = unique[0].split(" [S")[0] if unique else title
    summary = lead if len(lead) >= 20 else title
    return title, summary, body


def _build_article(
    article_id: str,
    term: str,
    pages: list[Page],
    page_indexes: list[int],
    synth: SynthFn | None,
    *,
    overview: bool = False,
    concept_terms: list[str] | None = None,
) -> dict[str, Any]:
    sources = _select_sources(pages, page_indexes)
    title, summary, body = (term, term, "")
    def fallback():
        return _fallback_article(term, sources, pages, page_indexes, overview=overview, concept_terms=concept_terms)
    if synth is not None:
        try:
            text = synth()
            title, summary, body = _parse_article(text, fallback_title=term if not overview else "Document overview")
            # Reject empty shells ("###") and number-dominated bodies: fall back
            # to deterministic prose rather than persisting an unusable article.
            if not _is_acceptable_body(body):
                title, summary, body = fallback()
        except LLMServiceError:
            title, summary, body = fallback()
        except Exception:
            title, summary, body = fallback()
    else:
        title, summary, body = fallback()
    return {
        "article_id": article_id,
        "term": term,
        "title": title,
        "summary": summary,
        "markdown": body,
        "sources": sources,
        "overview": overview,
        "_source_keys": {f"{s['page_number']}:{s['chunk_index']}" for s in sources},
        # Union of the concept's prose-page terms (not just the first page), so
        # relatedness reflects the whole concept, not one arbitrary chunk.
        "_terms": {
            str(t)
            for index in page_indexes
            if not _is_table_heavy(str(pages[index].get("text", "")))
            for t in pages[index].get("terms", [])
        },
    }


def _relatedness(a: dict[str, Any], b: dict[str, Any]) -> float:
    shared_sources = len(a["_source_keys"] & b["_source_keys"])
    shared_terms = len(a["_terms"] & b["_terms"])
    return shared_sources * 2.0 + shared_terms


def _link_articles(articles: list[dict[str, Any]]) -> None:
    """Attach `links` (forward) and `backlinks` (reverse) by relatedness."""
    for article in articles:
        article["links"] = []
        article["backlinks"] = []
    for article in articles:
        scored = sorted(
            (
                (other, _relatedness(article, other))
                for other in articles
                if other["article_id"] != article["article_id"]
            ),
            key=lambda pair: (-pair[1], pair[0]["title"]),
        )
        article["links"] = [other["article_id"] for other, score in scored[:MAX_ARTICLE_LINKS] if score > 0]
    for article in articles:
        for target_id in article["links"]:
            next(
                (other for other in articles if other["article_id"] == target_id),
                None,
            )["backlinks"].append(article["article_id"])


def _slug(term: str) -> str:
    """A stable, unique article id for a concept word.

    Latin words become a readable slug (``reinforcement-learning``). Non-Latin
    words (segmented Thai) have no ASCII form, so they get a deterministic id
    derived from the word itself — stable across runs and distinct per word, so
    two Thai concepts no longer collapse to the same generic ``concept`` id. The
    id is only an internal key (React key / link target / store PK); the human
    label is the concept word itself (``term`` / LLM ``title``), not the id.
    """
    slug = re.sub(r"[^0-9A-Za-z]+", "-", term.lower()).strip("-")
    if slug:
        return slug[:48]
    if term:
        digest = hashlib.sha1(term.encode("utf-8")).hexdigest()[:8]
        return f"th-{digest}"
    return "concept"


def synthesize_articles(pages: list[Page], *, llm_enabled: bool = True) -> list[dict[str, Any]]:
    """Build the article list for a document from its chunk pages.

    ``llm_enabled`` False (or a failing/missing LLM) forces the deterministic
    fallback, which is what the test suite exercises.
    """
    if not pages:
        return []

    def _make_synth(term: str, page_indexes: list[int], *, overview: bool) -> SynthFn | None:
        if not llm_enabled:
            return None
        sources = _select_sources(pages, page_indexes)
        prompt = _prompt(term, sources, overview=overview)
        temperature = float(os.getenv("LLM_TEMPERATURE", "0.3"))
        max_tokens = int(os.getenv("LLM_MAX_OUTPUT_TOKENS", "4096"))
        return lambda: call_llm(
            instructions=_ARTICLE_INSTRUCTIONS,
            prompt=prompt,
            temperature=temperature,
            max_output_tokens=max_tokens,
        ).text

    articles: list[dict[str, Any]] = []
    # Overview first: the document-level article.
    all_indexes = list(range(len(pages)))
    articles.append(_build_article(_OVERVIEW_ID, "", pages, all_indexes, _make_synth("", all_indexes, overview=True), overview=True))

    concepts = _group_concepts(pages)
    # All selected topic terms, so each concept's fallback can lead with the
    # sentence where it is most specific (fewest co-occurring selected topics).
    concept_terms = [concept["term"] for concept in concepts]
    for concept in concepts:
        if len(articles) >= MAX_ARTICLES + 1:
            break
        article_id = _slug(concept["term"])
        if any(a["article_id"] == article_id for a in articles):
            article_id = f"{article_id}-{len(articles)}"
        articles.append(_build_article(article_id, concept["term"], pages, concept["page_indexes"], _make_synth(concept["term"], concept["page_indexes"], overview=False), concept_terms=concept_terms))

    _link_articles(articles)
    # Drop internal helpers before returning.
    for article in articles:
        article.pop("_source_keys", None)
        article.pop("_terms", None)
    return articles

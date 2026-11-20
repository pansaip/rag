"use client";

import { useMemo, useState } from "react";
import { AnswerPresentation } from "@/lib/answer_presentation";
import { articleCitations } from "@/lib/citations";
import { matchesQuery } from "@/lib/article_search";
import type { AnswerCitation, DocumentWiki, WikiArticle } from "@/lib/api";

// The redesigned "Built wiki" reader: a searchable directory of synthesized
// articles on the left, and the selected article rendered as Markdown on the
// right, with clickable PDF citations, "See also" internal links, backlinks,
// and a per-source citation list.

function ArticleLinkChip({ label, onClick }: { label: string; onClick: () => void }) {
  return (
    <button
      type="button"
      onClick={onClick}
      className="answer-thai max-w-full truncate rounded-full border border-[#cfdacf] bg-[#f4f8f4] px-2.5 py-1 text-[11px] font-medium text-[#315a3d] transition hover:bg-[#e8f1e8]"
      title={label}
    >
      {label}
    </button>
  );
}

export function WikiArticleView({
  wiki,
  filename,
  activeArticleId,
  onSelectArticle,
  onCitationClick,
}: {
  wiki: DocumentWiki;
  filename: string;
  activeArticleId: string;
  onSelectArticle: (articleId: string) => void;
  onCitationClick: (citation: AnswerCitation) => void;
}) {
  const [query, setQuery] = useState("");
  const articles = wiki.articles;
  const byId = useMemo(() => new Map(articles.map((article) => [article.article_id, article])), [articles]);

  const active = byId.get(activeArticleId) ?? articles[0] ?? null;
  const filtered = articles.filter((article) => matchesQuery(article, query));

  const citations = useMemo(
    () => (active ? articleCitations(active.sources, wiki.document_id, filename) : []),
    [active, wiki.document_id, filename],
  );

  if (articles.length === 0) {
    return (
      <div className="rounded-xl border border-[#e7e8e2] bg-white p-6 text-sm text-[#777a73]">
        No articles yet for this document. The wiki is built from the document&rsquo;s concepts on first open.
      </div>
    );
  }

  const openArticle = (id: string) => onSelectArticle(id);
  const activeLinks = active ? active.links.map((id) => byId.get(id)).filter(Boolean) as WikiArticle[] : [];
  const activeBacklinks = active ? active.backlinks.map((id) => byId.get(id)).filter(Boolean) as WikiArticle[] : [];

  return (
    <div className="flex flex-col gap-4 md:flex-row">
      {/* Searchable directory */}
      <aside className="w-full shrink-0 md:w-64">
        <input
          type="search"
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          placeholder="Search articles…"
          aria-label="Search articles"
          className="w-full rounded-lg border border-[#d6ddd4] bg-white px-3 py-2 text-xs text-[#4a4e47] outline-none focus:border-[#93ad98] focus:ring-2 focus:ring-[#dce9de]"
        />
        <nav className="mt-2 max-h-[52vh] space-y-1 overflow-y-auto pr-1 md:max-h-[62vh]" aria-label="Article directory">
          {filtered.length === 0 && <p className="px-1 py-2 text-[11px] text-[#9a9c96]">No articles match &ldquo;{query}&rdquo;.</p>}
          {filtered.map((article) => {
            const isActive = article.article_id === active?.article_id;
            return (
              <button
                key={article.article_id}
                type="button"
                onClick={() => openArticle(article.article_id)}
                aria-current={isActive ? "true" : undefined}
                className={`answer-thai w-full rounded-lg border px-3 py-2 text-left transition ${
                  isActive ? "border-[#9bb29d] bg-[#eef4ee] shadow-[inset_2px_0_0_#3a6b4f]" : "border-transparent hover:bg-[#f4f6f2]"
                }`}
              >
                <span className="flex items-center gap-1.5">
                  <span className="text-[12px] font-medium leading-5 text-[#30332f]">{article.title || article.term || "Untitled"}</span>
                </span>
                <span className="mt-0.5 block truncate text-[10px] text-[#858781]">
                  {article.overview ? "Document overview" : `${article.sources.length} source${article.sources.length === 1 ? "" : "s"}`}
                </span>
              </button>
            );
          })}
        </nav>
      </aside>

      {/* Article reader */}
      {active && (
        <article className="min-w-0 flex-1 rounded-xl border border-[#e7e8e2] bg-white p-5 shadow-[0_2px_10px_rgba(24,35,25,0.025)]">
          <p className="text-[11px] uppercase tracking-[0.12em] text-[#9a9c96]">{active.overview ? "Overview" : "Concept"}</p>
          <h3 className="answer-thai mt-1 break-words text-xl font-semibold leading-7 text-[#282a27]">{active.title || "Untitled"}</h3>
          {active.summary && <p className="answer-thai mt-2 text-sm leading-6 text-[#555a52]">{active.summary}</p>}

          {activeLinks.length > 0 && (
            <div className="mt-4">
              <p className="text-[10px] font-semibold uppercase tracking-wide text-[#9a9c96]">See also</p>
              <div className="mt-1.5 flex flex-wrap gap-1.5">
                {activeLinks.map((link) => (
                  <ArticleLinkChip key={link.article_id} label={link.title || link.term || link.article_id} onClick={() => openArticle(link.article_id)} />
                ))}
              </div>
            </div>
          )}

          <div lang="th" spellCheck={false} className="answer-thai mt-4 border-t border-[#edeee9] pt-4">
            <AnswerPresentation answer={active.markdown} citations={citations} onCitationClick={onCitationClick} />
          </div>

          {activeBacklinks.length > 0 && (
            <div className="mt-5 border-t border-[#edeee9] pt-4">
              <p className="text-[10px] font-semibold uppercase tracking-wide text-[#9a9c96]">Referenced by</p>
              <div className="mt-1.5 flex flex-wrap gap-1.5">
                {activeBacklinks.map((link) => (
                  <ArticleLinkChip key={link.article_id} label={link.title || link.term || link.article_id} onClick={() => openArticle(link.article_id)} />
                ))}
              </div>
            </div>
          )}

          {active.sources.length > 0 && (
            <div className="mt-5 border-t border-[#edeee9] pt-4">
              <p className="text-[10px] font-semibold uppercase tracking-wide text-[#9a9c96]">Sources</p>
              <ul className="mt-2 space-y-2">
                {active.sources.map((source, index) => (
                  <li key={`${source.page_number}-${source.chunk_index}-${index}`} className="rounded-lg bg-[#f7f8f5] p-2.5">
                    <div className="flex items-start justify-between gap-3">
                      <p className="answer-thai min-w-0 text-[11px] leading-5 text-[#62675f]">{source.excerpt || "No excerpt captured for this source."}</p>
                      <button
                        type="button"
                        onClick={() => onCitationClick({
                          source_id: `S${index + 1}`,
                          document_id: wiki.document_id,
                          filename,
                          page_number: source.page_number,
                          excerpt: source.excerpt,
                        })}
                        className="shrink-0 rounded-md border border-[#cfdacf] bg-white px-2 py-1 text-[11px] font-semibold text-[#315a3d] transition hover:bg-[#eef4ee]"
                      >
                        Page {source.page_number}
                      </button>
                    </div>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </article>
      )}
    </div>
  );
}

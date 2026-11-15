"use client";

import type { DocumentWiki, WikiPage } from "@/lib/api";

// Maps a page's stored link targets (chunk_index values) to page numbers so a
// click can jump to that page's card on this same view.
function linkTargetsOf(page: WikiPage, allPages: WikiPage[]): number[] {
  const byChunk = new Map(allPages.map((p) => [p.chunk_index, p.page_number]));
  const targets: number[] = [];
  for (const chunkIndex of page.links) {
    const targetPage = byChunk.get(chunkIndex);
    if (targetPage !== undefined && targetPage !== page.page_number && !targets.includes(targetPage)) {
      targets.push(targetPage);
    }
  }
  return targets;
}

function scrollToPage(pageNumber: number) {
  document.getElementById(`wiki-page-${pageNumber}`)?.scrollIntoView({ behavior: "smooth", block: "start" });
}

export function WikiPageView({ wiki }: { wiki: DocumentWiki }) {
  if (wiki.pages.length === 0) {
    return (
      <div className="rounded-xl border border-[#e7e8e2] bg-white p-6 text-sm text-[#777a73]">
        This document has no wiki pages yet. Re-upload it to build the wiki.
      </div>
    );
  }

  return (
    <div className="space-y-4">
      <p className="text-xs text-[#858781]">
        {wiki.page_count} interlinked page{wiki.page_count === 1 ? "" : "s"} · click a link to jump to that page
      </p>
      {wiki.pages.map((page) => {
        const links = linkTargetsOf(page, wiki.pages);
        return (
          <article
            key={page.chunk_index}
            id={`wiki-page-${page.page_number}`}
            className="scroll-mt-4 rounded-xl border border-[#e7e8e2] bg-white p-4 shadow-[0_2px_10px_rgba(24,35,25,0.025)]"
          >
            <div className="flex items-start justify-between gap-3">
              <div className="min-w-0">
                <p className="text-[11px] uppercase tracking-[0.12em] text-[#9a9c96]">Page {page.page_number}</p>
                <h3 className="answer-thai mt-0.5 break-words text-base font-semibold text-[#2f332f]">{page.title || "Untitled"}</h3>
              </div>
              {links.length > 0 && (
                <div className="flex shrink-0 flex-wrap justify-end gap-1.5">
                  {links.map((target) => (
                    <button
                      key={target}
                      type="button"
                      onClick={() => scrollToPage(target)}
                      className="rounded-full border border-[#cfdacf] bg-[#f4f8f4] px-2.5 py-1 text-[11px] font-medium text-[#315a3d] transition hover:bg-[#e8f1e8]"
                    >
                      → p{target}
                    </button>
                  ))}
                </div>
              )}
            </div>

            {page.summary && (
              <p className="answer-thai mt-2 text-sm text-[#4a4e47]">{page.summary}</p>
            )}

            {page.terms.length > 0 && (
              <div className="mt-3 flex flex-wrap gap-1.5">
                {page.terms.map((term) => (
                  <span key={term} className="rounded-md bg-[#eef0ec] px-2 py-0.5 text-[11px] text-[#5b5f58]">{term}</span>
                ))}
              </div>
            )}
          </article>
        );
      })}
    </div>
  );
}

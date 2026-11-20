import type { WikiArticle } from "./api";

// Directory search over the synthesized articles. Matches the query's
// whitespace-split terms (AND) against the article's title, concept term, and
// summary, case-insensitively. A blank query matches everything.
export function matchesQuery(article: WikiArticle, query: string): boolean {
  const q = query.trim().toLowerCase();
  if (!q) return true;
  const haystack = `${article.title} ${article.term} ${article.summary}`.toLowerCase();
  return q.split(/\s+/).every((part) => haystack.includes(part));
}

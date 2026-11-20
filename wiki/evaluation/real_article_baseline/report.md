# LLM Wiki — Article & Graph Evaluation

- Articles: **4** (concepts: 3, edges: 6, citation markers: 18)

| Metric | Value | Detail |
|---|---:|---|
| article_count | 4 | articles in the set |
| overview_present | yes | document-level article |
| empty_body_rate | 0.000 | 0/4 — articles with < 40 letters |
| digit_heavy_body_rate | 0.000 | 0/4 — articles whose body digit ratio >= 0.12 |
| mean_digit_ratio | 0.021 | max 0.026 — digits / (digits + letters) over body |
| citation_marker_validity | 1.000 | 18/18 — [S#] markers pointing at a real source |
| cited_article_rate | 1.000 | 4/4 — articles with >= 1 valid citation marker |
| duplicate_concept_rate | 0.000 | 0/3 — concept articles near-identical to an earlier one |
| graph_edge_density | 1.000 | unique edges / 6 possible |
| graph_orphan_rate | 0.000 | 0/4 — articles with degree 0 |
| graph_link_consistency | 1.000 | 12/12 — links mirrored by a reciprocal backlink |
| graph_connected | yes | undirected single component |
| graph_max_degree | 6 | highest node degree |
| graph_min_degree | 6 | lowest node degree |

## Limitations

- Scores article shape and sanity (empties, number-dominance, citation validity, near-duplicate bodies) and graph structure; it does not judge factual correctness, completeness, or faithfulness of an article.
- digit_heavy_body_rate uses a fixed digit-ratio threshold; a legitimate numeric paper may exceed it and should be reviewed, not auto-failed.
- duplicate_concept_rate flags near-identical leading windows only; genuinely short concepts may collide without being wrong.
- graph metrics are computed on the undirected, de-duplicated edge set; edge density for a small single-document set is expected to be high.
- No LLM, Qdrant, or network is used; the input articles are supplied as-is.

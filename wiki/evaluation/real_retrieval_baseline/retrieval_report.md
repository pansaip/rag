# Offline RAG Evaluation: sea-lex-thai-llm-wiki-golden-v1

- Illustrative labels: **no**
- K: **10**
- Samples: **8 / 8** traces; **0** missing

| Metric | Value | Numerator / denominator | Evaluated cases | Missing labels |
|---|---:|---:|---:|---:|
| retrieval_hit_rate_at_k | N/A | 0 / 0 | 0 | 8 |
| chunk_recall_at_k | N/A | 0 / 0 | 0 | 8 |
| page_hit_rate_at_k | 1.000 | 7 / 7 | 7 | 1 |
| supporting_page_accuracy | N/A | 0 / 0 | 0 | 8 |
| citation_id_validity | N/A | 0 / 0 | 0 | 8 |
| answerability_accuracy | N/A | 0 / 0 | 0 | 8 |
| response_latency_ms | N/A | 0 supplied values | 0 | N/A |

## Limitations

- This evaluator does not score semantic answer correctness, completeness, or faithfulness.
- Answerability accuracy uses the explicitly supplied predicted_answerable trace label; it does not infer answerability from answer text.
- Chunk relevance uses document-scoped chunk_index labels; a page match is reported separately and is never counted as a chunk match.
- Illustrative example labels are not ground truth for arbitrary PDFs. Replace them with human-verified labels before interpreting scores.
- All metrics use supplied files only; the runner does not call an LLM or connect to Qdrant.
- Retrieval rows were collected from the already-running local API; collection used read-only endpoints, made no LLM request, and created no local Qdrant client.

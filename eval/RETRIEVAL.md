# RoleRadar retrieval evaluation

69 query × filter combinations (25 paraphrased queries × any / India / remote; combinations with < 10 relevant jobs skipped). Relevance = title in the intended role family. 95% bootstrap CIs.

| Retrieval | Precision@10 | nDCG@10 | MRR |
|---|---|---|---|
| bm25 | 0.552 (0.475-0.630) | 0.759 (0.696-0.818) | 0.680 (0.596-0.764) |
| dense | 0.442 (0.365-0.522) | 0.641 (0.562-0.718) | 0.569 (0.474-0.668) |
| hybrid | 0.596 (0.525-0.667) | 0.799 (0.742-0.853) | 0.749 (0.665-0.830) |

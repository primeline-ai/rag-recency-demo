# SciFact recency benchmark

Run date 2026-12-23. Synthetic reference date 2026-12-23.
Documents 5183, test queries 300, relevant pairs 339.
Model bge-m3, seed 7, Postgres 17.12 (Debian 17.12-1.pgdg13+1), pgvector 1.0.0.

Corpus younger than 30 days: 446 documents (0.0861).

| Method | Recency weight | Mean recall@10 | Mean nDCG@10 | mean_candidates | Empty | Error | Young hits | Total hits | Young hit share | Young corpus share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fts | 0.0 | 0.8112 | 0.6824 | 50.0000 | 0 | 0 | 276 | 3000 | 0.0920 | 0.0861 |
| fts | 0.3 | 0.8030 | 0.6732 | 50.0000 | 0 | 0 | 919 | 3000 | 0.3063 | 0.0861 |
| fts | 0.6 | 0.7468 | 0.3858 | 50.0000 | 0 | 0 | 1255 | 3000 | 0.4183 | 0.0861 |
| fts | 0.9 | 0.2322 | 0.1092 | 50.0000 | 0 | 0 | 1269 | 3000 | 0.4230 | 0.0861 |
| pgvector | 0.0 | 0.7834 | 0.6436 | 50.0000 | 0 | 0 | 248 | 3000 | 0.0827 | 0.0861 |
| pgvector | 0.3 | 0.7884 | 0.6412 | 50.0000 | 0 | 0 | 876 | 3000 | 0.2920 | 0.0861 |
| pgvector | 0.6 | 0.7192 | 0.3546 | 50.0000 | 0 | 0 | 1310 | 3000 | 0.4367 | 0.0861 |
| pgvector | 0.9 | 0.2073 | 0.0898 | 50.0000 | 0 | 0 | 1336 | 3000 | 0.4453 | 0.0861 |
| hybrid | 0.0 | 0.8451 | 0.6997 | 50.0000 | 0 | 0 | 249 | 3000 | 0.0830 | 0.0861 |
| hybrid | 0.3 | 0.8268 | 0.5880 | 50.0000 | 0 | 0 | 586 | 3000 | 0.1953 | 0.0861 |
| hybrid | 0.6 | 0.7783 | 0.3532 | 50.0000 | 0 | 0 | 1257 | 3000 | 0.4190 | 0.0861 |
| hybrid | 0.9 | 0.2346 | 0.1032 | 50.0000 | 0 | 0 | 1332 | 3000 | 0.4440 | 0.0861 |
| fts_rerank | 0.0 | 0.8278 | 0.6790 | 20.4867 | 0 | 0 | 241 | 2841 | 0.0848 | 0.0861 |
| fts_rerank | 0.3 | 0.8261 | 0.6729 | 20.4867 | 0 | 0 | 459 | 2841 | 0.1616 | 0.0861 |
| fts_rerank | 0.6 | 0.8103 | 0.4833 | 20.4867 | 0 | 0 | 561 | 2841 | 0.1975 | 0.0861 |
| fts_rerank | 0.9 | 0.6867 | 0.3261 | 20.4867 | 0 | 0 | 561 | 2841 | 0.1975 | 0.0861 |
| fts_top30 | 0.0 | 0.8112 | 0.6824 | 30.0000 | 0 | 0 | 276 | 3000 | 0.0920 | 0.0861 |
| fts_top30 | 0.3 | 0.8130 | 0.6810 | 30.0000 | 0 | 0 | 692 | 3000 | 0.2307 | 0.0861 |
| fts_top30 | 0.6 | 0.7829 | 0.4582 | 30.0000 | 0 | 0 | 794 | 3000 | 0.2647 | 0.0861 |
| fts_top30 | 0.9 | 0.6064 | 0.2434 | 30.0000 | 0 | 0 | 795 | 3000 | 0.2650 | 0.0861 |
| fts_rerank_nofloor | 0.0 | 0.8378 | 0.6827 | 30.0000 | 0 | 0 | 253 | 3000 | 0.0843 | 0.0861 |
| fts_rerank_nofloor | 0.3 | 0.8319 | 0.6694 | 30.0000 | 0 | 0 | 609 | 3000 | 0.2030 | 0.0861 |
| fts_rerank_nofloor | 0.6 | 0.8036 | 0.4003 | 30.0000 | 0 | 0 | 792 | 3000 | 0.2640 | 0.0861 |
| fts_rerank_nofloor | 0.9 | 0.5184 | 0.2129 | 30.0000 | 0 | 0 | 795 | 3000 | 0.2650 | 0.0861 |

## Exact cosine comparison

| Mean HNSW recall@10 vs NumPy | Empty | Error |
| ---: | ---: | ---: |
| 0.9947 | 0 | 0 |

Means include all test queries, with zero recall and nDCG for empty or errored searches. Mean candidates counts input candidates before recency ranking, including zero for empty or errored searches. Young hit share uses all returned top-10 positions and is N/A when no hits were returned. The exact comparison uses the unboosted HNSW ranking.

The fts_rerank method is a reimplementation of the idea of keyword candidates followed by semantic reranking with a minimum similarity.

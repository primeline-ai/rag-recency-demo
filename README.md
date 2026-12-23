# RAG recency demo

## What this measures

This benchmark measures how a recency boost changes retrieval relevance and the
share of recently dated documents in the top results on the BEIR SciFact test
set. It also tests how limiting keyword candidates, reranking by cosine
similarity and filtering by similarity affect those changes.

## How to run

Requires Python 3.11 or newer, Docker with Docker Compose, and a local Ollama
server running on port 11434. Install the project and pull the embedding model
once.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
ollama pull bge-m3
```

With Ollama running, execute the benchmark.

```sh
make run
```

Compose starts Postgres and waits for readiness. The runner downloads SciFact
to `data/` on its first run, caches document and query embeddings in `cache/`,
and writes `results/results.json` and `results/results.md`. It prints the
Markdown report to stdout. The dedicated demo database is rebuilt on each run.
Run the offline core tests with `make test`.
Postgres listens on loopback only. The demo defaults to the password `demo`.
Set `POSTGRES_PASSWORD` in your shell to override it for Compose and Python.

## Results

### Findings

- Without recency, hybrid RRF finds the most relevant documents among the four
  main methods (recall@10 about 0.85), followed by fts_rerank (about 0.83),
  FTS (about 0.81) and pgvector (about 0.78). HNSW has about 99.5% mean
  top-10 overlap with exact cosine search.
- A light boost (weight 0.3) barely changes FTS recall, from about 0.81 to
  about 0.80, but roughly triples the share of top-10 slots taken by documents
  younger than 30 days, from about 9% to about 31%. These documents make up
  about 9% of the corpus. Recall alone hides the shift.
- When recency dominates (weight 0.9), FTS, pgvector and hybrid all fall to
  recall@10 of about 0.21 to 0.23. Fusing two retrievers does not protect
  against this drop.
- At weight 0.9, cutting FTS from 50 to 30 candidates raised recall@10 from
  about 0.23 to about 0.61. The 0.45 cosine floor (about 20 candidates left)
  raised it to about 0.69. Reranking the same 30 without a floor gave about
  0.52. The ablation does not separate pool size from which candidates survive
  and how their scores are rescaled, so read it as "smaller, cleaner pools
  resisted the boost in this run", not as a single cause.
- The floor leaves 159 of 3,000 top-10 slots empty because fewer than 10
  candidates pass it in some queries. No query came back fully empty, and no
  search errored. For fts_rerank, the young-hit share is calculated over the
  filled top-10 positions (2,841), not all 3,000.

### Full results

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

### Exact cosine comparison

| Mean HNSW recall@10 vs NumPy | Empty | Error |
| ---: | ---: | ---: |
| 0.9947 | 0 | 0 |

## Method

- **fts** uses SQLite FTS5 with Porter stemming and BM25.
- **pgvector** searches normalised bge-m3 embeddings with cosine HNSW
  (`ef_search = 100`).
- **hybrid** combines keyword and vector ranks with reciprocal rank fusion
  (`k = 60`).
- **fts_rerank** reranks the top 30 keyword candidates by cosine similarity,
  dropping candidates below 0.45.
- **fts_top30** keeps the top 30 keyword candidates with their original BM25
  scores.
- **fts_rerank_nofloor** reranks the top 30 keyword candidates by cosine
  similarity with a floor of 0.0.

The first three methods keep up to 50 candidates. Synthetic dates are drawn
uniformly over 365 days ending on 2026-12-23, using seed 7. Each candidate's
retrieval score is min-max normalised and blended with exponential recency
decay (30-day half-life) at weights 0.0, 0.3, 0.6 and 0.9.

The report includes mean recall@10 and nDCG@10 over all test queries, successful
empty searches and errors as separate counts, mean candidates per query before
recency ranking and the top-10 cut, and the share of returned hits
younger than 30 days alongside the corresponding corpus share. Empty and
errored rankings receive zero relevance metrics. A failed component search
also counts as an error for each method that requires that component.
A separate comparison measures overlap of the unboosted HNSW top 10 with
the exact NumPy cosine top 10.

## Limits

Dates are synthetic and do not reflect publication dates. SciFact is a small,
scientific collection. The benchmark uses one embedding model and one seed.
The fts_rerank method reimplements an idea independently of product code.
The report includes HNSW overlap with exact cosine search.

The recency step min-max normalises each method's scores, so the same weight
can apply different ranking pressure across methods. RRF scores are closely
spaced and often tied, and that spacing, not their raw scale, changes how
hybrid reacts after normalisation. Dates are synthetic and independent of
relevance, so the benchmark isolates the ranking mechanism from real-world freshness.

A second run from a fresh clone reproduced every FTS row exactly. The pgvector
and hybrid rows moved slightly, at most 0.0034 in recall@10, because the HNSW
index build is approximate and embeddings from Ollama are not guaranteed to be
bit-identical between runs. No finding above changed.

## Data licence

The BEIR SciFact collection is downloaded at run time and is not redistributed.
The [SciFact licence](https://github.com/allenai/scifact/blob/master/LICENSE.md)
puts claims and annotations under CC BY 4.0 and the abstracts under ODC-By 1.0.
The [BEIR SciFact dataset card](https://huggingface.co/datasets/BeIR/scifact)
lists CC BY-SA 4.0. Code in this repository: MIT.

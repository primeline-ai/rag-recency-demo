"""Run the recency benchmark and write its measured results."""
import json
from contextlib import closing
from datetime import date
from pathlib import Path

import numpy as np

from .data import load_scifact
from .embed import BATCH_SIZE, DIMENSIONS, MODEL, embed_texts
from .fts import FtsIndex
from .fusion import rrf_scores
from .metrics import ndcg_at_k, recall_at_k
from .outcome import Outcome, run_search
from .recency import apply_recency, synthetic_dates
from .rerank import rerank_with_floor

TODAY = date(2026, 12, 23)
SEED = 7
DATE_RANGE = 365
HALF_LIFE = 30
WEIGHTS = (0.0, 0.3, 0.6, 0.9)
CANDIDATES = 50
RERANK_CANDIDATES = 30
RERANK_FLOOR = 0.45
TOP_K = 10
RRF_K = 60
METHODS = ("fts", "pgvector", "hybrid", "fts_rerank", "fts_top30", "fts_rerank_nofloor")


def collect_scored(fn, query) -> tuple[Outcome, list[tuple[str, float]]]:
    scored = []

    def capture(value):
        nonlocal scored
        scored = fn(value)
        return scored

    outcome = run_search(capture, query)
    return outcome, scored if outcome.status == "ok" else []


def require_ids(outcome: Outcome) -> list[str]:
    if outcome.status == "error":
        raise RuntimeError(f"Candidate search failed: {outcome.error}")
    return outcome.ids


def retrieve(query, query_vec, doc_vecs, fts, pg):
    fts_result = collect_scored(lambda q: fts.search(q, CANDIDATES), query)
    pg_result = collect_scored(lambda q: pg.search(q, CANDIDATES), query_vec)
    hybrid = collect_scored(
        lambda _: rrf_scores(
            [require_ids(fts_result[0]), require_ids(pg_result[0])], k=RRF_K
        )[:CANDIDATES],
        query,
    )
    reranked = collect_scored(
        lambda q: rerank_with_floor(
            require_ids(fts_result[0])[:RERANK_CANDIDATES], q, doc_vecs, RERANK_FLOOR
        ),
        query_vec,
    )
    if fts_result[0].status == "error":
        fts_top30 = fts_result
    else:
        fts_top30 = collect_scored(lambda _: fts_result[1][:RERANK_CANDIDATES], query)
    reranked_nofloor = collect_scored(
        lambda q: rerank_with_floor(
            require_ids(fts_result[0])[:RERANK_CANDIDATES], q, doc_vecs, 0.0
        ),
        query_vec,
    )
    return dict(zip(
        METHODS, (fts_result, pg_result, hybrid, reranked, fts_top30, reranked_nofloor),
        strict=True,
    ))


def evaluate(docs, queries, qrels, doc_vectors, query_vectors, fts, pg):
    ids = list(docs)
    doc_vecs = dict(zip(ids, doc_vectors, strict=True))
    dates = synthetic_dates(ids, SEED, DATE_RANGE, today=TODAY)
    young = {doc_id for doc_id, day in dates.items() if (TODAY - day).days < 30}
    corpus_share = len(young) / len(ids)
    totals = {
        (method, weight): dict(recall_at_10=0.0, ndcg_at_10=0.0, empty=0, error=0,
                               young_hits=0, total_hits=0, candidates=0)
        for method in METHODS
        for weight in WEIGHTS
    }
    exact_overlap = 0.0
    exact_empty = 0
    exact_error = 0
    errors = []

    for (qid, query), query_vec in zip(queries.items(), query_vectors, strict=True):
        relevant = qrels[qid]
        results = retrieve(query, query_vec, doc_vecs, fts, pg)

        # Vectors from the embedding cache are L2-normalised.
        cosine = doc_vectors @ query_vec
        exact_indices = np.argsort(-cosine, kind="stable")[:TOP_K]
        exact_ids = {ids[i] for i in exact_indices}
        hnsw = results["pgvector"][0]
        exact_overlap += recall_at_k(hnsw.ids, exact_ids, TOP_K)
        exact_empty += int(hnsw.status == "empty")
        exact_error += int(hnsw.status == "error")

        for method, (outcome, scored) in results.items():
            if outcome.status == "error":
                errors.append({"query_id": qid, "method": method, "error": outcome.error})
            for weight in WEIGHTS:
                ranked = apply_recency(scored, dates, TODAY, weight, HALF_LIFE)
                total = totals[method, weight]
                total["recall_at_10"] += recall_at_k(ranked, set(relevant), TOP_K)
                total["ndcg_at_10"] += ndcg_at_k(ranked, relevant, TOP_K)
                total["empty"] += int(outcome.status == "empty")
                total["error"] += int(outcome.status == "error")
                total["candidates"] += len(scored)
                hits = ranked[:TOP_K]
                total["young_hits"] += sum(doc_id in young for doc_id in hits)
                total["total_hits"] += len(hits)

    rows = []
    for (method, weight), total in totals.items():
        hits = total["total_hits"]
        rows.append({
            "method": method,
            "weight": weight,
            "mean_recall_at_10": total["recall_at_10"] / len(queries),
            "mean_ndcg_at_10": total["ndcg_at_10"] / len(queries),
            "mean_candidates": total["candidates"] / len(queries),
            "empty": total["empty"],
            "error": total["error"],
            "young_hits": total["young_hits"],
            "total_hits": hits,
            "young_hit_share": total["young_hits"] / hits if hits else None,
            "young_corpus_share": corpus_share,
        })

    return {
        "dataset": "SciFact",
        "documents": len(ids),
        "test_queries": len(queries),
        "relevant_pairs": sum(len(relevant) for relevant in qrels.values()),
        "young_documents": len(young),
        "young_corpus_share": corpus_share,
        "methods": rows,
        "exact": {
            "mean_hnsw_recall_at_10": exact_overlap / len(queries),
            "empty": exact_empty,
            "error": exact_error,
        },
        "errors": errors,
    }


def markdown(results: dict) -> str:
    def share(value):
        return f"{value:.4f}" if value is not None else "N/A"

    lines = [
        "# SciFact recency benchmark",
        "",
        f"Run date {results['run_date']}. Synthetic reference date {results['today']}.",
        f"Documents {results['documents']}, test queries {results['test_queries']}, "
        f"relevant pairs {results['relevant_pairs']}.",
        f"Model {results['model']}, seed {results['seed']}, "
        f"Postgres {results['versions']['postgres']}, pgvector {results['versions']['pgvector']}.",
        "",
        f"Corpus younger than 30 days: {results['young_documents']} documents "
        f"({share(results['young_corpus_share'])}).",
        "",
        "| Method | Recency weight | Mean recall@10 | Mean nDCG@10 | mean_candidates | Empty | Error | "
        "Young hits | Total hits | Young hit share | Young corpus share |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in results["methods"]:
        lines.append(
            f"| {row['method']} | {row['weight']:.1f} | {row['mean_recall_at_10']:.4f} | "
            f"{row['mean_ndcg_at_10']:.4f} | {row['mean_candidates']:.4f} | "
            f"{row['empty']} | {row['error']} | "
            f"{row['young_hits']} | {row['total_hits']} | {share(row['young_hit_share'])} | "
            f"{share(row['young_corpus_share'])} |"
        )

    exact = results["exact"]
    lines.extend([
        "",
        "## Exact cosine comparison",
        "",
        "| Mean HNSW recall@10 vs NumPy | Empty | Error |",
        "| ---: | ---: | ---: |",
        f"| {exact['mean_hnsw_recall_at_10']:.4f} | {exact['empty']} | {exact['error']} |",
        "",
        "Means include all test queries, with zero recall and nDCG for empty or errored searches. "
        "Mean candidates counts input candidates before recency ranking, including zero for empty or errored searches. "
        "Young hit share uses all returned top-10 positions and is N/A when no hits were returned. "
        "The exact comparison uses the unboosted HNSW ranking.",
        "",
        "The fts_rerank method is a reimplementation of the idea of keyword candidates "
        "followed by semantic reranking with a minimum similarity.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    import psycopg

    from .pg import DSN, EF_SEARCH, PgIndex

    docs, queries, qrels = load_scifact()
    if not docs or not queries:
        raise ValueError("SciFact corpus or test query set is empty")
    doc_vectors = embed_texts(docs)
    query_vectors = embed_texts(queries, queries=True)
    with closing(FtsIndex(docs)) as fts, psycopg.connect(DSN, autocommit=True) as connection:
        pg = PgIndex(connection, list(docs), doc_vectors)
        results = evaluate(docs, queries, qrels, doc_vectors, query_vectors, fts, pg)
        versions = pg.versions()

    results.update({
        "run_date": date.today().isoformat(),
        "today": TODAY.isoformat(),
        "model": MODEL,
        "embedding_dimensions": DIMENSIONS,
        "embedding_batch_size": BATCH_SIZE,
        "seed": SEED,
        "date_range_days": DATE_RANGE,
        "half_life_days": HALF_LIFE,
        "recency_weights": list(WEIGHTS),
        "candidate_limit": CANDIDATES,
        "rerank_candidate_limit": RERANK_CANDIDATES,
        "rerank_floor": RERANK_FLOOR,
        "rrf_k": RRF_K,
        "hnsw_ef_search": EF_SEARCH,
        "top_k": TOP_K,
        "young_age_days": 30,
        "versions": versions,
    })
    output = Path("results")
    output.mkdir(exist_ok=True)
    report = markdown(results)
    (output / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (output / "results.md").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()

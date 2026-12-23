from unittest.mock import Mock

import numpy as np
import pytest

from ragdemo.run import evaluate, retrieve


class FakeIndex:
    def __init__(self, scored):
        self.scored = scored

    def search(self, query, k):
        return self.scored[:k]


def test_retrieve_ablation_methods():
    fts_scores = [(str(i), float(50 - i)) for i in range(50)]
    fts = FakeIndex(fts_scores)
    pg = FakeIndex(fts_scores[:10])
    doc_vecs = {doc_id: [0.0, 1.0] for doc_id, _ in fts_scores}
    doc_vecs["29"] = [1.0, 0.0]

    results = retrieve("query", [1.0, 0.0], doc_vecs, fts, pg)

    assert set(results) == {
        "fts", "pgvector", "hybrid", "fts_rerank", "fts_top30", "fts_rerank_nofloor",
    }
    outcome, scored = results["fts_top30"]
    assert len(outcome.ids) == 30
    assert scored == fts_scores[:30]
    assert results["fts_rerank"][0].ids == ["29"]
    nofloor = results["fts_rerank_nofloor"][0].ids
    assert nofloor[0] == "29"
    assert set(nofloor) == set(outcome.ids)


def test_evaluate_counts_candidates_before_top_k():
    docs = {str(i): "document" for i in range(40)}
    doc_vectors = np.array([[1.0, 0.0]] + [[0.0, 1.0]] * 39)
    fts_scores = [(doc_id, float(40 - i)) for i, doc_id in enumerate(docs)]

    queries = {"q": "query", "empty": "no hits", "error": "failure"}
    qrels = {qid: {"0": 1} for qid in queries}
    fts = Mock(search=Mock(side_effect=[fts_scores, [], RuntimeError("failure")]))
    pg = Mock(search=Mock(side_effect=[fts_scores, [], RuntimeError("failure")]))
    results = evaluate(
        docs, queries, qrels, doc_vectors,
        np.array([[1.0, 0.0]] * len(queries)), fts, pg,
    )

    expected = {
        "fts": 40, "pgvector": 40, "hybrid": 40, "fts_rerank": 1,
        "fts_top30": 30, "fts_rerank_nofloor": 30,
    }
    for row in results["methods"]:
        assert row["mean_candidates"] == pytest.approx(expected[row["method"]] / 3)
        assert row["empty"] == 1
        assert row["error"] == 1

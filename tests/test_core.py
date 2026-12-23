"""Spec tests for the pure-logic parts of ragdemo.

They need no Docker, no Ollama and no network. Written before the code.
"""
import math
from datetime import date

import pytest

from ragdemo.metrics import recall_at_k, ndcg_at_k
from ragdemo.fusion import rrf
from ragdemo.recency import synthetic_dates, apply_recency
from ragdemo.outcome import run_search, Outcome
from ragdemo.fts import FtsIndex
from ragdemo.rerank import rerank_with_floor


# ---------- metrics ----------

def test_recall_at_k_counts_relevant_in_top_k():
    ranked = ["a", "b", "c", "d"]
    assert recall_at_k(ranked, {"b", "d", "z"}, 2) == pytest.approx(1 / 3)
    assert recall_at_k(ranked, {"b", "d", "z"}, 4) == pytest.approx(2 / 3)


def test_recall_at_k_empty_ranking_is_zero_not_error():
    assert recall_at_k([], {"a"}, 10) == 0.0


def test_ndcg_perfect_and_partial():
    assert ndcg_at_k(["a", "b"], {"a": 1, "b": 1}, 10) == pytest.approx(1.0)
    # relevant doc at rank 2 only: (1/log2(3)) / (1/log2(2))
    assert ndcg_at_k(["x", "a"], {"a": 1}, 10) == pytest.approx(1 / math.log2(3))
    assert ndcg_at_k([], {"a": 1}, 10) == 0.0


# ---------- fusion ----------

def test_rrf_rewards_agreement():
    fused = rrf([["a", "b", "c"], ["b", "a", "d"]], k=60)
    assert fused[:2] == ["a", "b"] or fused[:2] == ["b", "a"]
    assert set(fused) == {"a", "b", "c", "d"}
    # an id ranked first in both beats an id ranked first in one
    fused2 = rrf([["a", "b"], ["a", "c"]], k=60)
    assert fused2[0] == "a"


# ---------- recency ----------

def test_synthetic_dates_deterministic_and_in_range():
    ids = [f"d{i}" for i in range(500)]
    today = date(2026, 12, 23)
    d1 = synthetic_dates(ids, seed=7, days=365, today=today)
    d2 = synthetic_dates(ids, seed=7, days=365, today=today)
    assert d1 == d2
    assert set(d1) == set(ids)
    ages = [(today - d).days for d in d1.values()]
    assert min(ages) >= 0 and max(ages) <= 365
    # roughly uniform: about 30/365 of docs younger than 30 days
    young = sum(a < 30 for a in ages) / len(ages)
    assert 0.03 < young < 0.15


def test_apply_recency_weight_zero_keeps_order():
    today = date(2026, 12, 23)
    dates = {"old": date(2026, 1, 1), "new": date(2026, 12, 22)}
    scored = [("old", 0.9), ("new", 0.5)]
    assert apply_recency(scored, dates, today, weight=0.0, half_life_days=30) == ["old", "new"]


def test_apply_recency_strong_weight_promotes_new():
    today = date(2026, 12, 23)
    dates = {"old": date(2026, 1, 1), "new": date(2026, 12, 22)}
    scored = [("old", 0.9), ("new", 0.5)]
    assert apply_recency(scored, dates, today, weight=0.8, half_life_days=30) == ["new", "old"]


# ---------- outcome: empty is not error ----------

def test_run_search_ok():
    out = run_search(lambda q: [("a", 1.0)], "q")
    assert isinstance(out, Outcome)
    assert out.status == "ok" and out.ids == ["a"] and out.error is None


def test_run_search_empty_is_distinct_from_error():
    empty = run_search(lambda q: [], "q")
    assert empty.status == "empty" and empty.ids == [] and empty.error is None

    def boom(q):
        raise RuntimeError("index down")

    err = run_search(boom, "q")
    assert err.status == "error" and err.ids == []
    assert "RuntimeError" in err.error and "index down" in err.error


# ---------- FTS5 ----------

DOCS = {
    "1": "Vitamin D deficiency is linked to bone loss in older adults.",
    "2": "Aspirin reduces the risk of heart attack in some patients.",
    "3": "Gut bacteria influence the immune response.",
}


def test_fts_finds_keyword_match():
    idx = FtsIndex(DOCS)
    hits = idx.search("vitamin deficiency", k=5)
    assert hits and hits[0][0] == "1"
    # scores: higher is better
    assert all(isinstance(s, float) for _, s in hits)


def test_fts_punctuation_never_raises():
    idx = FtsIndex(DOCS)
    # SciFact claims contain quotes, hyphens, parentheses, colons, percent signs
    for q in ['"aspirin" -heart (attack): 50%', "AND OR NOT", "*", "", "β-cells' role?"]:
        idx.search(q, k=5)  # must not raise


def test_fts_no_match_returns_empty_list():
    idx = FtsIndex(DOCS)
    assert idx.search("quantum chromodynamics", k=5) == []


# ---------- rerank with abstain floor ----------

def test_rerank_orders_by_cosine_and_applies_floor():
    q = [1.0, 0.0]
    vecs = {"a": [0.0, 1.0], "b": [1.0, 0.1], "c": [0.7, 0.7]}
    out = rerank_with_floor(["a", "b", "c"], q, vecs, floor=0.5)
    ids = [i for i, _ in out]
    assert ids == ["b", "c"]  # "a" has cosine 0, below floor
    assert out[0][1] > out[1][1]


def test_rerank_all_below_floor_abstains_with_empty():
    q = [1.0, 0.0]
    vecs = {"a": [0.0, 1.0]}
    assert rerank_with_floor(["a"], q, vecs, floor=0.5) == []


def test_rerank_cannot_recover_docs_missing_from_candidates():
    q = [1.0, 0.0]
    vecs = {"a": [1.0, 0.0], "b": [0.9, 0.1]}
    out = rerank_with_floor(["b"], q, vecs, floor=0.1)
    assert [i for i, _ in out] == ["b"]

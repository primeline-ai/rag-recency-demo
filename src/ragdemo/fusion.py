"""Reciprocal rank fusion."""
from collections import defaultdict


def rrf_scores(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    scores = defaultdict(float)
    for ranking in rankings:
        seen = set()
        for rank, doc_id in enumerate(ranking, 1):
            if doc_id not in seen:
                scores[doc_id] += 1 / (k + rank)
                seen.add(doc_id)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def rrf(rankings: list[list[str]], k: int = 60) -> list[str]:
    return [doc_id for doc_id, _ in rrf_scores(rankings, k)]

"""Relevance metrics for ranked document IDs."""
from math import log2


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    if not relevant or k <= 0:
        return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)


def ndcg_at_k(ranked: list[str], relevant: dict[str, int], k: int) -> float:
    if not ranked or not relevant or k <= 0:
        return 0.0

    def dcg(gains: list[int]) -> float:
        return sum(gain / log2(rank + 1) for rank, gain in enumerate(gains, 1))

    seen = set()
    gains = []
    for doc_id in ranked[:k]:
        gains.append(max(0, relevant.get(doc_id, 0)) if doc_id not in seen else 0)
        seen.add(doc_id)
    ideal = dcg(sorted((max(0, gain) for gain in relevant.values()), reverse=True)[:k])
    return dcg(gains) / ideal if ideal else 0.0

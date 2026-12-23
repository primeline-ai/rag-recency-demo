"""Cosine reranking of keyword candidates with an abstention floor."""
from math import hypot


def rerank_with_floor(candidates, query_vec, doc_vecs, floor) -> list[tuple[str, float]]:
    query_norm = hypot(*query_vec)
    scored = []
    for doc_id in candidates:
        vector = doc_vecs[doc_id]
        norm = query_norm * hypot(*vector)
        dot = sum(float(a) * float(b) for a, b in zip(query_vec, vector, strict=True))
        cosine = dot / norm if norm else 0.0
        if cosine >= floor:
            scored.append((doc_id, cosine))
    return sorted(scored, key=lambda item: (-item[1], item[0]))

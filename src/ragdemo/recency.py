"""Synthetic document dates and recency-adjusted ranking."""
from collections.abc import Iterable
from datetime import date, timedelta
from random import Random


def synthetic_dates(
    ids: Iterable[str], seed: int, days: int = 365, *, today: date
) -> dict[str, date]:
    rng = Random(seed)
    return {doc_id: today - timedelta(days=rng.randint(0, days)) for doc_id in ids}


def apply_recency(
    scored: list[tuple[str, float]],
    dates: dict[str, date],
    today: date,
    weight: float,
    half_life_days: float,
) -> list[str]:
    if not scored:
        return []
    low = min(score for _, score in scored)
    high = max(score for _, score in scored)

    def adjusted(candidate: tuple[str, float]) -> float:
        doc_id, score = candidate
        norm = (score - low) / (high - low) if high != low else 1.0
        age_days = (today - dates[doc_id]).days
        recency = 0.5 ** (age_days / half_life_days)
        return (1 - weight) * norm + weight * recency

    return [doc_id for doc_id, _ in sorted(scored, key=adjusted, reverse=True)]

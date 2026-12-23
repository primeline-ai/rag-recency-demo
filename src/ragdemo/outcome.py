"""Keep search errors distinguishable from successful empty results."""
from collections.abc import Callable
from dataclasses import dataclass


@dataclass
class Outcome:
    status: str
    ids: list[str]
    error: str | None


def run_search(fn: Callable, query) -> Outcome:
    try:
        ids = [doc_id for doc_id, _ in fn(query)]
    except Exception as exc:
        return Outcome("error", [], f"{type(exc).__name__}: {exc}")
    return Outcome("ok" if ids else "empty", ids, None)

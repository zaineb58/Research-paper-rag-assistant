from __future__ import annotations

from collections.abc import Iterable


def recall_at_k(retrieved_ids: Iterable[str], relevant_ids: Iterable[str], k: int) -> float:
    """Fraction of the gold-relevant chunk IDs present in the first k results."""
    relevant = set(relevant_ids)
    if not relevant:
        raise ValueError("Each evaluation case must include at least one relevant ID.")
    if k <= 0:
        raise ValueError("k must be greater than zero")
    return len(set(list(retrieved_ids)[:k]) & relevant) / len(relevant)

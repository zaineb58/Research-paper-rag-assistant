import pytest

from src.evaluation import recall_at_k


def test_recall_at_k_counts_relevant_pages_within_top_k() -> None:
    assert recall_at_k(
        ["paper.pdf|1", "paper.pdf|2", "other.pdf|1"],
        ["paper.pdf|1", "paper.pdf|3"],
        2,
    ) == 0.5


def test_recall_at_k_rejects_empty_relevance_and_nonpositive_k() -> None:
    with pytest.raises(ValueError):
        recall_at_k(["x"], [], 1)
    with pytest.raises(ValueError):
        recall_at_k(["x"], ["x"], 0)

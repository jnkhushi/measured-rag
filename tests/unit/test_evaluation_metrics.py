"""Unit tests for deterministic retrieval metrics."""

from __future__ import annotations

import math

import pytest

from measured_rag.evaluation.metrics import (
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


class TestRecallAtK:
    def test_normal_case(self) -> None:
        retrieved = ["a", "b", "c", "d"]
        relevant = ["b", "d", "e"]
        assert recall_at_k(retrieved, relevant, 3) == pytest.approx(1 / 3)
        assert recall_at_k(retrieved, relevant, 4) == pytest.approx(2 / 3)

    def test_perfect_and_zero(self) -> None:
        assert recall_at_k(["a", "b"], ["a", "b"], 2) == 1.0
        assert recall_at_k(["x", "y"], ["a", "b"], 2) == 0.0

    def test_empty_retrieved(self) -> None:
        assert recall_at_k([], ["a"], 5) == 0.0

    def test_missing_relevant_docs(self) -> None:
        # relevant doc exists in labels but never retrieved
        assert recall_at_k(["x", "y"], ["z"], 2) == 0.0

    def test_unanswerable_returns_none(self) -> None:
        assert recall_at_k(["a", "b"], [], 5) is None
        assert recall_at_k([], [], 5) is None

    def test_dedupes_retrieved_and_relevant(self) -> None:
        assert recall_at_k(["a", "a", "b"], ["b", "b"], 3) == 1.0

    def test_invalid_k(self) -> None:
        with pytest.raises(ValueError):
            recall_at_k(["a"], ["a"], 0)
        with pytest.raises(ValueError):
            recall_at_k(["a"], ["a"], -1)


class TestPrecisionAtK:
    def test_normal_case(self) -> None:
        retrieved = ["a", "b", "c", "d"]
        relevant = ["b", "d"]
        assert precision_at_k(retrieved, relevant, 2) == pytest.approx(1 / 2)
        assert precision_at_k(retrieved, relevant, 4) == pytest.approx(2 / 4)

    def test_empty_retrieved(self) -> None:
        assert precision_at_k([], ["a"], 5) == 0.0

    def test_missing_relevant_docs(self) -> None:
        assert precision_at_k(["x"], ["z"], 1) == 0.0

    def test_unanswerable_returns_none(self) -> None:
        assert precision_at_k(["a"], [], 3) is None

    def test_dedupes(self) -> None:
        assert precision_at_k(["a", "a"], ["a"], 2) == pytest.approx(1 / 2)

    def test_invalid_k(self) -> None:
        with pytest.raises(ValueError):
            precision_at_k(["a"], ["a"], 0)


class TestMRR:
    def test_first_rank(self) -> None:
        assert mean_reciprocal_rank(["a", "b", "c"], ["b", "c"]) == pytest.approx(1 / 2)

    def test_first_is_relevant(self) -> None:
        assert mean_reciprocal_rank(["a", "b"], ["a"]) == 1.0

    def test_not_found(self) -> None:
        assert mean_reciprocal_rank(["x", "y"], ["a"]) == 0.0

    def test_empty_retrieved(self) -> None:
        assert mean_reciprocal_rank([], ["a"]) == 0.0

    def test_with_k_cutoff(self) -> None:
        assert mean_reciprocal_rank(["x", "y", "a"], ["a"], k=2) == 0.0
        assert mean_reciprocal_rank(["x", "y", "a"], ["a"], k=3) == pytest.approx(1 / 3)

    def test_unanswerable_returns_none(self) -> None:
        assert mean_reciprocal_rank(["a"], []) is None

    def test_deterministic(self) -> None:
        retrieved = ["c", "a", "b"]
        relevant = ["a", "b"]
        vals = [mean_reciprocal_rank(retrieved, relevant, k=3) for _ in range(5)]
        assert all(v == vals[0] for v in vals)
        assert vals[0] == pytest.approx(1 / 2)

    def test_invalid_k(self) -> None:
        with pytest.raises(ValueError):
            mean_reciprocal_rank(["a"], ["a"], k=0)


class TestNDCGAtK:
    def test_perfect_ranking(self) -> None:
        assert ndcg_at_k(["a", "b", "x"], ["a", "b"], 3) == pytest.approx(1.0)

    def test_imperfect_ranking(self) -> None:
        # DCG: rel at rank2 -> 1/log2(3), IDCG: 1/log2(2)+1/log2(3)
        got = ndcg_at_k(["x", "a", "b"], ["a", "b"], 3)
        dcg = 1.0 / math.log2(3) + 1.0 / math.log2(4)
        idcg = 1.0 / math.log2(2) + 1.0 / math.log2(3)
        assert got == pytest.approx(dcg / idcg)

    def test_no_relevant_retrieved(self) -> None:
        assert ndcg_at_k(["x", "y"], ["a", "b"], 2) == 0.0

    def test_empty_retrieved(self) -> None:
        assert ndcg_at_k([], ["a"], 5) == 0.0

    def test_unanswerable_returns_none(self) -> None:
        assert ndcg_at_k(["a"], [], 3) is None

    def test_k_truncation(self) -> None:
        # only top-1 considered
        assert ndcg_at_k(["x", "a"], ["a"], 1) == 0.0
        assert ndcg_at_k(["a", "x"], ["a"], 1) == 1.0

    def test_deterministic(self) -> None:
        retrieved = ["b", "x", "a"]
        relevant = ["a", "b"]
        vals = [ndcg_at_k(retrieved, relevant, 3) for _ in range(5)]
        assert all(v == vals[0] for v in vals)

    def test_invalid_k(self) -> None:
        with pytest.raises(ValueError):
            ndcg_at_k(["a"], ["a"], 0)

"""Deterministic retrieval metrics.

Definitions and assumptions
--------------------------
Let Q be the ranked list of retrieved chunk IDs for a query (in rank order,
top result first), R be the set/list of relevant chunk IDs (ground truth), and
K >= 1 be the cutoff.

- **Recall@K** = |relevant items in top-K| / |R| for answerable questions.
  Measures coverage of relevant evidence. If |R| == 0 (unanswerable question),
  recall is undefined for retrieval quality and this function returns ``None``;
  callers must keep unanswerable refusal evaluation separate from retrieval
  metrics.

- **Precision@K** = |relevant items in top-K| / K_eff, where K_eff is the
  evaluated cutoff. For non-empty results K_eff = min(K, len(Q), K_requested)
  is not used; we use K (the requested cutoff) as denominator to penalize short
  result lists, which is standard. However, if the retrieved list is empty and
  K > 0, precision is 0.0 (no relevant items returned). If |R| == 0,
  precision@K is returned as ``None`` for the same separation reason.

- **MRR** (Mean Reciprocal Rank, per-query reciprocal rank) = 1 / rank_i where
  rank_i is the 1-based rank of the first relevant retrieved item within the
  evaluated prefix (top-K when K provided, else full list). If no relevant item
  is found, RR is 0.0. If |R| == 0, returns ``None``.

- **nDCG@K** uses binary relevance (rel_i in {0,1}).
  DCG@K = sum_{i=1..K} rel_i / log2(i + 1).
  IDCG@K = DCG@K of the ideal ranking placing all relevant items first
  (up to min(|R|, K)). nDCG@K = DCG@K / IDCG@K. If |R| == 0, returns ``None``.
  If IDCG@K == 0 (defensive), returns 0.0.

Safety/edge behavior
--------------------
- Empty retrieved results: precision/recall/RR/nDCG yield 0.0 for answerable
  questions with relevant labels (or None when |R| == 0).
- Missing relevant documents (not retrieved): contribute 0 to hits/DCG/RR.
- K <= 0: raises ValueError (invalid cutoff).
- Duplicate chunk IDs in retrieved results are de-duplicated in rank order to
  avoid inflating metrics; duplicates in relevance labels are de-duplicated.
- All functions are pure and deterministic (no randomness, no time dependence).
"""

from __future__ import annotations

import math
from collections.abc import Sequence


def _validate_k(k: int) -> int:
    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError("k must be a positive integer")
    return k


def _dedupe_preserve_order(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for x in items:
        if x in seen:
            continue
        seen.add(x)
        out.append(x)
    return out


def _normalize(retrieved: Sequence[str], relevant: Sequence[str]) -> tuple[list[str], set[str], list[str]]:
    ret = _dedupe_preserve_order([str(x) for x in retrieved])
    rel_list = _dedupe_preserve_order([str(x) for x in relevant])
    return ret, set(rel_list), rel_list


def recall_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float | None:
    """Return Recall@K or None if there are no relevant labels (unanswerable)."""
    _validate_k(k)
    ret, rel_set, _ = _normalize(retrieved, relevant)
    if not rel_set:
        return None
    hits = sum(1 for cid in ret[:k] if cid in rel_set)
    return hits / len(rel_set)


def precision_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float | None:
    """Return Precision@K or None if there are no relevant labels (unanswerable)."""
    _validate_k(k)
    ret, rel_set, _ = _normalize(retrieved, relevant)
    if not rel_set:
        return None
    if k == 0:
        return 0.0
    hits = sum(1 for cid in ret[:k] if cid in rel_set)
    return hits / k


def mean_reciprocal_rank(
    retrieved: Sequence[str], relevant: Sequence[str], k: int | None = None
) -> float | None:
    """Return reciprocal rank for one query (MRR component).

    If k is provided, only the top-k prefix is considered. Returns None if there
    are no relevant labels (unanswerable).
    """
    if k is not None:
        _validate_k(k)
    ret, rel_set, _ = _normalize(retrieved, relevant)
    if not rel_set:
        return None
    prefix = ret[:k] if k is not None else ret
    for idx, cid in enumerate(prefix, start=1):
        if cid in rel_set:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float | None:
    """Return nDCG@K with binary relevance, or None if unanswerable (no labels)."""
    _validate_k(k)
    ret, rel_set, rel_list = _normalize(retrieved, relevant)
    if not rel_set:
        return None

    def dcg(ids: Sequence[str]) -> float:
        total = 0.0
        for i, cid in enumerate(ids[:k], start=1):
            rel_i = 1.0 if cid in rel_set else 0.0
            if rel_i:
                total += rel_i / math.log2(i + 1)
        return total

    idcg = 0.0
    for i in range(1, min(len(rel_set), k) + 1):
        idcg += 1.0 / math.log2(i + 1)
    if idcg == 0.0:
        return 0.0
    return dcg(ret) / idcg

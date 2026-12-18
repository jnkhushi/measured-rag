"""Hybrid retriever using Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import copy
import math
import time
from collections.abc import Sequence
from typing import Any

from measured_rag.domain.entities import RankedResult

from .base import Retriever, register_retriever


class RetrievalError(RuntimeError):
    """Raised when a child retriever fails during hybrid retrieval."""


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


class HybridRetriever(Retriever):
    strategy_name = "hybrid_rrf"

    def __init__(
        self,
        retrievers: Sequence[Retriever] | None = None,
        dense: Retriever | None = None,
        sparse: Retriever | None = None,
        rrf_k: int = 60,
        candidate_k: int | None = None,
    ) -> None:
        if retrievers is not None:
            self.retrievers = list(retrievers)
        else:
            pair = [r for r in (dense, sparse) if r is not None]
            self.retrievers = pair
        if not self.retrievers:
            raise ValueError("at least one child retriever is required")
        for r in self.retrievers:
            if not isinstance(r, Retriever) or not hasattr(r, "retrieve"):
                raise ValueError("all child retrievers must implement Retriever.retrieve")
        self.rrf_k = self._validate_rrf_k(rrf_k)
        self.candidate_k = self._validate_candidate_k(candidate_k)

    @staticmethod
    def _validate_rrf_k(rrf_k: Any) -> int | float:
        if not _is_finite_number(rrf_k) or float(rrf_k) <= 0.0:
            raise ValueError("rrf_k must be a finite number greater than 0")
        # preserve int when possible
        if isinstance(rrf_k, int) and not isinstance(rrf_k, bool):
            return rrf_k
        return float(rrf_k)

    @staticmethod
    def _validate_candidate_k(candidate_k: Any) -> int | None:
        if candidate_k is None:
            return None
        if not isinstance(candidate_k, int) or isinstance(candidate_k, bool) or candidate_k <= 0:
            raise ValueError("candidate_k must be a positive integer when provided")
        return candidate_k

    @staticmethod
    def _validate_top_k(top_k: Any) -> int:
        if not isinstance(top_k, int) or isinstance(top_k, bool):
            raise ValueError("top_k must be a positive integer")
        return top_k

    @staticmethod
    def _dedupe_child_results(results: Sequence[RankedResult]) -> list[RankedResult]:
        seen: set[str] = set()
        deduped: list[RankedResult] = []
        for r in results:
            cid = r.chunk_id
            if cid in seen:
                continue
            seen.add(cid)
            deduped.append(r)
        return deduped

    def retrieve(self, query: str, top_k: int = 5, **kwargs: Any) -> list[RankedResult]:
        start = time.perf_counter()
        top_k = self._validate_top_k(top_k)
        if top_k <= 0:
            return []
        candidate_k_eff = max(top_k, self.candidate_k or 0, top_k)

        per_child: list[tuple[str, list[RankedResult]]] = []
        for idx, child in enumerate(self.retrievers):
            child_name = getattr(child, "strategy_name", None) or child.__class__.__name__
            try:
                raw = child.retrieve(query, top_k=candidate_k_eff, **kwargs)
            except Exception as exc:
                raise RetrievalError(
                    f"child retriever failed ({child_name}, index={idx}): {exc}"
                ) from exc
            raw_list = list(raw or [])
            # dedupe within each child result list before fusion (keep best/first rank occurrence)
            raw_list.sort(key=lambda r: (r.rank, r.chunk_id))
            deduped = self._dedupe_child_results(raw_list)
            # normalize ranks to 1..n for fusion deterministically
            deduped.sort(key=lambda r: (r.rank, r.chunk_id))
            per_child.append((str(child_name), deduped))

        fused_scores: dict[str, float] = {}
        component_scores: dict[str, dict[str, float]] = {}
        component_sources: dict[str, list[str]] = {}
        component_ranks: dict[str, dict[str, int]] = {}
        base_meta: dict[str, dict[str, Any]] = {}
        best_key: dict[str, tuple[float, int, str]] = {}

        for child_name, results in per_child:
            for rank_pos, r in enumerate(results, start=1):
                cid = r.chunk_id
                contrib = 1.0 / (float(self.rrf_k) + float(rank_pos))
                fused_scores[cid] = fused_scores.get(cid, 0.0) + contrib
                component_scores.setdefault(cid, {})[child_name] = float(r.score)
                component_ranks.setdefault(cid, {})[child_name] = rank_pos
                srcs = component_sources.setdefault(cid, [])
                if child_name not in srcs:
                    srcs.append(child_name)
                key = (-contrib, rank_pos, child_name)  # prefer higher contribution/earlier
                if cid not in best_key or key < best_key[cid]:
                    best_key[cid] = key
                    base_meta[cid] = copy.deepcopy(r.metadata or {})

        if not fused_scores:
            return []

        ranked = sorted(fused_scores.items(), key=lambda x: (-x[1], x[0]))
        latency_ms = (time.perf_counter() - start) * 1000.0
        out: list[RankedResult] = []
        for rank, (cid, score) in enumerate(ranked[:top_k], start=1):
            meta = copy.deepcopy(base_meta.get(cid, {}))
            meta["component_scores"] = copy.deepcopy(component_scores.get(cid, {}))
            meta["component_sources"] = list(component_sources.get(cid, []))
            meta["component_ranks"] = copy.deepcopy(component_ranks.get(cid, {}))
            meta["rrf_score"] = float(score)
            meta["rrf_k"] = self.rrf_k
            meta["candidate_k"] = candidate_k_eff
            meta["retrieval_latency_ms_total"] = latency_ms
            out.append(
                RankedResult(
                    chunk_id=cid,
                    score=float(score),
                    rank=rank,
                    source="hybrid_rrf",
                    metadata=meta,
                )
            )
        return out


register_retriever("hybrid_rrf", HybridRetriever)

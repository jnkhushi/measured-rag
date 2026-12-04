"""BM25 keyword retriever (stdlib-only, Okapi BM25)."""

from __future__ import annotations

import copy
import math
import re
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from measured_rag.domain.entities import RankedResult

from .base import Retriever, register_retriever

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _tokenize(text: str) -> list[str]:
    if not isinstance(text, str):
        return []
    return [t.lower() for t in _TOKEN_RE.findall(text)]


class BM25Retriever(Retriever):
    strategy_name = "bm25"

    def __init__(
        self,
        chunks: Sequence[Mapping[str, Any]] | None = None,
        store: Any | None = None,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.k1 = self._validate_k1(k1)
        self.b = self._validate_b(b)
        self.store = store
        corpus = self._resolve_corpus(chunks=chunks, store=store)
        self._build_index(corpus)

    @classmethod
    def from_store(cls, store: Any, **params: Any) -> BM25Retriever:
        return cls(store=store, **params)

    @staticmethod
    def _validate_k1(k1: Any) -> float:
        if not _is_finite_number(k1) or float(k1) <= 0.0:
            raise ValueError("k1 must be a finite number greater than 0")
        return float(k1)

    @staticmethod
    def _validate_b(b: Any) -> float:
        if not _is_finite_number(b) or float(b) < 0.0 or float(b) > 1.0:
            raise ValueError("b must be a finite number between 0 and 1")
        return float(b)

    @staticmethod
    def _validate_top_k(top_k: Any) -> int:
        if not isinstance(top_k, int) or isinstance(top_k, bool):
            raise ValueError("top_k must be a positive integer")
        return top_k

    def _resolve_corpus(
        self, chunks: Sequence[Mapping[str, Any]] | None, store: Any | None
    ) -> list[dict[str, Any]]:
        records: list[Mapping[str, Any]]
        if chunks is not None:
            records = list(chunks)
        elif store is not None and hasattr(store, "all_chunks"):
            records = list(store.all_chunks())
        elif store is not None and hasattr(store, "chunk_texts"):
            # fallback: best-effort from text lookup
            texts = store.chunk_texts()
            records = [{"id": cid, "text": txt} for cid, txt in texts.items()]
        else:
            records = []
        # deterministic dedupe by chunk id (keep first in sorted chunk-id order)
        by_id: dict[str, dict[str, Any]] = {}
        for rec in records:
            if not isinstance(rec, Mapping):
                continue
            cid = rec.get("id")
            if not isinstance(cid, str) or cid == "":
                continue
            if cid not in by_id:
                by_id[cid] = dict(rec)
        return [by_id[cid] for cid in sorted(by_id.keys())]

    def _build_index(self, corpus: list[dict[str, Any]]) -> None:
        self._chunks: list[dict[str, Any]] = corpus
        self._doc_tokens: list[list[str]] = []
        self._dfs: dict[str, int] = {}
        total_len = 0
        for chunk in self._chunks:
            text = chunk.get("text", "")
            toks = _tokenize(text if isinstance(text, str) else "")
            self._doc_tokens.append(toks)
            total_len += len(toks)
            for term in set(toks):
                self._dfs[term] = self._dfs.get(term, 0) + 1
        self._n = len(self._chunks)
        self._avgdl = (total_len / self._n) if self._n > 0 else 0.0

    def _idf(self, term: str) -> float:
        # Okapi BM25 IDF with df-based formulation (non-negative)
        df = self._dfs.get(term, 0)
        n = self._n
        return math.log(((n - df + 0.5) / (df + 0.5)) + 1.0)

    def _score(self, query_terms: list[str], doc_idx: int) -> float:
        toks = self._doc_tokens[doc_idx]
        if not toks:
            return 0.0
        tf = Counter(toks)
        dl = len(toks)
        score = 0.0
        avgdl = self._avgdl if self._avgdl > 0 else 1.0
        for term in query_terms:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            idf = self._idf(term)
            denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
            if denom == 0.0:
                continue
            score += idf * (freq * (self.k1 + 1.0)) / denom
        return float(score)

    def retrieve(self, query: str, top_k: int = 5, **kwargs: Any) -> list[RankedResult]:
        start = time.perf_counter()
        top_k = self._validate_top_k(top_k)
        if top_k <= 0 or self._n == 0:
            return []
        query_terms = _tokenize(query if isinstance(query, str) else "")
        if not query_terms:
            return []
        scored: list[tuple[float, str, int]] = []
        for idx, chunk in enumerate(self._chunks):
            cid = str(chunk.get("id", ""))
            score = self._score(query_terms, idx)
            scored.append((score, cid, idx))
        # deterministic: score desc, then chunk_id asc
        scored.sort(key=lambda x: (-x[0], x[1]))

        latency_ms = (time.perf_counter() - start) * 1000.0
        results: list[RankedResult] = []
        for rank, (score, cid, idx) in enumerate(scored[:top_k], start=1):
            chunk = self._chunks[idx]
            meta = copy.deepcopy(chunk.get("metadata") or {})
            if "document_id" in chunk and chunk.get("document_id") is not None:
                meta.setdefault("document_id", chunk.get("document_id"))
            if self.store is not None and hasattr(self.store, "get_source"):
                doc_id = chunk.get("document_id")
                if isinstance(doc_id, str):
                    try:
                        src = self.store.get_source(doc_id)
                        if src is not None:
                            meta.setdefault("source_provenance", copy.deepcopy(src))
                    except Exception:
                        # metadata enrichment best-effort; do not break retrieval
                        pass
            meta["retrieval_latency_ms_total"] = latency_ms
            meta["bm25_score"] = float(score)
            results.append(
                RankedResult(
                    chunk_id=cid,
                    score=float(score),
                    rank=rank,
                    source="bm25",
                    metadata=meta,
                )
            )
        return results


register_retriever("bm25", BM25Retriever)

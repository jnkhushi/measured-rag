"""Reproducible local performance measurement helpers for Measured RAG."""

from __future__ import annotations

import json
import platform
import statistics
import sys
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from measured_rag.embeddings.hashing import HashingEmbedder
from measured_rag.indexing.local_store import LocalVectorStore
from measured_rag.pipeline.local import run_local_query
from measured_rag.retrieval.bm25 import BM25Retriever
from measured_rag.retrieval.hybrid import HybridRetriever
from measured_rag.retrieval.vector import DenseVectorRetriever


@dataclass
class PerformanceObservation:
    component: str
    duration_ms: float
    success: bool = True
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PerformanceRun:
    run_id: str
    created_at_utc: str
    methodology_version: str
    corpus: str
    index_path: str
    index_fingerprint: str | None
    query_count: int
    strategies: list[str]
    top_k: int
    embedding_model_id: str
    embedding_dimension: int
    provider: str
    environment: dict[str, Any]
    warmup_runs: int
    measured_runs: int
    observations: list[PerformanceObservation]
    failures: list[dict[str, Any]] = field(default_factory=list)


def aggregate_durations(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "mean_ms": None, "median_ms": None, "min_ms": None, "max_ms": None, "stdev_ms": None}
    return {
        "count": len(values),
        "mean_ms": float(statistics.fmean(values)),
        "median_ms": float(statistics.median(values)),
        "min_ms": float(min(values)),
        "max_ms": float(max(values)),
        "stdev_ms": float(statistics.stdev(values)) if len(values) > 1 else 0.0,
    }


def environment_metadata() -> dict[str, Any]:
    return {
        "python_version": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor() or "unavailable",
        "machine": platform.machine(),
    }


def measure_index_load(index_path: str | Path, repeats: int = 5) -> list[PerformanceObservation]:
    observations: list[PerformanceObservation] = []
    for _ in range(repeats):
        start = time.perf_counter()
        try:
            store = LocalVectorStore(index_path)
            duration = (time.perf_counter() - start) * 1000.0
            observations.append(PerformanceObservation("index_load", duration, True, None, {
                "chunk_count": store.count_chunks(),
                "source_count": len(store._sources),
                "index_bytes": Path(index_path).stat().st_size,
            }))
            store.close()
        except Exception as exc:
            duration = (time.perf_counter() - start) * 1000.0
            observations.append(PerformanceObservation("index_load", duration, False, str(exc), {}))
    return observations


def measure_embedding_init(dimension: int = 384, repeats: int = 5) -> list[PerformanceObservation]:
    observations = []
    for _ in range(repeats):
        start = time.perf_counter()
        try:
            embedder = HashingEmbedder(dimension=dimension, normalize=True)
            duration = (time.perf_counter() - start) * 1000.0
            observations.append(PerformanceObservation("embedding_init", duration, True, None, {
                "model_id": embedder.model_id,
                "dimension": embedder.dimension,
            }))
        except Exception as exc:
            duration = (time.perf_counter() - start) * 1000.0
            observations.append(PerformanceObservation("embedding_init", duration, False, str(exc), {}))
    return observations


def measure_retrieval(index_path: str | Path, query: str, strategy: str, top_k: int = 5, repeats: int = 5) -> list[PerformanceObservation]:
    observations = []
    store = LocalVectorStore(index_path)
    embedder = HashingEmbedder(dimension=store.embedding_dimension or 384, normalize=True)
    retriever = None
    if strategy == "dense":
        retriever = DenseVectorRetriever(embedder=embedder, store=store)
    elif strategy == "bm25":
        retriever = BM25Retriever.from_store(store)
    elif strategy == "hybrid":
        retriever = HybridRetriever(retrievers=[DenseVectorRetriever(embedder=embedder, store=store), BM25Retriever.from_store(store)])
    else:
        raise ValueError(f"unsupported strategy: {strategy}")
    for _ in range(repeats):
        start = time.perf_counter()
        try:
            results = retriever.retrieve(query, top_k=top_k)
            duration = (time.perf_counter() - start) * 1000.0
            observations.append(PerformanceObservation(f"retrieval_{strategy}", duration, True, None, {
                "requested_top_k": top_k,
                "result_count": len(results),
            }))
        except Exception as exc:
            duration = (time.perf_counter() - start) * 1000.0
            observations.append(PerformanceObservation(f"retrieval_{strategy}", duration, False, str(exc), {}))
    store.close()
    return observations


def measure_pipeline(index_path: str | Path, query: str, strategy: str, top_k: int = 5, repeats: int = 5) -> list[PerformanceObservation]:
    observations = []
    for _ in range(repeats):
        start = time.perf_counter()
        try:
            result = run_local_query(question=query, strategy=strategy, index_path=index_path, top_k=top_k)
            duration = (time.perf_counter() - start) * 1000.0
            observations.append(PerformanceObservation("pipeline", duration, True, None, {
                "strategy": strategy,
                "top_k": top_k,
                "retrieved_count": result["measurements"].get("retrieved_count"),
                "refused": result.get("refused"),
            }))
        except Exception as exc:
            duration = (time.perf_counter() - start) * 1000.0
            observations.append(PerformanceObservation("pipeline", duration, False, str(exc), {}))
    return observations


def run_performance_measurement(
    index_path: str | Path,
    queries: list[str],
    strategies: list[str],
    *,
    top_k: int = 5,
    warmup_runs: int = 1,
    measured_runs: int = 5,
    output_dir: str | Path = "data/performance/runs",
) -> PerformanceRun:
    from measured_rag.deployment import ensure_writable

    # A measurement run always writes its report; refuse before doing any work.
    ensure_writable("writing performance reports")
    store = LocalVectorStore(index_path)
    index_fingerprint = store.index_content_fingerprint
    embedding_model_id = store.embedding_model_id or "hashing-384"
    embedding_dimension = store.embedding_dimension or 384
    store.close()

    observations: list[PerformanceObservation] = []
    for query in queries:
        for strategy in strategies:
            # warmup
            for _ in range(warmup_runs):
                try:
                    measure_retrieval(index_path, query, strategy, top_k=top_k, repeats=1)
                except Exception:
                    pass
                try:
                    measure_pipeline(index_path, query, strategy, top_k=top_k, repeats=1)
                except Exception:
                    pass
            observations.extend(measure_index_load(index_path, repeats=measured_runs))
            observations.extend(measure_embedding_init(dimension=embedding_dimension, repeats=measured_runs))
            observations.extend(measure_retrieval(index_path, query, strategy, top_k=top_k, repeats=measured_runs))
            observations.extend(measure_pipeline(index_path, query, strategy, top_k=top_k, repeats=measured_runs))

    run = PerformanceRun(
        run_id=str(uuid.uuid4()),
        created_at_utc=datetime.now(UTC).isoformat(),
        methodology_version="f5-v1",
        corpus="nist-only",
        index_path=str(index_path),
        index_fingerprint=index_fingerprint,
        query_count=len(queries),
        strategies=strategies,
        top_k=top_k,
        embedding_model_id=embedding_model_id,
        embedding_dimension=embedding_dimension,
        provider="extractive (mocked generation)",
        environment=environment_metadata(),
        warmup_runs=warmup_runs,
        measured_runs=measured_runs,
        observations=observations,
    )
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{run.run_id}.json").write_text(json.dumps(run, default=_serialize, indent=2), encoding="utf-8")
    return run


def _serialize(obj: Any) -> Any:
    if isinstance(obj, PerformanceObservation):
        return {
            "component": obj.component,
            "duration_ms": obj.duration_ms,
            "success": obj.success,
            "error": obj.error,
            "metadata": obj.metadata,
        }
    if isinstance(obj, PerformanceRun):
        return {
            "run_id": obj.run_id,
            "created_at_utc": obj.created_at_utc,
            "methodology_version": obj.methodology_version,
            "corpus": obj.corpus,
            "index_path": obj.index_path,
            "index_fingerprint": obj.index_fingerprint,
            "query_count": obj.query_count,
            "strategies": obj.strategies,
            "top_k": obj.top_k,
            "embedding_model_id": obj.embedding_model_id,
            "embedding_dimension": obj.embedding_dimension,
            "provider": obj.provider,
            "environment": obj.environment,
            "warmup_runs": obj.warmup_runs,
            "measured_runs": obj.measured_runs,
            "observations": obj.observations,
            "failures": obj.failures,
        }
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")
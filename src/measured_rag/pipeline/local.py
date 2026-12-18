"""Local-first CPU RAG wiring: indexing, retrieval strategies, evidence, query, artifacts."""

from __future__ import annotations

import logging
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from measured_rag.domain.entities import RankedResult
from measured_rag.embeddings.hashing import HashingEmbedder
from measured_rag.generation.extractives import ExtractiveGenerator
from measured_rag.indexing.local_store import LocalVectorStore, LocalVectorStoreError
from measured_rag.observability import (
    emit_event,
    get_logger,
    get_request_id,
    new_request_id,
    reset_request_context,
    set_request_id,
)
from measured_rag.pipeline.query import RunArtifact, persist_run_artifact
from measured_rag.pipeline.reliability import apply_reliability_policy
from measured_rag.retrieval.base import Retriever
from measured_rag.retrieval.bm25 import BM25Retriever
from measured_rag.retrieval.hybrid import HybridRetriever
from measured_rag.retrieval.vector import DenseVectorRetriever


def create_local_embedder(dimension: int = 384, normalize: bool = True) -> HashingEmbedder:
    return HashingEmbedder(dimension=dimension, normalize=normalize)


def load_local_store(index_path: str | Path, **kwargs: Any) -> LocalVectorStore:
    return LocalVectorStore(Path(index_path), **kwargs)


def resolve_query_embedder(store: LocalVectorStore, embedder: Any | None = None) -> Any | None:
    """Return an embedder compatible with the loaded index for dense/hybrid queries.

    - If a compatible embedder is provided, it is returned (validated).
    - If none provided, resolves from index metadata; preserves legacy hashing-384 defaults.
    - Fails clearly when required embedder config is unknown or incompatible.
    """
    spec = store.resolve_embedding_spec() if hasattr(store, "resolve_embedding_spec") else {
        "embedding_type": None,
        "embedding_model_id": store.embedding_model_id,
        "embedding_dimension": store.embedding_dimension,
        "embedding_normalize": None,
        "legacy_defaulted": False,
        "unknown": store.embedding_dimension is None,
    }
    idx_dim = spec.get("embedding_dimension") or store.embedding_dimension
    idx_type = spec.get("embedding_type")
    idx_model = spec.get("embedding_model_id") or store.embedding_model_id
    idx_norm = spec.get("embedding_normalize")

    if embedder is not None:
        e_dim = getattr(embedder, "dimension", None)
        e_model = getattr(embedder, "model_id", None)
        e_type = getattr(embedder, "embedding_type", None)
        e_norm = getattr(embedder, "normalize", None)
        if idx_dim is not None and isinstance(e_dim, int) and e_dim != idx_dim:
            raise LocalVectorStoreError(
                f"incompatible embedding dimension: index expects {idx_dim}, embedder has {e_dim}"
            )
        if idx_model is not None and e_model is not None and str(e_model) != str(idx_model):
            raise LocalVectorStoreError(
                f"incompatible embedding_model_id: index expects {idx_model!r}, embedder has {e_model!r}"
            )
        if idx_type is not None and e_type is not None and str(e_type) != str(idx_type):
            raise LocalVectorStoreError(
                f"incompatible embedding type: index expects {idx_type!r}, embedder has {e_type!r}"
            )
        # if normalize known, require match when embedder declares it
        if idx_norm is not None and isinstance(e_norm, bool) and bool(e_norm) != bool(idx_norm):
            raise LocalVectorStoreError(
                f"incompatible embedding normalization: index expects normalize={idx_norm}, embedder has normalize={e_norm}"
            )
        return embedder

    # No embedder provided: try to resolve from index (preserve legacy hashing-384 behavior)
    if idx_type == "hashing" or (idx_type is None and isinstance(idx_model, str) and idx_model.startswith("hashing-")) or (idx_type is None and idx_dim in (None, 384) and idx_model in (None, "hashing-384")):
        dim = int(idx_dim) if isinstance(idx_dim, int) and idx_dim > 0 else 384
        norm = True if idx_norm is None else bool(idx_norm)
        resolved = HashingEmbedder(dimension=dim, normalize=norm)
        # validate resolved model id if index specifies one
        if idx_model is not None and getattr(resolved, "model_id", None) != idx_model:
            # allow hashing-{dim} equivalence; otherwise fail clearly
            if not (isinstance(idx_model, str) and idx_model.startswith("hashing-")):
                raise LocalVectorStoreError(
                    f"cannot resolve compatible query embedder for index embedding_model_id={idx_model!r}"
                )
        return resolved

    # Unknown/non-hashing config cannot be resolved safely without guessing
    raise LocalVectorStoreError(
        "cannot resolve a compatible query embedder from index metadata "
        f"(embedding_type={idx_type!r}, embedding_model_id={idx_model!r}, embedding_dimension={idx_dim!r}, "
        f"embedding_normalize={idx_norm!r}). Provide an explicit compatible embedder."
    )


def build_retriever(
    strategy: str,
    *,
    embedder: Any | None = None,
    store: LocalVectorStore | None = None,
    bm25_k1: float = 1.5,
    bm25_b: float = 0.75,
    rrf_k: int | float = 60,
    candidate_k: int | None = None,
) -> Retriever:
    name = (strategy or "dense").lower()
    if name in {"dense", "dense_vector", "vector"}:
        if embedder is None or store is None:
            raise ValueError("dense retrieval requires embedder and store")
        return DenseVectorRetriever(embedder=embedder, store=store)
    if name == "bm25":
        if store is None:
            raise ValueError("bm25 retrieval requires store")
        return BM25Retriever.from_store(store, k1=bm25_k1, b=bm25_b)
    if name in {"hybrid", "hybrid_rrf"}:
        if embedder is None or store is None:
            raise ValueError("hybrid retrieval requires embedder and store")
        dense = DenseVectorRetriever(embedder=embedder, store=store)
        sparse = BM25Retriever.from_store(store, k1=bm25_k1, b=bm25_b)
        return HybridRetriever(retrievers=[dense, sparse], rrf_k=rrf_k, candidate_k=candidate_k)
    raise ValueError(f"unsupported retrieval strategy: {strategy}")


def _source_info(store: LocalVectorStore | None, document_id: str | None) -> dict[str, Any] | None:
    if store is None or not document_id or not hasattr(store, "get_source"):
        return None
    try:
        return store.get_source(document_id)
    except Exception:
        return None


def assemble_evidence(
    results: list[RankedResult],
    store: LocalVectorStore | None = None,
    chunk_text_lookup: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    lookup = chunk_text_lookup or (store.chunk_texts() if store is not None else {})
    evidence: list[dict[str, Any]] = []
    for r in results:
        chunk = store.get_chunk(r.chunk_id) if store is not None and hasattr(store, "get_chunk") else None
        meta = dict(chunk.get("metadata") or {}) if isinstance(chunk, dict) else {}
        # merge retriever/result metadata without losing chunk metadata
        rmeta = dict(r.metadata or {})
        merged_meta = {**meta, **rmeta}
        doc_id = (chunk or {}).get("document_id") or merged_meta.get("document_id")
        prov = _source_info(store, str(doc_id) if doc_id else None)
        text = ""
        if isinstance(chunk, dict):
            text = str(chunk.get("text") or "")
        if not text:
            text = str(lookup.get(r.chunk_id, ""))
        evidence.append(
            {
                "chunk_id": r.chunk_id,
                "document_id": doc_id,
                "text": text,
                "score": float(r.score),
                "rank": int(r.rank),
                "source_strategy": r.source,
                "metadata": merged_meta,
                "provenance": prov,
            }
        )
    return evidence


def format_evidence_context(evidence: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    for ev in evidence:
        meta = ev.get("metadata") or {}
        prov = ev.get("provenance") or {}
        prov_info = prov.get("provenance") if isinstance(prov, dict) else None
        title = None
        src_url = None
        if isinstance(prov_info, dict):
            title = prov_info.get("title")
            src_url = prov_info.get("source_url")
        title = title or meta.get("source_title") or meta.get("title") or ev.get("document_id") or ev.get("chunk_id")
        src_url = src_url or meta.get("source_url")
        header = (
            f"[chunk_id={ev.get('chunk_id')} rank={ev.get('rank')} score={float(ev.get('score', 0.0)):.4f} "
            f"source={title} document_id={ev.get('document_id')} url={src_url}]"
        )
        blocks.append(f"{header}\n{ev.get('text', '')}")
    return "\n\n".join(blocks)


def run_local_query(
    question: str,
    *,
    strategy: str = "dense",
    index_path: str | Path | None = None,
    store: LocalVectorStore | None = None,
    embedder: Any | None = None,
    generator: Any | None = None,
    top_k: int = 5,
    bm25_k1: float = 1.5,
    bm25_b: float = 0.75,
    rrf_k: int | float = 60,
    candidate_k: int | None = None,
    persist_dir: str | Path | None = None,
    config: dict[str, Any] | None = None,
    experiment_id: str | None = None,
    request_id: str | None = None,
) -> dict[str, Any]:
    """Run a CPU-local query over a persisted LocalVectorStore and persist an artifact."""
    owns_store = store is None
    if store is None:
        if index_path is None:
            raise ValueError("index_path or store is required")
        store = load_local_store(index_path)
    if embedder is None and strategy.lower() in {"dense", "dense_vector", "vector", "hybrid", "hybrid_rrf"}:
        embedder = resolve_query_embedder(store, None)
    elif embedder is not None and strategy.lower() in {"dense", "dense_vector", "vector", "hybrid", "hybrid_rrf"}:
        embedder = resolve_query_embedder(store, embedder)
    if generator is None:
        generator = ExtractiveGenerator()

    try:
        retriever = build_retriever(
            strategy,
            embedder=embedder,
            store=store,
            bm25_k1=bm25_k1,
            bm25_b=bm25_b,
            rrf_k=rrf_k,
            candidate_k=candidate_k,
        )
    except Exception:
        if owns_store and store is not None and hasattr(store, "close"):
            try:
                store.close()
            except Exception:
                pass
        raise

    resolved_request_id = request_id or get_request_id() or new_request_id()
    token = set_request_id(resolved_request_id)
    logger = get_logger(__name__)
    try:
        query_started = time.perf_counter()
        emit_event(logger, "query_received", request_id=resolved_request_id, stage="query", outcome="started")
        t0 = time.perf_counter()
        try:
            retrieved = retriever.retrieve(question, top_k=top_k)
            retrieval_ms = (time.perf_counter() - t0) * 1000.0
            emit_event(
                logger,
                "retrieval_completed",
                request_id=resolved_request_id,
                stage="retrieval",
                outcome="success",
                duration_ms=retrieval_ms,
                retrieved_count=len(retrieved),
                strategy=strategy,
                top_k=top_k,
            )
        except Exception:
            retrieval_ms = (time.perf_counter() - t0) * 1000.0
            emit_event(
                logger,
                "retrieval_failed",
                level=logging.ERROR,
                request_id=resolved_request_id,
                stage="retrieval",
                outcome="retrieval_failure",
                duration_ms=retrieval_ms,
            )
            emit_event(
                logger,
                "query_failed",
                level=logging.ERROR,
                request_id=resolved_request_id,
                stage="query",
                outcome="retrieval_failure",
                duration_ms=(time.perf_counter() - query_started) * 1000.0,
            )
            raise
        evidence = assemble_evidence(retrieved, store=store)
        context = format_evidence_context(evidence)
        prompt = (
            "You are a cybersecurity assistant. Answer using ONLY the provided context. "
            "If insufficient, state that the answer is not supported by the provided context. "
            "Cite chunk_ids.\n\n"
            f"Question:\n{question}\n\nContext:\n{context}\n\nAnswer:"
        )

        gen_started = time.perf_counter()
        emit_event(logger, "generation_started", request_id=resolved_request_id, stage="generation", outcome="started")
        try:
            gen = generator.generate(prompt, question=question, evidence=evidence, retrieved=retrieved, chunk_texts=store.chunk_texts())
            generation_ms = (time.perf_counter() - gen_started) * 1000.0
            emit_event(
                logger,
                "generation_completed",
                request_id=resolved_request_id,
                stage="generation",
                outcome="success",
                duration_ms=generation_ms,
            )
        except Exception:
            generation_ms = (time.perf_counter() - gen_started) * 1000.0
            emit_event(
                logger,
                "generation_failed",
                level=logging.ERROR,
                request_id=resolved_request_id,
                stage="generation",
                outcome="generation_failure",
                duration_ms=generation_ms,
            )
            emit_event(
                logger,
                "query_failed",
                level=logging.ERROR,
                request_id=resolved_request_id,
                stage="query",
                outcome="generation_failure",
                duration_ms=(time.perf_counter() - query_started) * 1000.0,
            )
            raise
        end_to_end_ms = (time.perf_counter() - t0) * 1000.0

        gen_raw = gen.raw if isinstance(getattr(gen, "raw", None), dict) else {}
        mode = gen_raw.get("mode") or (gen.provider if isinstance(gen.provider, str) else None)
        decision = apply_reliability_policy(
            question=question,
            evidence=evidence,
            generation=gen,
            raw=gen_raw,
            mode=mode,
            provider=gen.provider,
        )

        cv = getattr(decision, "citation_validation", None)
        emit_event(
            logger,
            "citation_validation_completed",
            request_id=resolved_request_id,
            stage="citation_validation",
            outcome="success",
        valid_count=len(cv.get("valid_citations", [])) if isinstance(cv, dict) else 0,
        invalid_count=len(cv.get("invalid_citations", [])) if isinstance(cv, dict) else 0,
        )
        if not evidence:
            emit_event(logger, "no_relevant_documents", request_id=resolved_request_id, stage="retrieval", outcome="no_relevant_documents")
        if getattr(decision, "refused", False):
            emit_event(logger, "refusal_produced", request_id=resolved_request_id, stage="generation", outcome="refusal")

        usage = gen.usage if getattr(gen, "usage", None) is not None else "N/A"
        run_config = dict(config or {})
        run_config.update(
            {
                "strategy": strategy,
                "top_k": top_k,
                "bm25_k1": bm25_k1,
                "bm25_b": bm25_b,
                "rrf_k": rrf_k,
                "candidate_k": candidate_k,
                "index_path": str(index_path) if index_path is not None else None,
            }
        )

        artifact = RunArtifact(
            run_id=str(uuid.uuid4()),
            timestamp_utc=datetime.now(UTC).isoformat(),
            experiment_id=experiment_id,
            strategy=getattr(retriever, "strategy_name", strategy),
            question=question,
            config=run_config,
            retrieved=[
                {
                    "chunk_id": ev["chunk_id"],
                    "score": ev["score"],
                    "rank": ev["rank"],
                    "source": ev.get("source_strategy"),
                    "metadata": ev.get("metadata") or {},
                    "document_id": ev.get("document_id"),
                }
                for ev in evidence
            ],
            prompt=prompt,
            answer=decision.answer_text,
            answer_metadata={
                "provider": getattr(gen, "provider", None),
                "model": getattr(gen, "model", None),
                "generation_latency_ms": getattr(gen, "latency_ms", None),
                "citations": decision.citations,
                "refused": decision.refused,
                "refusal_reason": decision.refusal_reason,
                "mode": gen_raw.get("mode", getattr(gen, "provider", None)),
                "relevance": decision.relevance,
                "raw_keys": list(gen_raw.keys()),
                "citation_validation": decision.citation_validation,
                "grounding": decision.grounding,
                "selected_chunk_ids": decision.selected_chunk_ids,
                "generator_raw": decision.generator_raw,
                "normalized_raw": decision.normalized_raw,
            },
            measurements={
                "retrieval_latency_ms": retrieval_ms,
                "end_to_end_latency_ms": end_to_end_ms,
                "model_token_usage": usage,  # recorded if available else N/A; never estimated
                "indexing_cost": "N/A (separate indexing run)",
                "top_k": top_k,
                "retrieved_count": len(evidence),
            },
        )

        artifact_path = None
        if persist_dir is not None:
            artifact_path = persist_run_artifact(artifact, persist_dir)

        emit_event(
            logger,
            "query_completed",
            request_id=resolved_request_id,
            stage="query",
            outcome="success",
            duration_ms=(time.perf_counter() - query_started) * 1000.0,
        )
    finally:
        if owns_store and store is not None and hasattr(store, "close"):
            try:
                store.close()
            except Exception as cleanup_exc:
                emit_event(
                    logger,
                    "resource_cleanup_failed",
                    level=logging.ERROR,
                    request_id=resolved_request_id,
                    stage="resource_cleanup",
                    outcome="cleanup_failure",
                )
                if sys.exc_info()[0] is None:
                    raise RuntimeError("resource cleanup failed") from cleanup_exc
        reset_request_context(token)
    return {
        "artifact": artifact,
        "artifact_path": str(artifact_path) if artifact_path else None,
        "question": question,
        "strategy": artifact.strategy,
        "answer": decision.answer_text,
        "citations": decision.citations,
        "refused": decision.refused,
        "evidence": evidence,
        "retrieved": retrieved,
        "measurements": artifact.measurements,
    }

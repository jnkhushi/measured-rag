"""Baseline query pipeline and artifact persistence (M1)."""

from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from measured_rag.domain.entities import RankedResult
from measured_rag.generation.base import GenerationResult, LLMProvider
from measured_rag.generation.prompts import build_grounded_prompt, format_context
from measured_rag.pipeline.reliability import apply_reliability_policy
from measured_rag.retrieval.base import Retriever

_TOKEN_RE = re.compile(r"[A-Za-z0-9_\-]+")
_STOPWORDS = {
    "a", "an", "the", "and", "or", "to", "of", "in", "on", "for", "with", "by", "is", "are", "was",
    "were", "be", "been", "being", "what", "how", "why", "when", "where", "which", "who", "whom",
    "do", "does", "did", "can", "could", "should", "would", "about", "into", "from", "as", "at",
    "it", "its", "this", "that", "these", "those", "i", "you", "we", "they", "me", "my", "your",
}


@dataclass
class RunArtifact:
    run_id: str
    timestamp_utc: str
    experiment_id: str | None
    strategy: str
    question: str
    config: dict[str, Any]
    retrieved: list[dict[str, Any]]
    prompt: str
    answer: str
    answer_metadata: dict[str, Any] = field(default_factory=dict)
    measurements: dict[str, Any] = field(default_factory=dict)


def persist_run_artifact(artifact: RunArtifact, output_dir: str | Path) -> Path:
    from measured_rag.deployment import ensure_writable

    ensure_writable("saving run artifacts")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{artifact.run_id}.json"
    path.write_text(json.dumps(asdict(artifact), indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def _tokens(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text or "")]


def _meaningful_tokens(text: str) -> set[str]:
    toks = [t for t in _tokens(text) if len(t) >= 3 and t not in _STOPWORDS]
    return set(toks)


def assess_question_evidence_relevance(question: str, retrieved: list[RankedResult], chunk_texts: dict[str, str]) -> dict[str, Any]:
    q = _meaningful_tokens(question)
    if not retrieved:
        return {"relevant": False, "reason": "no_retrieved_evidence", "question_terms": sorted(q), "overlap_count": 0}
    if not q:
        # cannot reliably assess lexical relevance; do not force refusal
        return {"relevant": True, "reason": "no_meaningful_question_terms", "question_terms": [], "overlap_count": 0}
    total_overlap = 0
    max_overlap = 0
    any_overlap = False
    for r in retrieved:
        text = chunk_texts.get(r.chunk_id, "")
        et = _meaningful_tokens(text)
        overlap = len(q & et)
        total_overlap += overlap
        if overlap > max_overlap:
            max_overlap = overlap
        if overlap > 0:
            any_overlap = True
    relevant = any_overlap
    reason = "lexical_overlap" if relevant else "insufficient_lexical_overlap"
    return {
        "relevant": relevant,
        "reason": reason,
        "question_terms": sorted(q),
        "overlap_count": total_overlap,
        "max_overlap": max_overlap,
    }


@dataclass
class BaselineRAGPipeline:
    retriever: Retriever
    generator: LLMProvider
    chunk_text_lookup: dict[str, str]
    strategy_name: str = "dense_vector"
    experiment_id: str | None = None
    default_top_k: int = 5

    def run(
        self, question: str, top_k: int | None = None, config: dict[str, Any] | None = None
    ) -> RunArtifact:
        run_config = config or {}
        effective_top_k = self.default_top_k if top_k is None else top_k
        t0 = time.perf_counter()
        retrieved = self.retriever.retrieve(question, top_k=effective_top_k)
        retrieval_ms = (time.perf_counter() - t0) * 1000.0

        context = format_context(retrieved, self.chunk_text_lookup)
        prompt = build_grounded_prompt(question, context)
        evidence = []
        for r in retrieved:
            text = self.chunk_text_lookup.get(r.chunk_id, "")
            evidence.append(
                {
                    "chunk_id": r.chunk_id,
                    "text": text,
                    "score": float(r.score),
                    "rank": int(r.rank),
                    "metadata": dict(r.metadata or {}),
                    "document_id": (r.metadata or {}).get("document_id"),
                }
            )
        gen: GenerationResult = self.generator.generate(
            prompt,
            question=question,
            evidence=evidence,
            retrieved=retrieved,
            chunk_texts=self.chunk_text_lookup,
        )
        end_to_end_ms = (time.perf_counter() - t0) * 1000.0

        gen_raw = gen.raw if isinstance(gen.raw, dict) else {}
        mode = gen_raw.get("mode") or (gen.provider if isinstance(gen.provider, str) else None)
        decision = apply_reliability_policy(
            question=question,
            evidence=evidence,
            generation=gen,
            raw=gen_raw,
            mode=mode,
            provider=gen.provider,
        )

        usage = gen.usage if gen.usage is not None else "N/A"
        retrieved_records = []
        for r in retrieved:
            rec = _ranked_to_dict(r)
            rec["text"] = self.chunk_text_lookup.get(r.chunk_id, "")
            retrieved_records.append(rec)

        answer_metadata = {
            "provider": gen.provider,
            "model": gen.model,
            "generation_latency_ms": gen.latency_ms,
            "citations": decision.citations,
            "refused": decision.refused,
            "refusal_reason": decision.refusal_reason,
            "mode": gen_raw.get("mode", gen.provider),
            "relevance": decision.relevance,
            "raw_keys": list(gen_raw.keys()) if isinstance(gen.raw, dict) else [],
            "citation_validation": decision.citation_validation,
            "grounding": decision.grounding,
            "selected_chunk_ids": decision.selected_chunk_ids,
            "generator_raw": decision.generator_raw,
            "normalized_raw": decision.normalized_raw,
        }

        artifact = RunArtifact(
            run_id=str(uuid.uuid4()),
            timestamp_utc=datetime.now(UTC).isoformat(),
            experiment_id=self.experiment_id,
            strategy=self.strategy_name,
            question=question,
            config=run_config,
            retrieved=retrieved_records,
            prompt=prompt,
            answer=decision.answer_text,
            answer_metadata=answer_metadata,
            measurements={
                "retrieval_latency_ms": retrieval_ms,
                "end_to_end_latency_ms": end_to_end_ms,
                "model_token_usage": usage,  # recorded if available else N/A; never estimated
                "indexing_cost": "N/A (separate indexing run)",
                "top_k": effective_top_k,
                "retrieved_count": len(retrieved_records),
            },
        )
        return artifact


def _ranked_to_dict(r: RankedResult) -> dict[str, Any]:
    return {"chunk_id": r.chunk_id, "score": r.score, "rank": r.rank, "source": r.source, "metadata": r.metadata}

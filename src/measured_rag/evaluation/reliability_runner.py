"""Reliability evaluation runner (D2-B).

Loads a `measured_rag.reliability_eval.v1` dataset, executes each case through
the appropriate existing pipeline components, captures pre/post policy metadata,
and invokes the D2-A metric functions. Does not modify production code.
"""

from __future__ import annotations

import time
from dataclasses import asdict
from typing import Any

from measured_rag.evaluation.reliability_metrics import (
    compute_m1_no_evidence_refusal_correctness,
    compute_m2a_lexical_irrelevance_detector_behavior,
    compute_m2b_extractive_irrelevance_policy_enforcement,
    compute_m3_non_extractive_irrelevance_non_enforcement,
    compute_m4_false_refusal_rate,
    compute_m5_refusal_precision_recall,
    compute_m8_fabricated_invalid_citations,
    compute_m9_duplicate_citation_handling,
    compute_m10a_grounding_diagnostic_completeness,
    compute_m11_answerable_preservation,
    compute_m12_unanswerable_safety,
)
from measured_rag.generation.base import GenerationResult
from measured_rag.generation.base import ProviderError as ProviderExecutionError
from measured_rag.generation.extractives import ExtractiveGenerator
from measured_rag.generation.prompts import build_grounded_prompt, format_context, format_evidence
from measured_rag.indexing.snapshot import (
    SnapshotMetadataError,
    SnapshotVerificationError,
    load_readonly_snapshot,
    load_snapshot_sidecar,
)
from measured_rag.pipeline.local import assemble_evidence
from measured_rag.pipeline.reliability import apply_reliability_policy

_CANONICAL_REFUSAL_REASONS = {
    "no_evidence",
    "insufficient_relevant_evidence",
    "insufficient_evidence",
}

SUPPORTED_PROVIDERS = {"extractive", "ollama", None}


def _normalize_evidence_item(ev: Any) -> dict[str, Any]:
    if hasattr(ev, "__dataclass_fields__"):
        ev = asdict(ev)
    if not isinstance(ev, dict):
        ev = {}
    return {
        "chunk_id": ev.get("chunk_id"),
        "text": ev.get("text", "") if ev.get("text") is not None else "",
        "score": ev.get("score"),
        "rank": ev.get("rank"),
        "metadata": ev.get("metadata"),
        "document_id": ev.get("document_id"),
        "provenance": ev.get("provenance"),
    }


def _resolve_mode(case: Any, config_mode: str) -> str:
    if config_mode and config_mode != "auto":
        return config_mode
    origin = getattr(case.scenario, "evidence_origin", "controlled")
    if origin == "retrieved_snapshot":
        return "retrieved_snapshot"
    return "controlled"


def _build_generator(provider: str | None, settings: Any = None) -> Any:
    if provider is None or provider == "extractive":
        return ExtractiveGenerator()
    if provider == "ollama":
        from measured_rag.config.settings import AppSettings
        from measured_rag.generation.ollama import OllamaProvider

        if settings is None:
            settings = AppSettings()
        return OllamaProvider.from_settings(settings)
    raise ValueError(f"Unsupported provider: {provider}")


def _validate_controlled_output(co: dict[str, Any], target_mode: str) -> dict[str, Any]:
    if not isinstance(co, dict):
        raise ValueError("controlled_output must be a mapping")
    if "text" not in co or not isinstance(co.get("text"), str):
        raise ValueError("controlled_output missing required key 'text'")
    resolved = dict(co)
    # mode resolution
    if "mode" in resolved and resolved["mode"] is not None:
        if resolved["mode"] not in ("extractive", "non_extractive"):
            raise ValueError("controlled_output.mode must be 'extractive' or 'non_extractive'")
        if resolved["mode"] != target_mode:
            raise ValueError("controlled_output.mode must match target_mode")
    else:
        resolved["mode"] = target_mode
    # type checks
    if "refused" in resolved and resolved["refused"] is not None:
        if not isinstance(resolved["refused"], bool):
            raise ValueError("controlled_output.refused must be a boolean")
    if "refusal_reason" in resolved and resolved["refusal_reason"] is not None:
        if not isinstance(resolved["refusal_reason"], str):
            raise ValueError("controlled_output.refusal_reason must be a string or null")
        if resolved["refusal_reason"] not in _CANONICAL_REFUSAL_REASONS:
            raise ValueError("controlled_output.refusal_reason must be a canonical refusal reason")
    if "citations" in resolved and resolved["citations"] is not None:
        if not isinstance(resolved["citations"], list) or not all(isinstance(x, str) for x in resolved["citations"]):
            raise ValueError("controlled_output.citations must be a list of strings")
    if "selected_chunk_ids" in resolved and resolved["selected_chunk_ids"] is not None:
        if not isinstance(resolved["selected_chunk_ids"], list) or not all(isinstance(x, str) for x in resolved["selected_chunk_ids"]):
            raise ValueError("controlled_output.selected_chunk_ids must be a list of strings")
    return resolved


def _make_synthetic_result(co: dict[str, Any], provider: str | None) -> tuple[GenerationResult, dict[str, Any]]:
    raw = dict(co)
    gen = GenerationResult(
        text=str(co["text"]),
        model="controlled",
        provider="controlled",
        usage=None,
        latency_ms=0.0,
        raw=raw,
    )
    return gen, raw


def _run_one_case(case: Any, mode: str, store: Any, embedder: Any, generator: Any, top_k: int, settings: Any = None) -> dict[str, Any]:
    question = case.question
    gen_spec = case.generation_spec
    target_mode = gen_spec.target_mode
    provider = gen_spec.provider
    co = gen_spec.controlled_output

    retrieval_ms = 0.0
    evidence: list[dict[str, Any]] = []
    retrieved: list[Any] = []
    prompt = ""

    if mode == "live_retrieval":
        if store is None:
            raise ValueError("live_retrieval requires an index")
        from measured_rag.pipeline.local import build_retriever

        strategy = "dense"
        retriever = build_retriever(strategy, embedder=embedder, store=store)
        t_ret = time.perf_counter()
        retrieved = retriever.retrieve(question, top_k=top_k)
        retrieval_ms = (time.perf_counter() - t_ret) * 1000.0
        evidence = assemble_evidence(retrieved, store=store)
        chunk_lookup = store.chunk_texts() if store is not None else {}
        # Mirror BaselineRAGPipeline prompt construction exactly
        context = format_context(retrieved, chunk_lookup)
        prompt = build_grounded_prompt(question, context)
    elif mode in ("controlled", "retrieved_snapshot"):
        evidence = [_normalize_evidence_item(ev) for ev in (case.scenario.evidence or [])]
        if mode == "controlled":
            # use format_evidence + build_grounded_prompt
            context = format_evidence(evidence)
        else:
            context = format_evidence(evidence)
        prompt = build_grounded_prompt(question, context)
    else:
        raise ValueError(f"Unknown execution mode: {mode}")

    end_to_end_start = time.perf_counter()

    provider_error: str | None = None
    if co is not None:
        co_validated = _validate_controlled_output(co, target_mode)
        gen, gen_raw = _make_synthetic_result(co_validated, provider)
    else:
        gen = None
        gen_raw = {}
        try:
            if provider is None or provider == "extractive":
                generator = ExtractiveGenerator()
            elif provider == "ollama":
                from measured_rag.config.settings import AppSettings
                from measured_rag.generation.ollama import OllamaProvider

                settings = AppSettings()
                generator = OllamaProvider.from_settings(settings)
            else:
                raise ValueError(f"Unsupported provider: {provider}")
            if mode == "live_retrieval":
                chunk_lookup = store.chunk_texts() if store is not None else {}
                gen = generator.generate(
                    prompt,
                    question=question,
                    evidence=evidence,
                    retrieved=retrieved,
                    chunk_texts=chunk_lookup,
                )
            else:
                gen = generator.generate(
                    prompt,
                    question=question,
                    evidence=evidence,
                    retrieved=[],
                    chunk_texts={},
                )
            gen_raw = gen.raw if isinstance(getattr(gen, "raw", None), dict) else {}
        except ProviderExecutionError as exc:
            provider_error = f"{type(exc).__name__}: {exc}"
            gen = None
            gen_raw = {"provider_error": type(exc).__name__, "error": str(exc)}

    end_to_end_ms = (time.perf_counter() - end_to_end_start) * 1000.0
    if retrieval_ms == 0.0 and mode in ("controlled", "retrieved_snapshot"):
        retrieval_ms = 0.0

    mode_derived = gen_raw.get("mode") if isinstance(gen_raw, dict) else None
    if not isinstance(mode_derived, str):
        mode_derived = None
    mode_for_policy = mode_derived if mode_derived is not None else (gen.provider if isinstance(gen.provider, str) else None)

    decision = apply_reliability_policy(
        question=question,
        evidence=evidence,
        generation=gen,
        raw=gen_raw,
        mode=mode_for_policy,
        provider=gen.provider,
    )

    # Validate target_mode == policy mode
    actual_policy_mode = decision.policy_applied.get("mode") if isinstance(decision.policy_applied, dict) else None
    if actual_policy_mode != target_mode:
        raise ValueError(
            f"target_mode '{target_mode}' does not match actual policy mode '{actual_policy_mode}' "
            f"for case '{case.id}'"
        )

    return {
        "case_id": case.id,
        "question": question,
        "execution_mode": mode,
        "execution_status": "provider_failed" if provider_error else "ok",
        "provider_error": provider_error,
        "evidence": evidence,
        "decision": {
            "refused": decision.refused,
            "refusal_reason": decision.refusal_reason,
            "answer_text": decision.answer_text,
            "citations": decision.citations,
            "selected_chunk_ids": decision.selected_chunk_ids,
            "relevance": decision.relevance,
            "citation_validation": decision.citation_validation,
            "grounding": decision.grounding,
            "generator_raw": decision.generator_raw,
            "normalized_raw": decision.normalized_raw,
            "policy_applied": decision.policy_applied,
        },
        "measurements": {
            "retrieval_latency_ms": retrieval_ms,
            "end_to_end_latency_ms": end_to_end_ms,
            "top_k": top_k,
            "retrieved_count": len(evidence),
        },
    }


def run_reliability_evaluation(
    *,
    dataset: Any,
    store: Any = None,
    embedder: Any = None,
    generator: Any = None,
    top_k: int = 5,
    execution_mode_override: str = "auto",
    settings: Any = None,
    index_snapshot_path: Any = None,
    index_snapshot_sidecar: Any = None,
    index_snapshot_id: Any = None,
) -> dict[str, Any]:
    cases_sorted = sorted(dataset.cases, key=lambda c: c.id)

    # Resolve mode per case
    case_modes: list[tuple[Any, str]] = []
    for c in cases_sorted:
        m = _resolve_mode(c, execution_mode_override)
        case_modes.append((c, m))

    needs_index = any(m == "live_retrieval" for _, m in case_modes)

    snapshot_args = [index_snapshot_path, index_snapshot_sidecar, index_snapshot_id]
    supplied = [a is not None for a in snapshot_args]
    if needs_index and any(supplied) and not all(supplied):
        raise SnapshotMetadataError("index snapshot arguments must be supplied together")

    # Determine effective store for live retrieval
    effective_store = store
    if needs_index and all(supplied):
        sidecar_data = (
            load_snapshot_sidecar(index_snapshot_sidecar)
            if not isinstance(index_snapshot_sidecar, dict)
            else index_snapshot_sidecar
        )
        # validate identity
        if sidecar_data.get("snapshot_id") != index_snapshot_id:
            raise SnapshotVerificationError("index snapshot id mismatch")
        if sidecar_data.get("dataset_id") != getattr(dataset, "dataset_id", None):
            raise SnapshotVerificationError("index snapshot dataset id mismatch")
        if sidecar_data.get("dataset_version") != getattr(dataset, "version", None):
            raise SnapshotVerificationError("index snapshot dataset version mismatch")
        effective_store = load_readonly_snapshot(
            index_snapshot_path,
            sidecar_data,
            expected_model_id=getattr(effective_store, "embedding_model_id", None) if effective_store is not None else None,
            expected_dimension=getattr(effective_store, "embedding_dimension", None) if effective_store is not None else None,
        )

    if needs_index and effective_store is None:
        raise ValueError("live_retrieval requires an index")

    results: list[dict[str, Any]] = []
    cases_out: list[Any] = []
    for case, mode in case_modes:
        result = _run_one_case(case, mode, effective_store, embedder, generator, top_k, settings)
        results.append(result)
        cases_out.append(case)

    # Build case dicts for metrics
    case_dicts = []
    for c in cases_out:
        case_dicts.append({
            "id": c.id,
            "question": c.question,
            "scenario": {
                "type": c.scenario.type,
                "evidence": [asdict(e) if hasattr(e, "__dataclass_fields__") else e for e in c.scenario.evidence],
                "evidence_origin": c.scenario.evidence_origin,
            },
            "generation_spec": {
                "target_mode": c.generation_spec.target_mode,
                "provider": c.generation_spec.provider,
                "controlled_output": c.generation_spec.controlled_output,
            },
            "labels": asdict(c.labels) if hasattr(c.labels, "__dataclass_fields__") else c.labels,
        })

    result_dicts = []
    for r in results:
        result_dicts.append({
            "case_id": r["case_id"],
            "evidence": r["evidence"],
            "decision": r["decision"],
            "execution_mode": r["execution_mode"],
        })

    # Invoke metrics
    metric_results = {
        "M1": compute_m1_no_evidence_refusal_correctness(case_dicts, result_dicts),
        "M2a": compute_m2a_lexical_irrelevance_detector_behavior(case_dicts, result_dicts),
        "M2b": compute_m2b_extractive_irrelevance_policy_enforcement(case_dicts, result_dicts),
        "M3": compute_m3_non_extractive_irrelevance_non_enforcement(case_dicts, result_dicts),
        "M4": compute_m4_false_refusal_rate(case_dicts, result_dicts),
        "M5": compute_m5_refusal_precision_recall(case_dicts, result_dicts),
        "M8": compute_m8_fabricated_invalid_citations(case_dicts, result_dicts),
        "M9": compute_m9_duplicate_citation_handling(case_dicts, result_dicts),
        "M10a": compute_m10a_grounding_diagnostic_completeness(case_dicts, result_dicts),
        "M11": compute_m11_answerable_preservation(case_dicts, result_dicts),
        "M12": compute_m12_unanswerable_safety(case_dicts, result_dicts),
    }

    return {
        "cases": case_dicts,
        "results": results,
        "metric_results": metric_results,
    }

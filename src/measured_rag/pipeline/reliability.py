"""Shared post-generation reliability policy for query pipelines (P2 Stage C1).

Deterministic, additive normalization of relevance assessment, citation
validation, and grounding assessment. Used by baseline and local pipelines to
produce consistent results for equivalent generator modes without modifying
Stage A/B generation contracts.

Structural invariants (not configurable):
- Non-extractive lexical relevance failure NEVER independently triggers refusal.
- Citation-validation failure NEVER independently triggers refusal.
- Missing citations NEVER independently trigger refusal.
- Weak lexical grounding NEVER independently triggers refusal.
- No configuration option enables these behaviors.

Grounding assessment is heuristic/reporting-only for both modes and never
independently triggers refusal. Invalid/fabricated citation IDs are never marked
valid and never exposed as verified/effective citations.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from measured_rag.generation.base import GenerationResult
from measured_rag.generation.validation import (
    assess_evidence_relevance,
    assess_grounding,
    validate_citations,
)

# Canonical refusal reasons (must remain exactly these strings)
NO_EVIDENCE: str = "no_evidence"
INSUFFICIENT_RELEVANT_EVIDENCE: str = "insufficient_relevant_evidence"
INSUFFICIENT_EVIDENCE: str = "insufficient_evidence"

_CANONICAL_REFUSAL_REASONS = {
    NO_EVIDENCE,
    INSUFFICIENT_RELEVANT_EVIDENCE,
    INSUFFICIENT_EVIDENCE,
}

Mode = Literal["extractive", "non_extractive"]


@dataclass(frozen=True)
class ReliabilityPolicyConfig:
    """Safe, backward-compatible defaults. No retriever-score thresholds, no LLM verifier.

    Structural invariants (not configurable):
      - Non-extractive lexical relevance failure NEVER independently triggers refusal.
      - Citation-validation failure NEVER independently triggers refusal.
      - Missing citations NEVER independently trigger refusal.
      - Weak lexical grounding NEVER independently triggers refusal.
      - No configuration option enables these behaviors.
    """

    # --- Relevance assessment (heuristic, lexical) — always computed/reported for both modes ---
    relevance_min_overlap: int = 1
    relevance_min_chunks_with_overlap: int = 1
    treat_no_meaningful_question_terms_as_relevant: bool = True
    # Mode-specific relevance ENFORCEMENT:
    # - extractive: configurable/preserved (default True) to maintain existing extractive behavior.
    # - non-extractive: structurally NON-ENFORCING (no field; cannot be enabled).
    enforce_irrelevance_refusal_for_extractive: bool = True

    # --- No-evidence enforcement (both modes) — unchanged ---
    enforce_no_evidence_refusal: bool = True

    # --- Grounding assessment (heuristic, lexical support) — REPORTING-ONLY for both modes ---
    # Structurally NON-ENFORCING: never independently triggers refusal; no enforcement/enable field.
    grounding_min_support_overlap: int = 1
    require_citations_for_nonempty_answer: bool = True
    treat_no_meaningful_answer_terms_as_supported: bool = False

    # --- Citation validation/reporting (deterministic) ---
    # Structurally NON-ENFORCING for refusal: citation-validation failure and missing citations never
    # independently trigger refusal (for any mode where disallowed by policy); no enable field.
    # Only valid, in-evidence, deduplicated IDs may be exposed as verified/effective citations.
    # Invalid IDs are never marked valid and never exposed as verified.


@dataclass(frozen=True)
class ReliabilityDecision:
    """Deterministic, additive policy outcome for one query result (shared by both pipelines)."""

    refused: bool
    refusal_reason: str | None  # canonical reason or None
    answer_text: str  # preserved or deterministically replaced per table
    citations: list[str]  # EFFECTIVE/VERIFIED only (valid, in-evidence, deduped) — never invalid/fabricated
    selected_chunk_ids: list[str]  # aligned with effective/selected citations when applicable
    relevance: dict[str, Any]  # normalized relevance ASSESSMENT (heuristic) + additive fields/limitations
    citation_validation: dict[str, Any]  # deterministic validation (includes claimed/invalid/duplicate/missing detail)
    grounding: dict[str, Any]  # grounding ASSESSMENT (heuristic, reporting-only)
    generator_raw: dict[str, Any]  # original raw (or {}), traceability
    normalized_raw: dict[str, Any] = field(default_factory=dict)  # additive merged view, preserves existing keys
    policy_applied: dict[str, Any] = field(default_factory=dict)  # additive diagnostics


def normalize_evidence_items(
    evidence: Sequence[Mapping[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Deterministic normalization to items with at least {'chunk_id': str, 'text': str, ...}; stable order."""
    if evidence is None:
        return []
    if isinstance(evidence, (str, bytes)) or not isinstance(evidence, Sequence):
        return []
    items: list[dict[str, Any]] = []
    for ev in evidence:
        if not isinstance(ev, Mapping):
            continue
        cid_raw = ev.get("chunk_id", ev.get("id"))
        if cid_raw is None:
            continue
        try:
            cid = str(cid_raw)
        except Exception:
            continue
        item = dict(ev)
        item["chunk_id"] = cid
        text_raw = ev.get("text", ev.get("chunk_text", ""))
        try:
            item["text"] = "" if text_raw is None else str(text_raw)
        except Exception:
            item["text"] = ""
        items.append(item)
    return items


def _evidence_chunk_ids(evidence_items: Sequence[Mapping[str, Any]]) -> list[str]:
    ids: list[str] = []
    seen: set[str] = set()
    for ev in evidence_items:
        cid = ev.get("chunk_id")
        if cid is None:
            continue
        cid_str = str(cid)
        if cid_str not in seen:
            seen.add(cid_str)
            ids.append(cid_str)
    return ids


def detect_generation_mode(
    generation: GenerationResult | None = None,
    raw: Mapping[str, Any] | None = None,
    mode: str | None = None,
    provider: str | None = None,
) -> Mode:
    """Deterministic mode detection: 'extractive' if indicated, else 'non_extractive'."""
    if mode == "extractive":
        return "extractive"
    if isinstance(raw, Mapping) and str(raw.get("mode") or "").lower() == "extractive":
        return "extractive"
    prov = provider
    if prov is None and generation is not None:
        prov = generation.provider
    if isinstance(prov, str) and prov.lower() == "extractive":
        return "extractive"
    # also detect ExtractiveGenerator instances by provider_name/model_name hints in generation
    if generation is not None:
        if getattr(generation, "provider", None) == "extractive":
            return "extractive"
        if getattr(generation, "model", None) == "extractive-v1" and isinstance(raw, Mapping) and raw.get("mode") == "extractive":
            return "extractive"
    return "non_extractive"


def _safe_str(value: Any) -> str:
    try:
        return "" if value is None else str(value)
    except Exception:
        return ""


def _no_evidence_text() -> str:
    return (
        "Answer is not supported by the provided context: no retrieved evidence was available. "
        "Citations: []"
    )


def _irrelevant_evidence_text(available_chunk_ids: Sequence[str]) -> str:
    return (
        "Answer is not supported by the provided context: retrieved evidence does not appear relevant "
        "to the question. "
        f"Retrieved chunk_ids: {list(available_chunk_ids)}"
    )


def _is_canonical_refusal_text_for_no_evidence(text: str, reason: str | None) -> bool:
    if reason != NO_EVIDENCE:
        return False
    low = (text or "").lower()
    return "no retrieved evidence" in low and "not supported" in low


def _is_canonical_refusal_text_for_irrelevant(text: str, reason: str | None) -> bool:
    if reason != INSUFFICIENT_RELEVANT_EVIDENCE:
        return False
    low = (text or "").lower()
    return "does not appear relevant" in low and "not supported" in low


def _claimed_citations_from_raw(raw: Mapping[str, Any]) -> Any:
    for key in ("claimed_citations", "citations", "selected_chunk_ids"):
        if key in raw:
            return raw.get(key)
    return None


def apply_reliability_policy(
    *,
    question: str,
    evidence: Sequence[Mapping[str, Any]] | None,
    generation: GenerationResult | None = None,
    answer_text: str | None = None,
    raw: Mapping[str, Any] | None = None,
    mode: str | None = None,
    provider: str | None = None,
    config: ReliabilityPolicyConfig | None = None,
) -> ReliabilityDecision:
    """Single shared post-generation policy for baseline and local pipelines."""
    cfg = config or ReliabilityPolicyConfig()

    gen_raw: dict[str, Any] = {}
    if isinstance(raw, Mapping):
        gen_raw = dict(raw)
    elif generation is not None and isinstance(getattr(generation, "raw", None), dict):
        gen_raw = dict(generation.raw)  # type: ignore[arg-type]

    q = _safe_str(question)
    if generation is not None and answer_text is None:
        ans = _safe_str(getattr(generation, "text", ""))
    else:
        ans = _safe_str(answer_text)

    detected_mode = detect_generation_mode(generation=generation, raw=gen_raw, mode=mode, provider=provider)
    evidence_items = normalize_evidence_items(evidence)
    ev_ids = _evidence_chunk_ids(evidence_items)
    has_evidence = len(ev_ids) > 0

    # --- Assessments (always computed/reported) ---
    relevance = assess_evidence_relevance(
        q,
        evidence_items,
        min_overlap=cfg.relevance_min_overlap,
        min_chunks_with_overlap=cfg.relevance_min_chunks_with_overlap,
        treat_no_meaningful_terms_as_relevant=cfg.treat_no_meaningful_question_terms_as_relevant,
    )

    claimed = _claimed_citations_from_raw(gen_raw)
    citation_validation = validate_citations(claimed, ev_ids)
    citation_validation = dict(citation_validation)
    citation_validation["claimed_citations"] = (
        list(claimed) if isinstance(claimed, list) else []
    )
    effective_citations = list(citation_validation.get("valid_citations") or [])
    # Verified-only invariant (defensive): only IDs present in evidence
    ev_set = set(ev_ids)
    effective_citations = [c for c in effective_citations if c in ev_set]

    # Grounding assessment is reporting-only; assess against effective (verified) citations context.
    grounding = assess_grounding(
        ans,
        effective_citations,
        evidence_items,
        require_citations_for_nonempty_answer=cfg.require_citations_for_nonempty_answer,
        min_support_overlap=cfg.grounding_min_support_overlap,
        treat_no_meaningful_answer_terms_as_supported=cfg.treat_no_meaningful_answer_terms_as_supported,
    )

    # --- Generator state (preserve, normalize safely) ---
    raw_refused = gen_raw.get("refused", False)
    # Accept only actual Boolean values for refused; missing/malformed -> False (no generic truthiness).
    gen_refused = raw_refused if isinstance(raw_refused, bool) else False
    raw_reason = gen_raw.get("refusal_reason")
    gen_reason = raw_reason if isinstance(raw_reason, str) and raw_reason in _CANONICAL_REFUSAL_REASONS else None

    refused = gen_refused
    # Invariant: refused=False => refusal_reason must be None (normalize contradictory metadata).
    refusal_reason = gen_reason if refused else None
    final_answer = ans
    text_replaced = False
    enforcement: list[str] = []

    # --- Policy decisions (corrected table) ---
    if not has_evidence and cfg.enforce_no_evidence_refusal:
        refused = True
        refusal_reason = NO_EVIDENCE
        effective_citations = []
        enforcement.append("no_evidence")
        # Preserve if already canonical no-evidence refusal consistent with state
        if not (gen_refused and _is_canonical_refusal_text_for_no_evidence(ans, gen_reason)):
            final_answer = _no_evidence_text()
            text_replaced = True
    else:
        is_irrelevant = (not bool(relevance.get("relevant", False))) and (
            str(relevance.get("reason")) == INSUFFICIENT_RELEVANT_EVIDENCE
        )
        if is_irrelevant:
            if detected_mode == "extractive" and cfg.enforce_irrelevance_refusal_for_extractive:
                refused = True
                refusal_reason = INSUFFICIENT_RELEVANT_EVIDENCE
                effective_citations = []
                enforcement.append("irrelevance_extractive")
                if not (gen_refused and _is_canonical_refusal_text_for_irrelevant(ans, gen_reason)):
                    final_answer = _irrelevant_evidence_text(ev_ids)
                    text_replaced = True
            elif detected_mode == "non_extractive":
                # Structurally NON-ENFORCING: no refusal solely due to lexical relevance failure.
                # Preserve generator refusal state/answer unless another independently valid refusal applies.
                enforcement.append("irrelevance_non_extractive_not_enforced")
                refused = gen_refused
                refusal_reason = gen_reason
                final_answer = ans
            else:
                # extractive but enforcement disabled (configurable): preserve generator state
                refused = gen_refused
                refusal_reason = gen_reason
                final_answer = ans
        else:
            # Relevant/acceptable relevance path (or no-meaningful-terms treated as relevant).
            # Preserve generator refusal/reason/text (covers extractive insufficient_evidence, etc.).
            refused = gen_refused
            refusal_reason = gen_reason
            final_answer = ans
            # For refusals, effective citations must not be presented as verified support; ensure empty.
            if refused:
                effective_citations = []

    # Normalize evidence-inconsistent canonical refusal reasons while preserving refusal state and answer text.
    # (Lexical relevance does not establish evidence sufficiency; insufficient_evidence remains generator-owned.)
    if has_evidence and refusal_reason == NO_EVIDENCE:
        refusal_reason = None
    if bool(relevance.get("relevant", False)) and refusal_reason == INSUFFICIENT_RELEVANT_EVIDENCE:
        refusal_reason = None

    # If final state is a refusal, do not expose verified support citations.
    if refused:
        effective_citations = []

    # Enforce refusal state/reason consistency deterministically.
    if not refused:
        refusal_reason = None
    elif refusal_reason not in _CANONICAL_REFUSAL_REASONS:
        # refused=True but unknown/missing reason: normalize; enforcement above sets canonical reasons.
        refusal_reason = None

    # Align selected_chunk_ids: verified-only effective citations when not refused
    if refused:
        selected_chunk_ids: list[str] = []
    else:
        selected_chunk_ids = list(effective_citations)

    # normalized_raw: additive merged view preserving existing original keys (no destructive overwrite of unrelated keys)
    normalized_raw = dict(gen_raw)
    normalized_raw.update(
        {
            "refused": refused,
            "refusal_reason": refusal_reason,
            "citations": list(effective_citations),
            "selected_chunk_ids": list(selected_chunk_ids),
            "relevance": relevance,
            "citation_validation": citation_validation,
            "grounding": grounding,
        }
    )

    policy_applied = {
        "mode": detected_mode,
        "has_evidence": has_evidence,
        "text_replaced": text_replaced,
        "enforcement": enforcement,
        "structural_non_enforcement": {
            "non_extractive_relevance_refusal": True,
            "citation_validation_failure_refusal": True,
            "missing_citations_refusal": True,
            "weak_lexical_grounding_refusal": True,
        },
        "canonical_refusal_reasons": sorted(_CANONICAL_REFUSAL_REASONS),
    }

    return ReliabilityDecision(
        refused=refused,
        refusal_reason=refusal_reason,
        answer_text=final_answer,
        citations=list(effective_citations),
        selected_chunk_ids=list(selected_chunk_ids),
        relevance=relevance,
        citation_validation=citation_validation,
        grounding=grounding,
        generator_raw=gen_raw,
        normalized_raw=normalized_raw,
        policy_applied=policy_applied,
    )

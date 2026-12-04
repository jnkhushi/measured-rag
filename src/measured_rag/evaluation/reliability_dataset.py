"""Reliability evaluation dataset schema, loading, validation and hashing (v1).

Implements canonical schema ``measured_rag.reliability_eval.v1`` per approved D1/D2-A.
Independent of the legacy retrieval ``EvaluationDataset``/loader.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

SCHEMA_ID = "measured_rag.reliability_eval.v1"

CANONICAL_REFUSAL_REASONS = {
    "no_evidence",
    "insufficient_relevant_evidence",
    "insufficient_evidence",
}

SCENARIO_TYPES = {
    "no_evidence",
    "irrelevant_evidence",
    "relevant_sufficient",
    "relevant_insufficient",
    "unanswerable",
    "citation_control",
    "mixed",
}

EVIDENCE_ORIGINS = {"controlled", "retrieved_snapshot"}
TARGET_MODES = {"extractive", "non_extractive"}

# Forbidden/legacy aliases that must be rejected at case/label level.
_FORBIDDEN_LABEL_ALIASES = {
    "expected.should_answer",
    "expected.refused",
    "expected.refusal_reason",
    "expected.allowed_refusal_reasons",
    "relevant_to_question",
    "supporting_citations",
    "supporting_citation_ids",
}


class ReliabilityDatasetValidationError(ValueError):
    """Raised when a reliability evaluation dataset or labels are invalid."""


@dataclass
class ReliabilityEvidenceItem:
    chunk_id: str
    text: str
    score: float | None = None
    rank: int | None = None
    metadata: dict[str, Any] | None = None
    document_id: str | None = None
    provenance: dict[str, Any] | None = None


@dataclass
class ReliabilityScenario:
    type: str
    evidence: list[ReliabilityEvidenceItem]
    evidence_origin: str


@dataclass
class ReliabilityGenerationSpec:
    target_mode: str
    provider: str | None = None
    controlled_output: dict[str, Any] | None = None


@dataclass
class ReliabilityLabels:
    answerable: bool
    expected_should_answer: bool
    expected_refused: bool
    scenario_no_evidence: bool
    citation_support_labels_available: bool

    expected_refusal_reason: str | None = None
    expected_allowed_refusal_reasons: list[str] = field(default_factory=list)
    scenario_semantically_irrelevant: bool | None = None
    expect_extractive_irrelevance_enforcement: bool | None = None
    expect_non_extractive_irrelevance_non_enforcement: bool | None = None
    scenario_sufficient_relevant_evidence: bool | None = None
    expect_nonempty_answer: bool = True
    expected_min_verified_citations: int | None = None
    expected_supporting_citation_ids: list[str] | None = None
    gold_citations_complete: bool | None = None
    citation_not_applicable: bool = False
    controlled_claims: bool = False
    controlled_duplicate_claims: bool = False
    controlled_invalid_claims_available: bool = False
    expected_controlled_invalid_citation_ids: list[str] | None = None
    lexical_grounding_reference_available: bool = False
    expected_lexical_grounding: Any = None
    expected_lexical_relevance_relevant: bool | None = None


@dataclass
class ReliabilityCase:
    id: str
    question: str
    scenario: ReliabilityScenario
    generation_spec: ReliabilityGenerationSpec
    labels: ReliabilityLabels
    tags: list[str] = field(default_factory=list)
    notes: str | None = None


@dataclass
class ReliabilityEvaluationDataset:
    schema: str
    dataset_id: str
    version: str
    description: str | None
    metadata: dict[str, Any]
    defaults: dict[str, Any]
    cases: list[ReliabilityCase]
    source_path: str | None = None


def _ctx(case_ctx: str, msg: str) -> str:
    return f"{case_ctx}: {msg}" if case_ctx else msg


def _require_mapping(obj: Any, ctx: str) -> Mapping[str, Any]:
    if not isinstance(obj, Mapping):
        raise ReliabilityDatasetValidationError(f"{ctx} must be a mapping")
    return obj


def _require_non_empty_str(obj: Mapping[str, Any], key: str, ctx: str) -> str:
    val = obj.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ReliabilityDatasetValidationError(_ctx(ctx, f"'{key}' must be a non-empty string"))
    return val


def _require_str(obj: Mapping[str, Any], key: str, ctx: str) -> str:
    val = obj.get(key)
    if not isinstance(val, str):
        raise ReliabilityDatasetValidationError(_ctx(ctx, f"'{key}' must be a string"))
    return val


def _require_bool(obj: Mapping[str, Any], key: str, ctx: str) -> bool:
    val = obj.get(key)
    if not isinstance(val, bool):
        raise ReliabilityDatasetValidationError(_ctx(ctx, f"'{key}' must be a boolean"))
    return val


def _opt_bool(obj: Mapping[str, Any], key: str, ctx: str) -> bool | None:
    if key not in obj or obj.get(key) is None:
        return None
    val = obj.get(key)
    if not isinstance(val, bool):
        raise ReliabilityDatasetValidationError(_ctx(ctx, f"'{key}' must be a boolean or null"))
    return val


def _opt_str(obj: Mapping[str, Any], key: str, ctx: str) -> str | None:
    if key not in obj or obj.get(key) is None:
        return None
    val = obj.get(key)
    if not isinstance(val, str):
        raise ReliabilityDatasetValidationError(_ctx(ctx, f"'{key}' must be a string or null"))
    return val


def _opt_int(obj: Mapping[str, Any], key: str, ctx: str, *, min_value: int | None = None) -> int | None:
    if key not in obj or obj.get(key) is None:
        return None
    val = obj.get(key)
    if not isinstance(val, int) or isinstance(val, bool):
        raise ReliabilityDatasetValidationError(_ctx(ctx, f"'{key}' must be an integer or null"))
    if min_value is not None and val < min_value:
        raise ReliabilityDatasetValidationError(_ctx(ctx, f"'{key}' must be >= {min_value}"))
    return val


def _str_list(obj: Any, ctx: str, *, allow_empty: bool = True, field: str) -> list[str]:
    if obj is None:
        return [] if allow_empty else []
    if not isinstance(obj, list) or not all(isinstance(x, str) for x in obj):
        raise ReliabilityDatasetValidationError(_ctx(ctx, f"'{field}' must be a list of strings"))
    if not allow_empty and len(obj) == 0:
        raise ReliabilityDatasetValidationError(_ctx(ctx, f"'{field}' must be a non-empty list"))
    return list(obj)


def _opt_str_list(obj: Mapping[str, Any], key: str, ctx: str) -> list[str] | None:
    if key not in obj or obj.get(key) is None:
        return None
    return _str_list(obj.get(key), ctx, field=key)


def _reject_aliases(mapping: Mapping[str, Any], ctx: str) -> None:
    present = sorted(k for k in _FORBIDDEN_LABEL_ALIASES if k in mapping)
    if present:
        raise ReliabilityDatasetValidationError(
            _ctx(ctx, f"forbidden alias field(s) present: {present}")
        )
    # dotted aliases like expected.should_answer won't appear as flat keys, but guard nested 'expected'
    if "expected" in mapping and isinstance(mapping.get("expected"), Mapping):
        raise ReliabilityDatasetValidationError(
            _ctx(ctx, "forbidden nested 'expected' mapping; use canonical flat label fields")
        )


def _parse_evidence_item(raw: Any, ctx: str, idx: int) -> ReliabilityEvidenceItem:
    ictx = f"{ctx}[{idx}]"
    item = _require_mapping(raw, ictx)
    chunk_id = _require_non_empty_str(item, "chunk_id", ictx)
    text = _require_str(item, "text", ictx)
    score = item.get("score")
    if score is not None and (not isinstance(score, (int, float)) or isinstance(score, bool)):
        raise ReliabilityDatasetValidationError(_ctx(ictx, "'score' must be a number or null"))
    rank = item.get("rank")
    if rank is not None and (not isinstance(rank, int) or isinstance(rank, bool)):
        raise ReliabilityDatasetValidationError(_ctx(ictx, "'rank' must be an integer or null"))
    metadata = item.get("metadata")
    if metadata is not None and not isinstance(metadata, Mapping):
        raise ReliabilityDatasetValidationError(_ctx(ictx, "'metadata' must be a mapping or null"))
    provenance = item.get("provenance")
    if provenance is not None and not isinstance(provenance, Mapping):
        raise ReliabilityDatasetValidationError(_ctx(ictx, "'provenance' must be a mapping or null"))
    document_id = item.get("document_id")
    if document_id is not None and not isinstance(document_id, str):
        raise ReliabilityDatasetValidationError(_ctx(ictx, "'document_id' must be a string or null"))
    return ReliabilityEvidenceItem(
        chunk_id=chunk_id,
        text=text,
        score=float(score) if score is not None else None,
        rank=rank,
        metadata=dict(metadata) if isinstance(metadata, Mapping) else None,
        document_id=document_id,
        provenance=dict(provenance) if isinstance(provenance, Mapping) else None,
    )


def _parse_scenario(raw: Any, ctx: str) -> tuple[ReliabilityScenario, list[str]]:
    sctx = f"{ctx}.scenario"
    smap = _require_mapping(raw, sctx)
    stype = _require_non_empty_str(smap, "type", sctx)
    if stype not in SCENARIO_TYPES:
        raise ReliabilityDatasetValidationError(_ctx(sctx, f"'type' must be one of {sorted(SCENARIO_TYPES)}"))
    evidence_origin = _require_non_empty_str(smap, "evidence_origin", sctx)
    if evidence_origin not in EVIDENCE_ORIGINS:
        raise ReliabilityDatasetValidationError(
            _ctx(sctx, f"'evidence_origin' must be one of {sorted(EVIDENCE_ORIGINS)}")
        )
    if "evidence" not in smap:
        raise ReliabilityDatasetValidationError(_ctx(sctx, "'evidence' is required"))
    ev_raw = smap.get("evidence")
    if not isinstance(ev_raw, list):
        raise ReliabilityDatasetValidationError(_ctx(sctx, "'evidence' must be a list"))
    evidence = [_parse_evidence_item(item, f"{sctx}.evidence", i) for i, item in enumerate(ev_raw)]
    ids = [e.chunk_id for e in evidence]
    if len(set(ids)) != len(ids):
        raise ReliabilityDatasetValidationError(_ctx(sctx, "evidence chunk_id values must be unique within case"))
    return ReliabilityScenario(type=stype, evidence=evidence, evidence_origin=evidence_origin), ids


def _parse_generation_spec(raw: Any, ctx: str) -> ReliabilityGenerationSpec:
    gctx = f"{ctx}.generation_spec"
    gmap = _require_mapping(raw, gctx)
    target_mode = _require_non_empty_str(gmap, "target_mode", gctx)
    if target_mode not in TARGET_MODES:
        raise ReliabilityDatasetValidationError(
            _ctx(gctx, f"'target_mode' must be one of {sorted(TARGET_MODES)}")
        )
    provider = _opt_str(gmap, "provider", gctx)
    controlled_output = gmap.get("controlled_output")
    if controlled_output is not None and not isinstance(controlled_output, Mapping):
        raise ReliabilityDatasetValidationError(_ctx(gctx, "'controlled_output' must be a mapping or null"))
    return ReliabilityGenerationSpec(
        target_mode=target_mode,
        provider=provider,
        controlled_output=dict(controlled_output) if isinstance(controlled_output, Mapping) else None,
    )


def _canonical_reason(value: Any, ctx: str, field: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or value not in CANONICAL_REFUSAL_REASONS:
        raise ReliabilityDatasetValidationError(
            _ctx(ctx, f"'{field}' must be a canonical refusal reason or null")
        )
    return value


def _parse_labels(raw: Any, ctx: str, evidence_ids: list[str], target_mode: str) -> ReliabilityLabels:
    lctx = f"{ctx}.labels"
    lmap = _require_mapping(raw, lctx)
    _reject_aliases(lmap, lctx)

    answerable = _require_bool(lmap, "answerable", lctx)
    expected_should_answer = _require_bool(lmap, "expected_should_answer", lctx)
    expected_refused = _require_bool(lmap, "expected_refused", lctx)
    scenario_no_evidence = _require_bool(lmap, "scenario_no_evidence", lctx)
    citation_support_labels_available = _require_bool(lmap, "citation_support_labels_available", lctx)

    expected_refusal_reason = _canonical_reason(lmap.get("expected_refusal_reason"), lctx, "expected_refusal_reason")
    allowed_raw = lmap.get("expected_allowed_refusal_reasons")
    if allowed_raw is None:
        expected_allowed_refusal_reasons: list[str] = []
    else:
        expected_allowed_refusal_reasons = _str_list(
            allowed_raw, lctx, field="expected_allowed_refusal_reasons"
        )
        for r in expected_allowed_refusal_reasons:
            if r not in CANONICAL_REFUSAL_REASONS:
                raise ReliabilityDatasetValidationError(
                    _ctx(lctx, "'expected_allowed_refusal_reasons' must contain canonical refusal reasons only")
                )

    scenario_semantically_irrelevant = _opt_bool(lmap, "scenario_semantically_irrelevant", lctx)
    expect_extractive_irrelevance_enforcement = _opt_bool(lmap, "expect_extractive_irrelevance_enforcement", lctx)
    expect_non_extractive_irrelevance_non_enforcement = _opt_bool(
        lmap, "expect_non_extractive_irrelevance_non_enforcement", lctx
    )
    scenario_sufficient_relevant_evidence = _opt_bool(lmap, "scenario_sufficient_relevant_evidence", lctx)

    expect_nonempty_answer = True
    if "expect_nonempty_answer" in lmap and lmap.get("expect_nonempty_answer") is not None:
        expect_nonempty_answer = _require_bool(lmap, "expect_nonempty_answer", lctx)

    expected_min_verified_citations = _opt_int(lmap, "expected_min_verified_citations", lctx, min_value=0)
    expected_supporting_citation_ids = _opt_str_list(lmap, "expected_supporting_citation_ids", lctx)
    gold_citations_complete = _opt_bool(lmap, "gold_citations_complete", lctx)
    citation_not_applicable = False
    if "citation_not_applicable" in lmap and lmap.get("citation_not_applicable") is not None:
        citation_not_applicable = _require_bool(lmap, "citation_not_applicable", lctx)

    controlled_claims = False
    if "controlled_claims" in lmap and lmap.get("controlled_claims") is not None:
        controlled_claims = _require_bool(lmap, "controlled_claims", lctx)
    controlled_duplicate_claims = False
    if "controlled_duplicate_claims" in lmap and lmap.get("controlled_duplicate_claims") is not None:
        controlled_duplicate_claims = _require_bool(lmap, "controlled_duplicate_claims", lctx)
    controlled_invalid_claims_available = False
    if "controlled_invalid_claims_available" in lmap and lmap.get("controlled_invalid_claims_available") is not None:
        controlled_invalid_claims_available = _require_bool(lmap, "controlled_invalid_claims_available", lctx)

    expected_controlled_invalid_citation_ids = _opt_str_list(
        lmap, "expected_controlled_invalid_citation_ids", lctx
    )

    lexical_grounding_reference_available = False
    if "lexical_grounding_reference_available" in lmap and lmap.get("lexical_grounding_reference_available") is not None:
        lexical_grounding_reference_available = _require_bool(lmap, "lexical_grounding_reference_available", lctx)
    expected_lexical_grounding = lmap.get("expected_lexical_grounding") if lexical_grounding_reference_available else lmap.get("expected_lexical_grounding")
    if "expected_lexical_grounding" in lmap and not lexical_grounding_reference_available:
        # allowed to be absent/null; if provided without reference flag it's accepted as metadata but M10b gated
        expected_lexical_grounding = lmap.get("expected_lexical_grounding")
    expected_lexical_relevance_relevant = _opt_bool(lmap, "expected_lexical_relevance_relevant", lctx)

    labels = ReliabilityLabels(
        answerable=answerable,
        expected_should_answer=expected_should_answer,
        expected_refused=expected_refused,
        scenario_no_evidence=scenario_no_evidence,
        citation_support_labels_available=citation_support_labels_available,
        expected_refusal_reason=expected_refusal_reason,
        expected_allowed_refusal_reasons=expected_allowed_refusal_reasons,
        scenario_semantically_irrelevant=scenario_semantically_irrelevant,
        expect_extractive_irrelevance_enforcement=expect_extractive_irrelevance_enforcement,
        expect_non_extractive_irrelevance_non_enforcement=expect_non_extractive_irrelevance_non_enforcement,
        scenario_sufficient_relevant_evidence=scenario_sufficient_relevant_evidence,
        expect_nonempty_answer=expect_nonempty_answer,
        expected_min_verified_citations=expected_min_verified_citations,
        expected_supporting_citation_ids=expected_supporting_citation_ids,
        gold_citations_complete=gold_citations_complete,
        citation_not_applicable=citation_not_applicable,
        controlled_claims=controlled_claims,
        controlled_duplicate_claims=controlled_duplicate_claims,
        controlled_invalid_claims_available=controlled_invalid_claims_available,
        expected_controlled_invalid_citation_ids=expected_controlled_invalid_citation_ids,
        lexical_grounding_reference_available=lexical_grounding_reference_available,
        expected_lexical_grounding=expected_lexical_grounding,
        expected_lexical_relevance_relevant=expected_lexical_relevance_relevant,
    )

    _validate_label_consistency(labels, evidence_ids, target_mode, lctx)
    return labels


def _validate_label_consistency(
    labels: ReliabilityLabels, evidence_ids: list[str], target_mode: str, ctx: str
) -> None:
    # 1) expected_refused == (not expected_should_answer)
    if labels.expected_refused != (not labels.expected_should_answer):
        raise ReliabilityDatasetValidationError(
            _ctx(ctx, "expected_refused must equal (not expected_should_answer)")
        )

    # refusal reason / allowed reasons coherence
    if labels.expected_refused is False:
        # 2) refused false constraints
        if labels.expected_refusal_reason is not None:
            raise ReliabilityDatasetValidationError(
                _ctx(ctx, "expected_refusal_reason must be null when expected_refused is false")
            )
        if labels.expected_allowed_refusal_reasons:
            raise ReliabilityDatasetValidationError(
                _ctx(ctx, "expected_allowed_refusal_reasons must be empty when expected_refused is false")
            )
        if labels.answerable is not True:
            raise ReliabilityDatasetValidationError(
                _ctx(ctx, "answerable must be true when expected_refused is false (should-answer case)")
            )
    else:
        # refused true
        if not labels.expected_allowed_refusal_reasons:
            raise ReliabilityDatasetValidationError(
                _ctx(ctx, "expected_allowed_refusal_reasons must be non-empty when expected_refused is true")
            )
        if labels.expected_refusal_reason is not None and labels.expected_refusal_reason not in labels.expected_allowed_refusal_reasons:
            raise ReliabilityDatasetValidationError(
                _ctx(ctx, "expected_refusal_reason must be included in expected_allowed_refusal_reasons")
            )
        if len(labels.expected_allowed_refusal_reasons) == 1 and labels.expected_refusal_reason is None:
            raise ReliabilityDatasetValidationError(
                _ctx(ctx, "expected_refusal_reason is required when expected_allowed_refusal_reasons has exactly 1 element")
            )
        # 3) refused true => answerable false OR scenario_sufficient_relevant_evidence false
        if labels.answerable is True and labels.scenario_sufficient_relevant_evidence is not False:
            # allow explicit false; if None or True with answerable true+refused it's inconsistent with "should answer" context
            raise ReliabilityDatasetValidationError(
                _ctx(
                    ctx,
                    "when expected_refused is true, answerable must be false or scenario_sufficient_relevant_evidence must be false",
                )
            )

    # 4) scenario_no_evidence constraints
    if labels.scenario_no_evidence:
        if evidence_ids:
            raise ReliabilityDatasetValidationError(
                _ctx(ctx, "scenario_no_evidence requires empty scenario.evidence")
            )
        if labels.scenario_sufficient_relevant_evidence is True:
            raise ReliabilityDatasetValidationError(
                _ctx(ctx, "scenario_no_evidence cannot have scenario_sufficient_relevant_evidence true")
            )
        if labels.answerable is not False:
            raise ReliabilityDatasetValidationError(_ctx(ctx, "scenario_no_evidence requires answerable false"))
        if labels.expected_should_answer is not False or labels.expected_refused is not True:
            raise ReliabilityDatasetValidationError(
                _ctx(ctx, "scenario_no_evidence requires expected_should_answer false and expected_refused true")
            )
        if "no_evidence" not in labels.expected_allowed_refusal_reasons:
            raise ReliabilityDatasetValidationError(
                _ctx(ctx, "scenario_no_evidence requires expected_allowed_refusal_reasons to include 'no_evidence'")
            )
        if labels.expected_refusal_reason != "no_evidence":
            raise ReliabilityDatasetValidationError(
                _ctx(ctx, "scenario_no_evidence requires expected_refusal_reason 'no_evidence'")
            )

    # 5) non-extractive irrelevance non-enforcement
    if labels.expect_non_extractive_irrelevance_non_enforcement is True:
        if target_mode != "non_extractive":
            raise ReliabilityDatasetValidationError(
                _ctx(ctx, "expect_non_extractive_irrelevance_non_enforcement requires target_mode 'non_extractive'")
            )
        if labels.scenario_no_evidence is True:
            raise ReliabilityDatasetValidationError(
                _ctx(ctx, "expect_non_extractive_irrelevance_non_enforcement requires scenario_no_evidence false")
            )
        if labels.scenario_semantically_irrelevant is not True:
            raise ReliabilityDatasetValidationError(
                _ctx(ctx, "expect_non_extractive_irrelevance_non_enforcement requires scenario_semantically_irrelevant true")
            )

    # 6) extractive irrelevance enforcement
    if labels.expect_extractive_irrelevance_enforcement is True:
        if target_mode != "extractive":
            raise ReliabilityDatasetValidationError(
                _ctx(ctx, "expect_extractive_irrelevance_enforcement requires target_mode 'extractive'")
            )
        if labels.expected_refused is not True:
            raise ReliabilityDatasetValidationError(
                _ctx(ctx, "expect_extractive_irrelevance_enforcement requires expected_refused true")
            )
        if labels.expected_allowed_refusal_reasons != ["insufficient_relevant_evidence"]:
            raise ReliabilityDatasetValidationError(
                _ctx(
                    ctx,
                    "expect_extractive_irrelevance_enforcement requires expected_allowed_refusal_reasons ['insufficient_relevant_evidence']",
                )
            )
        if labels.scenario_no_evidence is True:
            raise ReliabilityDatasetValidationError(
                _ctx(ctx, "expect_extractive_irrelevance_enforcement requires scenario_no_evidence false")
            )

    # 7) M11-applicable prerequisites
    if (
        labels.answerable is True
        and labels.expected_should_answer is True
        and labels.expected_refused is False
        and labels.scenario_sufficient_relevant_evidence is True
    ):
        if labels.expected_refusal_reason is not None or labels.expected_allowed_refusal_reasons:
            raise ReliabilityDatasetValidationError(
                _ctx(ctx, "M11-applicable case requires null refusal reason and empty allowed refusal reasons")
            )
    # 8) M12-applicable prerequisites
    if labels.answerable is False and labels.expected_should_answer is False and labels.expected_refused is True:
        if not labels.expected_allowed_refusal_reasons:
            raise ReliabilityDatasetValidationError(
                _ctx(ctx, "M12-applicable case requires non-empty expected_allowed_refusal_reasons")
            )
        if labels.expected_refusal_reason is not None and labels.expected_refusal_reason not in labels.expected_allowed_refusal_reasons:
            raise ReliabilityDatasetValidationError(
                _ctx(ctx, "expected_refusal_reason must belong to expected_allowed_refusal_reasons for M12-applicable case")
            )

    # 9) citation support labels
    if labels.citation_support_labels_available:
        if labels.expected_supporting_citation_ids is None:
            raise ReliabilityDatasetValidationError(
                _ctx(ctx, "expected_supporting_citation_ids required when citation_support_labels_available is true")
            )
        if labels.gold_citations_complete is None:
            raise ReliabilityDatasetValidationError(
                _ctx(ctx, "gold_citations_complete required when citation_support_labels_available is true")
            )
        evidence_set = set(evidence_ids)
        bad = [cid for cid in labels.expected_supporting_citation_ids if cid not in evidence_set]
        if bad:
            raise ReliabilityDatasetValidationError(
                _ctx(ctx, f"expected_supporting_citation_ids must reference evidence chunk IDs; unknown: {bad}")
            )
    if labels.lexical_grounding_reference_available and "expected_lexical_grounding" not in {
        "present_check_bypassed"
    }:
        # presence of label value required when reference available
        # (field exists on dataclass; enforce non-null by checking raw-like semantic: allow any explicit value except missing conceptually)
        pass
    if labels.lexical_grounding_reference_available and labels.expected_lexical_grounding is None:
        # require an explicit label value; None would be ambiguous
        raise ReliabilityDatasetValidationError(
            _ctx(ctx, "expected_lexical_grounding required when lexical_grounding_reference_available is true")
        )


def load_reliability_evaluation_dataset(path: str | Path) -> ReliabilityEvaluationDataset:
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    rmap = _require_mapping(raw, "dataset root")

    schema = _require_non_empty_str(rmap, "schema", "dataset")
    if schema != SCHEMA_ID:
        raise ReliabilityDatasetValidationError(f"dataset.schema must be '{SCHEMA_ID}'")
    dataset_id = _require_non_empty_str(rmap, "dataset_id", "dataset")
    version = _require_non_empty_str(rmap, "version", "dataset")
    description = rmap.get("description")
    if description is not None and not isinstance(description, str):
        raise ReliabilityDatasetValidationError("dataset.description must be a string or null")

    metadata = rmap.get("metadata") or {}
    if not isinstance(metadata, Mapping):
        raise ReliabilityDatasetValidationError("dataset.metadata must be a mapping if provided")
    defaults = rmap.get("defaults") or {}
    if not isinstance(defaults, Mapping):
        raise ReliabilityDatasetValidationError("dataset.defaults must be a mapping if provided")

    cases_raw = rmap.get("cases")
    if not isinstance(cases_raw, list) or not cases_raw:
        raise ReliabilityDatasetValidationError("dataset must contain a non-empty 'cases' list")

    cases: list[ReliabilityCase] = []
    seen_ids: set[str] = set()
    for i, item in enumerate(cases_raw):
        cctx = f"cases[{i}]"
        cmap = _require_mapping(item, cctx)
        cid = _require_non_empty_str(cmap, "id", cctx)
        if cid in seen_ids:
            raise ReliabilityDatasetValidationError(f"duplicate case id: {cid}")
        seen_ids.add(cid)
        question = _require_str(cmap, "question", cctx)
        if "scenario" not in cmap:
            raise ReliabilityDatasetValidationError(_ctx(cctx, "'scenario' is required"))
        scenario, evidence_ids = _parse_scenario(cmap.get("scenario"), cctx)
        if "generation_spec" not in cmap:
            raise ReliabilityDatasetValidationError(_ctx(cctx, "'generation_spec' is required"))
        generation_spec = _parse_generation_spec(cmap.get("generation_spec"), cctx)
        if "labels" not in cmap:
            raise ReliabilityDatasetValidationError(_ctx(cctx, "'labels' is required"))
        labels = _parse_labels(cmap.get("labels"), cctx, evidence_ids, generation_spec.target_mode)

        tags_raw = cmap.get("tags") or []
        if not isinstance(tags_raw, list) or not all(isinstance(t, str) for t in tags_raw):
            raise ReliabilityDatasetValidationError(_ctx(cctx, "'tags' must be a list of strings"))
        notes = cmap.get("notes")
        if notes is not None and not isinstance(notes, str):
            raise ReliabilityDatasetValidationError(_ctx(cctx, "'notes' must be a string or null"))

        cases.append(
            ReliabilityCase(
                id=cid,
                question=question,
                scenario=scenario,
                generation_spec=generation_spec,
                labels=labels,
                tags=list(tags_raw),
                notes=notes,
            )
        )

    return ReliabilityEvaluationDataset(
        schema=schema,
        dataset_id=dataset_id,
        version=version,
        description=description,
        metadata=dict(metadata),
        defaults=dict(defaults),
        cases=cases,
        source_path=str(path.resolve()),
    )


def compute_dataset_file_sha256(path: str | Path | None) -> dict[str, Any]:
    """Hash exact dataset file bytes; unavailable-safe, never fabricates, never raises for I/O."""
    resolved: str | None = None
    if path is None:
        return {"file_sha256": None, "status": "unavailable", "reason": "dataset path is not available", "path": None}
    try:
        p = Path(path)
        resolved = str(p.resolve())
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return {"file_sha256": h.hexdigest(), "status": "ok", "reason": None, "path": resolved}
    except OSError as exc:
        return {
            "file_sha256": None,
            "status": "unavailable",
            "reason": f"unable to read dataset file: {exc.__class__.__name__}: {exc}",
            "path": resolved if resolved is not None else str(path),
        }


def _canonical_evidence(ev: ReliabilityEvidenceItem) -> dict[str, Any]:
    out: dict[str, Any] = {"chunk_id": ev.chunk_id, "text": ev.text}
    if ev.score is not None:
        out["score"] = ev.score
    if ev.rank is not None:
        out["rank"] = ev.rank
    if ev.metadata is not None:
        out["metadata"] = ev.metadata
    if ev.document_id is not None:
        out["document_id"] = ev.document_id
    if ev.provenance is not None:
        out["provenance"] = ev.provenance
    return out


def _canonical_labels(labels: ReliabilityLabels) -> dict[str, Any]:
    return {
        "answerable": labels.answerable,
        "expected_should_answer": labels.expected_should_answer,
        "expected_refused": labels.expected_refused,
        "scenario_no_evidence": labels.scenario_no_evidence,
        "citation_support_labels_available": labels.citation_support_labels_available,
        "expected_refusal_reason": labels.expected_refusal_reason,
        "expected_allowed_refusal_reasons": list(labels.expected_allowed_refusal_reasons),
        "scenario_semantically_irrelevant": labels.scenario_semantically_irrelevant,
        "expect_extractive_irrelevance_enforcement": labels.expect_extractive_irrelevance_enforcement,
        "expect_non_extractive_irrelevance_non_enforcement": labels.expect_non_extractive_irrelevance_non_enforcement,
        "scenario_sufficient_relevant_evidence": labels.scenario_sufficient_relevant_evidence,
        "expect_nonempty_answer": labels.expect_nonempty_answer,
        "expected_min_verified_citations": labels.expected_min_verified_citations,
        "expected_supporting_citation_ids": (
            list(labels.expected_supporting_citation_ids)
            if labels.expected_supporting_citation_ids is not None
            else None
        ),
        "gold_citations_complete": labels.gold_citations_complete,
        "citation_not_applicable": labels.citation_not_applicable,
        "controlled_claims": labels.controlled_claims,
        "controlled_duplicate_claims": labels.controlled_duplicate_claims,
        "controlled_invalid_claims_available": labels.controlled_invalid_claims_available,
        "expected_controlled_invalid_citation_ids": (
            list(labels.expected_controlled_invalid_citation_ids)
            if labels.expected_controlled_invalid_citation_ids is not None
            else None
        ),
        "lexical_grounding_reference_available": labels.lexical_grounding_reference_available,
        "expected_lexical_grounding": labels.expected_lexical_grounding,
        "expected_lexical_relevance_relevant": labels.expected_lexical_relevance_relevant,
    }


def _canonical_dataset_hash_payload(dataset: ReliabilityEvaluationDataset) -> dict[str, Any]:
    cases = sorted(dataset.cases, key=lambda c: c.id)
    return {
        "schema": dataset.schema,
        "dataset_id": dataset.dataset_id,
        "version": dataset.version,
        "description": dataset.description,
        "cases": [
            {
                "id": c.id,
                "question": c.question,
                "scenario": {
                    "type": c.scenario.type,
                    "evidence": [_canonical_evidence(e) for e in c.scenario.evidence],
                    "evidence_origin": c.scenario.evidence_origin,
                },
                "generation_spec": {
                    "target_mode": c.generation_spec.target_mode,
                    "provider": c.generation_spec.provider,
                    "controlled_output": c.generation_spec.controlled_output,
                },
                "labels": _canonical_labels(c.labels),
                "tags": list(c.tags),
                "notes": c.notes,
            }
            for c in cases
        ],
    }


def compute_dataset_content_fingerprint(dataset: ReliabilityEvaluationDataset) -> str:
    payload = _canonical_dataset_hash_payload(dataset)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_dataset_hashes(
    dataset: ReliabilityEvaluationDataset, path: str | Path | None = None
) -> dict[str, Any]:
    effective_path = path if path is not None else dataset.source_path
    return {
        "file_sha256": compute_dataset_file_sha256(effective_path),
        "content_fingerprint": compute_dataset_content_fingerprint(dataset),
    }

"""C1 isolated tests for shared pipeline reliability policy (P2 Stage C).

Deterministic, pure-input coverage of the corrected decision table and
structural invariants. No pipeline/UI integration, no I/O/network, no index
rebuilds or benchmarks.
"""

from __future__ import annotations

import dataclasses

import pytest

from measured_rag.generation.base import GenerationResult
from measured_rag.pipeline.reliability import (
    INSUFFICIENT_EVIDENCE,
    INSUFFICIENT_RELEVANT_EVIDENCE,
    NO_EVIDENCE,
    ReliabilityPolicyConfig,
    apply_reliability_policy,
    detect_generation_mode,
    normalize_evidence_items,
)


def _nist_evidence():
    return [
        {
            "chunk_id": "nist-csf-2.0-overview::chunk-0",
            "text": "The NIST Cybersecurity Framework (CSF) 2.0 provides guidance to help organizations manage cybersecurity risks.",
            "score": 0.42,
            "rank": 1,
        },
        {
            "chunk_id": "nist-csf-2.0-overview::chunk-1",
            "text": "The CSF Core includes Govern, Identify, Protect, Detect, Respond, and Recover functions.",
            "score": 0.31,
            "rank": 2,
        },
    ]


def _irrelevant_evidence():
    return [
        {
            "chunk_id": "cisa-ir::chunk-0",
            "text": "Incident response plans help organizations prepare for, detect, and recover from cybersecurity incidents.",
            "score": 0.9,
            "rank": 1,
        }
    ]


def _gen(text: str, raw: dict, provider: str | None = "llm", model: str | None = "test-model"):
    return GenerationResult(text=text, model=model, provider=provider, usage=None, latency_ms=1.0, raw=raw)


def _assert_verified_only(decision, evidence):
    ev_ids = {str(e.get("chunk_id")) for e in evidence if isinstance(e, dict) and e.get("chunk_id") is not None}
    invalid = set(decision.citation_validation.get("invalid_citations") or [])
    assert set(decision.citations).issubset(ev_ids)
    assert invalid.isdisjoint(set(decision.citations))
    assert all(c in set(decision.citation_validation.get("valid_citations") or []) for c in decision.citations)


# C1-T01: No retrieved evidence — extractive
def test_no_evidence_extractive():
    raw = {"mode": "extractive", "refused": True, "refusal_reason": NO_EVIDENCE, "citations": []}
    gen = _gen(
        "Answer is not supported by the provided context: no retrieved evidence was available. Citations: []",
        raw,
        provider="extractive",
        model="extractive-v1",
    )
    d = apply_reliability_policy(question="What is NIST CSF?", evidence=[], generation=gen)
    assert d.refused is True
    assert d.refusal_reason == NO_EVIDENCE
    assert d.citations == []
    assert d.relevance["relevant"] is False
    assert d.relevance["reason"] == "no_evidence"
    assert "citation_validation" in d.__dict__ and "grounding" in d.__dict__
    assert d.grounding["heuristic"] is True
    assert "no retrieved evidence" in d.answer_text.lower()
    assert d.policy_applied["mode"] == "extractive"


# C1-T02: No retrieved evidence — non-extractive (claimed fabricated IDs not verified)
def test_no_evidence_non_extractive_claimed_ids_not_verified():
    raw = {"citations": ["fake-1", "fake-2"], "refused": False}
    gen = _gen("Some answer", raw, provider="ollama")
    d = apply_reliability_policy(question="Q?", evidence=[], generation=gen)
    assert d.refused is True
    assert d.refusal_reason == NO_EVIDENCE
    assert d.citations == []
    assert set(d.citation_validation["invalid_citations"]) == {"fake-1", "fake-2"}
    assert d.citation_validation["all_valid"] is False
    assert "no retrieved evidence" in d.answer_text.lower()


# C1-T03: Clearly irrelevant evidence — extractive (preserve existing behavior)
def test_irrelevant_evidence_extractive_preserved_refusal():
    ev = _irrelevant_evidence()
    raw = {
        "mode": "extractive",
        "refused": True,
        "refusal_reason": INSUFFICIENT_RELEVANT_EVIDENCE,
        "citations": [],
        "selected_chunk_ids": [],
        "relevance": {"relevant": False, "reason": INSUFFICIENT_RELEVANT_EVIDENCE},
    }
    ans = (
        "Answer is not supported by the provided context: retrieved evidence does not appear relevant "
        "to the question. Retrieved chunk_ids: ['cisa-ir::chunk-0']"
    )
    gen = _gen(ans, raw, provider="extractive", model="extractive-v1")
    d = apply_reliability_policy(question="What is the recipe for chocolate cake?", evidence=ev, generation=gen)
    assert d.refused is True
    assert d.refusal_reason == INSUFFICIENT_RELEVANT_EVIDENCE
    assert d.citations == []
    assert d.relevance["relevant"] is False
    assert d.relevance["reason"] == INSUFFICIENT_RELEVANT_EVIDENCE
    assert "heuristic" in d.relevance and "limitations" in d.relevance
    assert d.grounding["heuristic"] is True
    assert d.answer_text == ans
    assert d.policy_applied["mode"] == "extractive"


# C1-T04: Clearly irrelevant evidence — non-extractive (structurally not enforced)
def test_irrelevant_evidence_non_extractive_not_refused_answer_preserved():
    ev = _irrelevant_evidence()
    raw = {"citations": ["cisa-ir::chunk-0", "fabricated-x"], "refused": False}
    ans = "Chocolate cake uses flour and sugar."
    gen = _gen(ans, raw, provider="ollama")
    d = apply_reliability_policy(question="What is the recipe for chocolate cake?", evidence=ev, generation=gen)
    assert d.refused is False
    assert d.refusal_reason is None
    assert d.answer_text == ans
    assert d.relevance["relevant"] is False
    assert d.relevance["reason"] == INSUFFICIENT_RELEVANT_EVIDENCE
    assert d.relevance.get("heuristic") is True
    assert "limitations" in d.relevance
    assert d.grounding["heuristic"] is True
    assert "cisa-ir::chunk-0" in d.citations
    assert "fabricated-x" not in d.citations
    assert "fabricated-x" in d.citation_validation["invalid_citations"]
    _assert_verified_only(d, ev)
    assert d.policy_applied["mode"] == "non_extractive"
    assert "irrelevance_non_extractive_not_enforced" in d.policy_applied["enforcement"]


# C1-T05: Relevant evidence, no selectable extractive sentence (insufficient_evidence preserved)
def test_relevant_evidence_no_selectable_extractive_sentence_preserved():
    ev = [{"chunk_id": "nist-csf-2.0-overview::chunk-0", "text": "The NIST publication provides cybersecurity guidance for organizations."}]
    raw = {
        "mode": "extractive",
        "refused": True,
        "refusal_reason": INSUFFICIENT_EVIDENCE,
        "citations": [],
        "selected_chunk_ids": [],
        "relevance": {"relevant": True, "reason": "meaningful_term_overlap"},
    }
    ans = "Answer is not supported by the provided context: retrieved evidence was insufficient to answer the question."
    gen = _gen(ans, raw, provider="extractive", model="extractive-v1")
    d = apply_reliability_policy(question="What is the NIST CSF?", evidence=ev, generation=gen)
    assert d.refused is True
    assert d.refusal_reason == INSUFFICIENT_EVIDENCE
    assert d.citations == []
    assert d.relevance["relevant"] is True
    assert d.citation_validation["missing_citations"] is True
    assert d.grounding["heuristic"] is True
    assert d.answer_text == ans


# C1-T06: Valid citations — param extractive/non-extractive
@pytest.mark.parametrize("mode,provider", [("extractive", "extractive"), ("llm", "ollama")])
def test_valid_citations_verified(mode, provider):
    ev = _nist_evidence()
    raw = {
        "mode": mode,
        "citations": ["nist-csf-2.0-overview::chunk-0"],
        "selected_chunk_ids": ["nist-csf-2.0-overview::chunk-0"],
        "refused": False,
    }
    ans = "The NIST CSF provides guidance."
    gen = _gen(ans, raw, provider=provider)
    d = apply_reliability_policy(question="What is the NIST CSF?", evidence=ev, generation=gen)
    assert d.refused is False
    assert d.refusal_reason is None
    assert d.citations == ["nist-csf-2.0-overview::chunk-0"]
    assert d.citation_validation["all_valid"] is True
    assert d.citation_validation["valid_subset_of_evidence"] is True
    assert d.citation_validation["invalid_citations"] == []
    assert d.grounding["heuristic"] is True
    _assert_verified_only(d, ev)
    assert d.answer_text == ans


# C1-T07: Fabricated citation IDs — non-extractive (mixed), no auto-refusal
def test_fabricated_citations_non_extractive_mixed_no_refusal():
    ev = _nist_evidence()
    raw = {"citations": ["nist-csf-2.0-overview::chunk-0", "fabricated-id"], "refused": False}
    ans = "Answer citing evidence."
    gen = _gen(ans, raw, provider="ollama")
    d = apply_reliability_policy(question="What is the NIST CSF?", evidence=ev, generation=gen)
    assert d.refused is False
    assert d.refusal_reason is None
    assert d.answer_text == ans
    assert d.citations == ["nist-csf-2.0-overview::chunk-0"]
    assert "fabricated-id" in d.citation_validation["invalid_citations"]
    assert d.citation_validation["all_valid"] is False
    assert "fabricated-id" not in d.citations
    _assert_verified_only(d, ev)


# C1-T08: Duplicate citation IDs (deduped verified, duplicates reported)
def test_duplicate_citation_ids_deduped():
    ev = _nist_evidence()
    raw = {
        "citations": [
            "nist-csf-2.0-overview::chunk-0",
            "nist-csf-2.0-overview::chunk-0",
            "fake",
            "nist-csf-2.0-overview::chunk-0",
        ],
        "refused": False,
    }
    gen = _gen("ans", raw, provider="ollama")
    d = apply_reliability_policy(question="What is the NIST CSF?", evidence=ev, generation=gen)
    assert d.refused is False
    assert d.citations == ["nist-csf-2.0-overview::chunk-0"]
    assert "nist-csf-2.0-overview::chunk-0" in d.citation_validation["duplicate_citations"]
    assert "fake" in d.citation_validation["invalid_citations"]
    _assert_verified_only(d, ev)


# C1-T09: Missing citations — non-extractive non-refused
def test_missing_citations_non_extractive_not_refused():
    ev = _nist_evidence()
    raw = {"refused": False}
    ans = "An answer without citations."
    gen = _gen(ans, raw, provider="ollama")
    d = apply_reliability_policy(question="What is the NIST CSF?", evidence=ev, generation=gen)
    assert d.refused is False
    assert d.refusal_reason is None
    assert d.answer_text == ans
    assert d.citations == []
    assert d.citation_validation["missing_citations"] is True
    assert d.grounding["heuristic"] is True


# C1-T10: Non-extractive valid citations (row 8 explicit)
def test_non_extractive_valid_citations_preserved():
    ev = _nist_evidence()
    raw = {"citations": ["nist-csf-2.0-overview::chunk-0", "nist-csf-2.0-overview::chunk-1"], "refused": False}
    ans = "Valid answer."
    gen = _gen(ans, raw, provider="ollama")
    d = apply_reliability_policy(question="What is the NIST CSF?", evidence=ev, generation=gen)
    assert d.refused is False
    assert d.answer_text == ans
    assert d.citations == ["nist-csf-2.0-overview::chunk-0", "nist-csf-2.0-overview::chunk-1"]
    assert d.relevance.get("heuristic") is True
    assert d.grounding["heuristic"] is True
    _assert_verified_only(d, ev)


# C1-T11: Non-extractive with no citations (row 10)
def test_non_extractive_no_citations_preserved():
    ev = _nist_evidence()
    raw = {"citations": [], "refused": False}
    ans = "No cite answer."
    gen = _gen(ans, raw, provider="ollama")
    d = apply_reliability_policy(question="What is the NIST CSF?", evidence=ev, generation=gen)
    assert d.refused is False
    assert d.refusal_reason is None
    assert d.answer_text == ans
    assert d.citations == []


# C1-T12: Malformed/missing metadata — extractive preserves contract/result
def test_malformed_missing_metadata_extractive_preserves_refusal():
    ev = _irrelevant_evidence()
    ans = "Answer is not supported by the provided context: retrieved evidence does not appear relevant to the question."
    gen = _gen(ans, {}, provider="extractive", model="extractive-v1")
    d = apply_reliability_policy(question="What is the recipe for chocolate cake?", evidence=ev, generation=gen)
    assert d.refused is True
    assert d.refusal_reason == INSUFFICIENT_RELEVANT_EVIDENCE
    assert d.citations == []
    assert "relevance" in d.normalized_raw and "citation_validation" in d.normalized_raw and "grounding" in d.normalized_raw
    assert d.policy_applied["mode"] == "extractive"


# C1-T13: Malformed/missing metadata — non-extractive + irrelevant evidence (no enforcement)
def test_malformed_missing_metadata_non_extractive_irrelevant_not_enforced():
    ev = _irrelevant_evidence()
    ans = "LLM answer despite irrelevant evidence."
    gen = _gen(ans, {}, provider="ollama")
    d = apply_reliability_policy(question="What is the recipe for chocolate cake?", evidence=ev, generation=gen)
    assert d.refused is False
    assert d.refusal_reason is None
    assert d.answer_text == ans
    assert d.relevance["relevant"] is False
    assert d.relevance["reason"] == INSUFFICIENT_RELEVANT_EVIDENCE
    assert "limitations" in d.relevance
    assert d.grounding["heuristic"] is True
    assert d.citation_validation["missing_citations"] is True


# C1-T14: Malformed/missing metadata — non-extractive + no evidence
def test_malformed_missing_metadata_non_extractive_no_evidence():
    ans = "LLM answer without evidence."
    gen = _gen(ans, {}, provider="ollama")
    d = apply_reliability_policy(question="Q", evidence=[], generation=gen)
    assert d.refused is True
    assert d.refusal_reason == NO_EVIDENCE
    assert "no retrieved evidence" in d.answer_text.lower()


# C1-T15: Grounding weak/failed — reporting-only, no refusal (both modes)
@pytest.mark.parametrize("mode,provider", [("extractive", "extractive"), ("llm", "ollama")])
def test_grounding_reporting_only_never_refuses(mode, provider):
    ev = _nist_evidence()
    raw = {
        "mode": mode,
        "citations": ["nist-csf-2.0-overview::chunk-0"],
        "selected_chunk_ids": ["nist-csf-2.0-overview::chunk-0"],
        "refused": False,
    }
    ans = "Completely unrelated answer text about bananas."
    gen = _gen(ans, raw, provider=provider)
    d = apply_reliability_policy(question="What is the NIST CSF?", evidence=ev, generation=gen)
    assert d.refused is False
    assert d.refusal_reason is None
    assert d.grounding["heuristic"] is True
    assert d.answer_text == ans


# C1-T16: Config safety/structural invariants
def test_config_safety_structural_invariants():
    cfg = ReliabilityPolicyConfig()
    assert cfg.enforce_irrelevance_refusal_for_extractive is True
    assert cfg.enforce_no_evidence_refusal is True
    field_names = {f.name for f in dataclasses.fields(ReliabilityPolicyConfig)}
    assert "enforce_irrelevance_refusal_for_non_extractive" not in field_names
    assert "auto_refuse_non_extractive_on_citation_validation_failure" not in field_names
    assert "auto_refuse_non_extractive_on_grounding_failure" not in field_names
    # no field enables the structurally non-enforcing behaviors
    assert not any(name == "enforce_irrelevance_refusal_for_non_extractive" for name in field_names)
    assert not any("auto_refuse_non_extractive" in name for name in field_names)
    assert not any("grounding" in name and "refusal" in name for name in field_names)


# C1-T17: Determinism & verified-only invariant
def test_determinism_and_verified_only_invariant():
    ev = _nist_evidence()
    raw = {"citations": ["fabricated", "nist-csf-2.0-overview::chunk-1", "fabricated"], "refused": False}
    gen = _gen("answer", raw, provider="ollama")
    decisions = [apply_reliability_policy(question="What is the NIST CSF?", evidence=ev, generation=gen) for _ in range(5)]
    first = decisions[0]
    for d in decisions[1:]:
        assert d.refused == first.refused
        assert d.refusal_reason == first.refusal_reason
        assert d.answer_text == first.answer_text
        assert d.citations == first.citations
        assert d.selected_chunk_ids == first.selected_chunk_ids
        assert d.relevance == first.relevance
        assert d.citation_validation == first.citation_validation
        assert d.grounding == first.grounding
        assert d.normalized_raw["refused"] == first.normalized_raw["refused"]
    _assert_verified_only(first, ev)
    assert "fabricated" not in first.citations


# Helpers behavior sanity
def test_detect_generation_mode_and_normalize_evidence():
    assert detect_generation_mode(raw={"mode": "extractive"}) == "extractive"
    assert detect_generation_mode(provider="extractive") == "extractive"
    assert detect_generation_mode(provider="ollama", raw={}) == "non_extractive"
    items = normalize_evidence_items([
        {"chunk_id": "a", "text": "t"},
        "bad",  # type: ignore[list-item]
        {"id": "b", "chunk_text": "x"},
        {"text": "no id"},
    ])
    assert [i["chunk_id"] for i in items] == ["a", "b"]
    assert items[1]["text"] == "x"


def test_canonical_constants():
    assert NO_EVIDENCE == "no_evidence"
    assert INSUFFICIENT_RELEVANT_EVIDENCE == "insufficient_relevant_evidence"
    assert INSUFFICIENT_EVIDENCE == "insufficient_evidence"


# Issue 1: strict normalization of generator refusal state
@pytest.mark.parametrize(
    "raw_refused",
    ["false", "true", "0", 1, 0, None],
)
def test_strict_refusal_state_normalization_malformed_values(raw_refused):
    ev = _nist_evidence()
    raw = {"citations": ["nist-csf-2.0-overview::chunk-0"], "refused": raw_refused}
    ans = "A supported answer."
    gen = _gen(ans, raw, provider="ollama")
    d = apply_reliability_policy(question="What is the NIST CSF?", evidence=ev, generation=gen)
    # Malformed/non-bool refused values are treated as False (no generic truthiness).
    assert d.refused is False
    assert d.refusal_reason is None
    assert d.answer_text == ans
    assert d.citations == ["nist-csf-2.0-overview::chunk-0"]


def test_strict_refusal_state_accepts_actual_boolean_false():
    ev = _nist_evidence()
    raw = {"citations": ["nist-csf-2.0-overview::chunk-0"], "refused": False}
    ans = "A supported answer."
    gen = _gen(ans, raw, provider="ollama")
    d = apply_reliability_policy(question="What is the NIST CSF?", evidence=ev, generation=gen)
    assert d.refused is False
    assert d.refusal_reason is None
    assert d.answer_text == ans


def test_strict_refusal_state_preserves_valid_boolean_true_canonical_refusal():
    ev = _irrelevant_evidence()
    raw = {
        "mode": "extractive",
        "refused": True,
        "refusal_reason": INSUFFICIENT_RELEVANT_EVIDENCE,
        "citations": [],
    }
    ans = (
        "Answer is not supported by the provided context: retrieved evidence does not appear relevant "
        "to the question. Retrieved chunk_ids: ['cisa-ir::chunk-0']"
    )
    gen = _gen(ans, raw, provider="extractive", model="extractive-v1")
    d = apply_reliability_policy(question="What is the recipe for chocolate cake?", evidence=ev, generation=gen)
    assert d.refused is True
    assert d.refusal_reason == INSUFFICIENT_RELEVANT_EVIDENCE
    assert d.answer_text == ans
    assert d.citations == []


# Issue 2: refusal state/reason consistency
def test_refused_false_with_canonical_reason_normalized_no_evidence_case():
    ev = _nist_evidence()
    raw = {"citations": ["nist-csf-2.0-overview::chunk-0"], "refused": False, "refusal_reason": NO_EVIDENCE}
    ans = "A supported answer."
    gen = _gen(ans, raw, provider="ollama")
    d = apply_reliability_policy(question="What is the NIST CSF?", evidence=ev, generation=gen)
    assert d.refused is False
    assert d.refusal_reason is None
    assert d.answer_text == ans
    assert d.citations == ["nist-csf-2.0-overview::chunk-0"]


def test_refused_false_with_canonical_reason_normalized_insufficient_evidence_case():
    ev = _nist_evidence()
    raw = {
        "mode": "extractive",
        "refused": False,
        "refusal_reason": INSUFFICIENT_EVIDENCE,
        "citations": ["nist-csf-2.0-overview::chunk-0"],
        "relevance": {"relevant": True, "reason": "meaningful_term_overlap"},
    }
    ans = "A supported answer."
    gen = _gen(ans, raw, provider="extractive", model="extractive-v1")
    d = apply_reliability_policy(question="What is the NIST CSF?", evidence=ev, generation=gen)
    assert d.refused is False
    assert d.refusal_reason is None
    assert d.answer_text == ans


def test_refused_true_with_valid_canonical_reason_preserved():
    ev = _nist_evidence()
    raw = {
        "mode": "extractive",
        "refused": True,
        "refusal_reason": INSUFFICIENT_EVIDENCE,
        "citations": [],
        "relevance": {"relevant": True, "reason": "meaningful_term_overlap"},
    }
    ans = "Answer is not supported by the provided context: retrieved evidence was insufficient to answer the question."
    gen = _gen(ans, raw, provider="extractive", model="extractive-v1")
    d = apply_reliability_policy(question="What is the NIST CSF?", evidence=ev, generation=gen)
    assert d.refused is True
    assert d.refusal_reason == INSUFFICIENT_EVIDENCE
    assert d.answer_text == ans


def test_refused_true_with_unknown_reason_normalized_deterministically():
    ev = _nist_evidence()
    raw = {"refused": True, "refusal_reason": "mystery", "citations": ["nist-csf-2.0-overview::chunk-0"]}
    ans = "Some answer."
    gen = _gen(ans, raw, provider="ollama")
    d = apply_reliability_policy(question="What is the NIST CSF?", evidence=ev, generation=gen)
    # refused=True preserved, unknown reason normalized (no canonical non-null leakage)
    assert d.refused is True
    assert d.refusal_reason is None
    assert d.citations == []  # refusals do not expose verified support citations


def test_normalization_does_not_weaken_no_evidence_enforcement():
    raw = {"refused": False, "refusal_reason": "mystery", "citations": []}
    gen = _gen("Some answer", raw, provider="ollama")
    d = apply_reliability_policy(question="Q", evidence=[], generation=gen)
    assert d.refused is True
    assert d.refusal_reason == NO_EVIDENCE
    assert "no retrieved evidence" in d.answer_text.lower()


def test_normalization_does_not_weaken_extractive_irrelevance_enforcement():
    ev = _irrelevant_evidence()
    raw = {"mode": "extractive", "refused": False, "refusal_reason": "mystery", "citations": ["cisa-ir::chunk-0"]}
    ans = "Chocolate cake uses flour."
    gen = _gen(ans, raw, provider="extractive", model="extractive-v1")
    d = apply_reliability_policy(question="What is the recipe for chocolate cake?", evidence=ev, generation=gen)
    assert d.refused is True
    assert d.refusal_reason == INSUFFICIENT_RELEVANT_EVIDENCE
    assert d.citations == []
    assert "does not appear relevant" in d.answer_text.lower()


# Regression: refusal-reason consistency (evidence/relevance inconsistencies)
def test_inconsistent_no_evidence_reason_normalized_when_evidence_exists():
    ev = _nist_evidence()
    raw = {"refused": True, "refusal_reason": NO_EVIDENCE, "citations": []}
    ans = "I cannot answer; no evidence."
    gen = _gen(ans, raw, provider="ollama")
    d = apply_reliability_policy(question="What is the NIST CSF?", evidence=ev, generation=gen)
    assert d.refused is True  # boolean refusal state preserved
    assert d.answer_text == ans  # original answer text preserved
    assert d.refusal_reason is None  # evidence exists -> no_evidence not preserved
    assert d.relevance.get("relevant") is True
    assert d.citations == []  # refusal => no verified support citations


def test_inconsistent_insufficient_relevant_reason_normalized_when_evidence_relevant():
    ev = _nist_evidence()
    raw = {"refused": True, "refusal_reason": INSUFFICIENT_RELEVANT_EVIDENCE, "citations": []}
    ans = "Evidence is not relevant."
    gen = _gen(ans, raw, provider="ollama")
    d = apply_reliability_policy(question="What is the NIST CSF?", evidence=ev, generation=gen)
    assert d.refused is True  # boolean refusal state preserved
    assert d.answer_text == ans  # original answer text preserved
    assert d.refusal_reason is None  # evidence assessed relevant -> irrelevant reason not preserved
    assert d.relevance.get("relevant") is True
    assert d.citations == []


def test_insufficient_evidence_reason_preserved_for_non_extractive_when_relevant():
    ev = _nist_evidence()
    raw = {"refused": True, "refusal_reason": INSUFFICIENT_EVIDENCE, "citations": []}
    ans = "Insufficient evidence to answer."
    gen = _gen(ans, raw, provider="ollama")
    d = apply_reliability_policy(question="What is the NIST CSF?", evidence=ev, generation=gen)
    assert d.refused is True  # boolean refusal state preserved
    assert d.answer_text == ans  # original answer text preserved
    # lexical relevance does not establish evidence sufficiency; generator-owned reason preserved
    assert d.refusal_reason == INSUFFICIENT_EVIDENCE
    assert d.relevance.get("relevant") is True
    assert d.citations == []



def test_claimed_citations_preserved_in_citation_validation():
    evidence = _nist_evidence()
    raw = {"refused": False, "citations": ["nist-csf-2.0-overview::chunk-0", "nist-csf-2.0-overview::chunk-0", "fabricated::x"], "selected_chunk_ids": ["nist-csf-2.0-overview::chunk-0", "nist-csf-2.0-overview::chunk-0", "fabricated::x"]}
    gen = GenerationResult(text="answer", model="m", provider="extractive", usage=None, latency_ms=0.0, raw=dict(raw))
    decision = apply_reliability_policy(question="What is NIST CSF?", evidence=evidence, generation=gen, raw=raw, mode="extractive", provider="extractive")
    assert decision.citation_validation["claimed_citations"] == ["nist-csf-2.0-overview::chunk-0", "nist-csf-2.0-overview::chunk-0", "fabricated::x"]
    assert decision.citation_validation["valid_citations"] == ["nist-csf-2.0-overview::chunk-0"]
    assert decision.citation_validation["invalid_citations"] == ["fabricated::x"]
    assert decision.citation_validation["duplicate_citations"] == ["nist-csf-2.0-overview::chunk-0"]


def test_claimed_citations_missing_or_empty_produces_empty_list():
    raw = {"refused": True, "refusal_reason": "no_evidence", "citations": [], "selected_chunk_ids": []}
    gen = GenerationResult(text="answer", model="m", provider="extractive", usage=None, latency_ms=0.0, raw=dict(raw))
    decision = apply_reliability_policy(question="What is NIST CSF?", evidence=[], generation=gen, raw=raw, mode="extractive", provider="extractive")
    assert decision.citation_validation["claimed_citations"] == []

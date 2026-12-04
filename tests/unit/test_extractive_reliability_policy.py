"""P2 Stage B: extractive generator reliability policy alignment tests.

Covers refusal consistency, citation/traceability invariants, additive Stage A
metadata (reporting-only grounding), determinism, configurable thresholds, and
safe handling of malformed inputs.
"""

from __future__ import annotations

import copy

from measured_rag.generation.extractives import ExtractiveGenerator


def _nist_evidence():
    return [
        {
            "chunk_id": "nist-csf-2.0-overview::chunk-0",
            "text": "The NIST Cybersecurity Framework (CSF) 2.0 provides guidance to help organizations manage cybersecurity risks.",
            "score": 0.42,
            "rank": 1,
            "metadata": {"source": "nist"},
        },
        {
            "chunk_id": "nist-csf-2.0-overview::chunk-1",
            "text": "The CSF Core includes Govern, Identify, Protect, Detect, Respond, and Recover functions.",
            "score": 0.31,
            "rank": 2,
            "metadata": {"source": "nist"},
        },
    ]


def _unrelated_evidence():
    return [
        {
            "chunk_id": "cisa-ir::chunk-0",
            "text": "Incident response plans help organizations prepare for, detect, and recover from cybersecurity incidents.",
            "score": 999.0,
            "rank": 1,
        }
    ]


def test_refusal_reasons_preserved_for_core_cases():
    gen = ExtractiveGenerator(min_overlap=2)
    no_ev = gen.generate("prompt", question="What is NIST CSF?", evidence=[])
    assert no_ev.raw["refused"] is True
    assert no_ev.raw["refusal_reason"] == "no_evidence"

    irrelevant = gen.generate(
        "prompt",
        question="What is the recipe for chocolate cake?",
        evidence=_unrelated_evidence(),
    )
    assert irrelevant.raw["refused"] is True
    assert irrelevant.raw["refusal_reason"] == "insufficient_relevant_evidence"

    insufficient = gen.generate(
        "prompt",
        question="What is the NIST CSF?",
        evidence=[
            {
                "chunk_id": "nist-csf-2.0-overview::chunk-0",
                "text": "The NIST publication provides cybersecurity guidance for organizations.",
                "score": 0.9,
                "rank": 1,
            }
        ],
    )
    assert insufficient.raw["relevance"]["relevant"] is True
    assert insufficient.raw["refused"] is True
    assert insufficient.raw["refusal_reason"] == "insufficient_evidence"


def test_no_meaningful_question_terms_preserves_default_non_refusal_behavior():
    gen = ExtractiveGenerator()
    evidence = _nist_evidence()
    result = gen.generate("prompt", question="is it the and or", evidence=evidence)
    assert result.raw["relevance"]["reason"] == "no_meaningful_question_terms"
    assert result.raw["relevance"]["relevant"] is True
    # Default behavior must not force refusal solely due to no meaningful question terms.
    assert result.raw["refused"] is False
    assert result.raw["refusal_reason"] is None
    assert result.raw["citations"]
    assert result.raw["selected_chunk_ids"] == result.raw["citations"]
    assert result.raw["citation_validation"]["all_valid"] is True


def test_citation_traceability_and_validation_for_grounded_answer():
    gen = ExtractiveGenerator()
    evidence = _nist_evidence()
    valid_ids = {ev["chunk_id"] for ev in evidence}
    result = gen.generate("prompt", question="What is the NIST CSF?", evidence=evidence)

    assert result.raw["refused"] is False
    assert result.raw["citations"] == result.raw["selected_chunk_ids"]
    assert result.raw["citations"]
    assert all(cid in valid_ids for cid in result.raw["citations"])
    cv = result.raw["citation_validation"]
    assert cv["missing_citations"] is False
    assert cv["invalid_citations"] == []
    assert cv["duplicate_citations"] == []
    assert cv["all_valid"] is True
    assert cv["valid_subset_of_evidence"] is True
    for cid in result.raw["citations"]:
        assert f"[chunk_id={cid}]" in result.text


def test_refusal_citation_invariants_and_additive_metadata():
    gen = ExtractiveGenerator(min_overlap=2)
    cases = [
        gen.generate("prompt", question="What is NIST CSF?", evidence=[]),
        gen.generate("prompt", question="What is the recipe for chocolate cake?", evidence=_unrelated_evidence()),
        gen.generate(
            "prompt",
            question="What is the NIST CSF?",
            evidence=[
                {
                    "chunk_id": "nist-csf-2.0-overview::chunk-0",
                    "text": "The NIST publication provides cybersecurity guidance for organizations.",
                    "score": 0.9,
                    "rank": 1,
                }
            ],
        ),
    ]
    for result in cases:
        assert result.raw["refused"] is True
        assert result.raw["citations"] == []
        assert result.raw["selected_chunk_ids"] == []
        assert result.raw["citation_validation"]["missing_citations"] is True
        assert result.raw["citation_validation"]["valid_subset_of_evidence"] is True
        assert "grounding" in result.raw and result.raw["grounding"]["heuristic"] is True
        rel = result.raw["relevance"]
        assert set(rel.keys()) >= {"relevant", "reason", "question_terms", "max_overlap", "matched_terms"}


def test_grounding_metadata_is_reporting_only_and_heuristic():
    gen = ExtractiveGenerator()
    evidence = _unrelated_evidence()
    result = gen.generate(
        "prompt",
        question="What is the recipe for chocolate cake?",
        evidence=evidence,
    )
    # Refusal/reasons remain governed by existing policy, not by grounding report.
    assert result.raw["refused"] is True
    assert result.raw["refusal_reason"] == "insufficient_relevant_evidence"
    grounding = result.raw["grounding"]
    assert grounding["heuristic"] is True
    assert grounding["grounded"] is False
    assert "heuristic" in grounding["method"] or grounding["method"]


def test_deterministic_outputs_and_additive_metadata_across_repeated_calls():
    gen = ExtractiveGenerator()
    evidence = copy.deepcopy(_nist_evidence())
    outputs = [gen.generate("prompt", question="What is the NIST CSF?", evidence=copy.deepcopy(evidence)) for _ in range(5)]
    first = outputs[0]
    for out in outputs[1:]:
        assert out.text == first.text
        assert out.raw["mode"] == first.raw["mode"]
        assert out.raw["refused"] == first.raw["refused"]
        assert out.raw["refusal_reason"] == first.raw["refusal_reason"]
        assert out.raw["citations"] == first.raw["citations"]
        assert out.raw["selected_chunk_ids"] == first.raw["selected_chunk_ids"]
        assert out.raw["question"] == first.raw["question"]
        assert out.raw["relevance"] == first.raw["relevance"]
        assert out.raw["citation_validation"] == first.raw["citation_validation"]
        assert out.raw["grounding"] == first.raw["grounding"]


def test_configurable_thresholds_preserve_defaults_and_are_respected():
    evidence = _nist_evidence()
    question = "What is the NIST CSF?"

    default = ExtractiveGenerator().generate("prompt", question=question, evidence=evidence)
    assert default.raw["refused"] is False
    assert default.raw["citations"]

    # Requiring more chunks with overlap than available can flip relevance (configurable).
    strict = ExtractiveGenerator(relevance_min_chunks_with_overlap=3).generate(
        "prompt", question=question, evidence=evidence
    )
    assert strict.raw["relevance"]["relevant"] is False
    assert strict.raw["refused"] is True
    assert strict.raw["refusal_reason"] == "insufficient_relevant_evidence"

    # No-meaningful-terms can be configured not to be treated as relevant.
    ambig = ExtractiveGenerator(treat_no_meaningful_question_terms_as_relevant=False).generate(
        "prompt", question="is it the and or", evidence=evidence
    )
    assert ambig.raw["relevance"]["reason"] == "no_meaningful_question_terms"
    assert ambig.raw["relevance"]["relevant"] is False
    assert ambig.raw["refused"] is True
    assert ambig.raw["refusal_reason"] == "insufficient_relevant_evidence"

    # Grounding support threshold affects only reporting metadata (not refusal policy).
    reported = ExtractiveGenerator(grounding_min_support_overlap=99).generate(
        "prompt", question=question, evidence=evidence
    )
    assert reported.raw["refused"] is False
    assert reported.raw["refusal_reason"] is None
    assert reported.raw["citations"]
    assert reported.raw["grounding"]["heuristic"] is True
    assert reported.raw["grounding"]["grounded"] is False


def test_safe_malformed_inputs():
    gen = ExtractiveGenerator()
    # malformed question/evidence shapes should not crash; metadata remains present
    result = gen.generate(
        "prompt",
        question=123,  # type: ignore[arg-type]
        evidence=[{"chunk_id": "c1", "text": "nist guidance"}, 42],  # type: ignore[list-item]
    )
    assert "refused" in result.raw
    assert "refusal_reason" in result.raw
    assert "citations" in result.raw
    assert "relevance" in result.raw
    assert "citation_validation" in result.raw
    assert "grounding" in result.raw
    assert result.raw["citation_validation"]["valid_subset_of_evidence"] is True

    none_q = gen.generate("prompt", question=None, evidence=_nist_evidence())  # type: ignore[arg-type]
    assert "relevance" in none_q.raw
    assert "grounding" in none_q.raw

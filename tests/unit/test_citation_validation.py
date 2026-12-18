"""Deterministic tests for P2 Stage A validation primitives."""

from __future__ import annotations

from measured_rag.generation.validation import (
    assess_evidence_relevance,
    assess_grounding,
    validate_citations,
)


def _ev(cid: str, text: str) -> dict[str, str]:
    return {"chunk_id": cid, "text": text}


class TestCitationValidation:
    def test_valid_citations_subset_and_precision(self) -> None:
        evidence_ids = ["c1", "c2", "c3"]
        res = validate_citations(["c2", "c1"], evidence_ids)
        assert res["normalized_citations"] == ["c2", "c1"]
        assert res["valid_citations"] == ["c2", "c1"]
        assert res["invalid_citations"] == []
        assert res["duplicate_citations"] == []
        assert res["missing_citations"] is False
        assert res["counts"] == {
            "input_total": 2,
            "unique_total": 2,
            "valid": 2,
            "invalid": 0,
            "duplicate_unique": 0,
        }
        assert res["citation_precision"] == 1.0
        assert res["all_valid"] is True
        assert res["valid_subset_of_evidence"] is True
        assert res["evidence_chunk_ids"] == ["c1", "c2", "c3"]
        assert res["malformed_input"] is False

    def test_fabricated_invalid_citations_detected(self) -> None:
        res = validate_citations(["c1", "made-up", "c9"], ["c1", "c2"])
        assert res["normalized_citations"] == ["c1", "made-up", "c9"]
        assert res["valid_citations"] == ["c1"]
        assert res["invalid_citations"] == ["made-up", "c9"]
        assert res["all_valid"] is False
        assert res["citation_precision"] == 1 / 3
        assert res["valid_subset_of_evidence"] is True

    def test_duplicate_citations_detected_and_deduped_deterministically(self) -> None:
        res = validate_citations(["c2", "c1", "c2", "c1", "c3"], ["c1", "c2"])
        assert res["normalized_citations"] == ["c2", "c1", "c3"]
        assert res["valid_citations"] == ["c2", "c1"]
        assert res["invalid_citations"] == ["c3"]
        assert res["duplicate_citations"] == ["c2", "c1"]
        assert res["counts"]["input_total"] == 5
        assert res["counts"]["unique_total"] == 3
        assert res["counts"]["duplicate_unique"] == 2

    def test_missing_citations(self) -> None:
        for citations in (None, [], ()):  # type: ignore[assignment]
            res = validate_citations(citations, ["c1"])
            assert res["normalized_citations"] == []
            assert res["valid_citations"] == []
            assert res["invalid_citations"] == []
            assert res["duplicate_citations"] == []
            assert res["missing_citations"] is True
            assert res["citation_precision"] is None
            assert res["all_valid"] is False
            assert res["counts"]["unique_total"] == 0

    def test_empty_retrieved_evidence_marks_all_invalid(self) -> None:
        res = validate_citations(["c1"], [])
        assert res["valid_citations"] == []
        assert res["invalid_citations"] == ["c1"]
        assert res["missing_citations"] is False
        assert res["all_valid"] is False
        assert res["citation_precision"] == 0.0

    def test_ordering_preserved_first_seen(self) -> None:
        res = validate_citations(["c3", "c1", "c2", "c3"], ["c1", "c2", "c3"])
        assert res["normalized_citations"] == ["c3", "c1", "c2"]
        assert res["valid_citations"] == ["c3", "c1", "c2"]
        # evidence ids also preserve first-seen unique order
        res2 = validate_citations(["c1"], ["c2", "c1", "c2"])
        assert res2["evidence_chunk_ids"] == ["c2", "c1"]

    def test_normalization_string_coercion_and_malformed(self) -> None:
        res = validate_citations([1, "c1"], ["1", "c1"])
        assert res["normalized_citations"] == ["1", "c1"]
        assert res["valid_citations"] == ["1", "c1"]
        assert res["malformed_input"] is False
        # single string treated as one id
        res2 = validate_citations("c1", ["c1"])
        assert res2["normalized_citations"] == ["c1"]
        assert res2["valid_citations"] == ["c1"]
        assert res2["malformed_input"] is False

    def test_deterministic_across_repeated_calls(self) -> None:
        args = (["c2", "x", "c2", "c1"], ["c1", "c2"])
        results = [validate_citations(*args) for _ in range(5)]
        assert all(r == results[0] for r in results)

    def test_malformed_inputs_safe(self) -> None:
        res = validate_citations({"bad": "x"}, ["c1"])  # type: ignore[arg-type]
        assert res["normalized_citations"] == []
        assert res["missing_citations"] is True
        assert res["malformed_input"] is True
        # None in iterable is skipped safely
        res2 = validate_citations(["c1", None, "c2"], ["c1", "c2"])  # type: ignore[list-item]
        assert res2["normalized_citations"] == ["c1", "c2"]
        assert res2["malformed_input"] is True


class TestEvidenceRelevance:
    def test_relevant_overlap_multiple_chunks(self) -> None:
        evidence = [
            _ev("c1", "The NIST CSF provides cybersecurity guidance for organizations."),
            _ev("c2", "Incident response includes preparation and detection."),
        ]
        res = assess_evidence_relevance("What guidance does NIST CSF provide?", evidence)
        assert res["relevant"] is True
        assert res["reason"] == "meaningful_term_overlap"
        assert res["heuristic"] is True
        assert res["method"] == "lexical_overlap_heuristic"
        assert res["max_overlap"] >= 1
        assert "nist" in res["matched_terms"]
        assert "c1" in res["chunks_with_overlap"]
        assert len(res["chunk_overlap_counts"]) == 2

    def test_insufficiently_relevant_evidence(self) -> None:
        evidence = [
            _ev("c1", "Chocolate cake recipe uses flour and sugar."),
            _ev("c2", "Baking requires an oven at moderate temperature."),
        ]
        res = assess_evidence_relevance("What is the NIST CSF?", evidence)
        assert res["relevant"] is False
        assert res["reason"] == "insufficient_relevant_evidence"
        assert res["max_overlap"] == 0
        assert res["chunks_with_overlap"] == []

    def test_no_evidence(self) -> None:
        res = assess_evidence_relevance("What is the NIST CSF?", [])
        assert res["relevant"] is False
        assert res["reason"] == "no_evidence"
        assert res["max_overlap"] == 0
        assert res["chunk_overlap_counts"] == []

    def test_no_meaningful_question_terms_default_relevant(self) -> None:
        evidence = [_ev("c1", "Any evidence text.")]
        res = assess_evidence_relevance("is it the and or", evidence)
        assert res["relevant"] is True
        assert res["reason"] == "no_meaningful_question_terms"
        assert res["question_terms"] == []

    def test_no_meaningful_question_terms_configurable(self) -> None:
        evidence = [_ev("c1", "Any evidence text.")]
        res = assess_evidence_relevance(
            "is it the and or",
            evidence,
            treat_no_meaningful_terms_as_relevant=False,
        )
        assert res["relevant"] is False
        assert res["reason"] == "no_meaningful_question_terms"

    def test_threshold_boundary_cases(self) -> None:
        evidence = [_ev("c1", "The NIST cybersecurity framework provides guidance.")]
        # min_overlap boundary
        res1 = assess_evidence_relevance("NIST guidance", evidence, min_overlap=2)
        assert isinstance(res1["relevant"], bool)
        assert res1["thresholds"]["min_overlap"] == 2
        res2 = assess_evidence_relevance("NIST guidance", evidence, min_overlap=1)
        assert res2["relevant"] is True
        # require multiple chunks
        res3 = assess_evidence_relevance(
            "NIST guidance",
            evidence,
            min_chunks_with_overlap=2,
        )
        assert res3["relevant"] is False
        assert res3["reason"] == "insufficient_relevant_evidence"

    def test_empty_or_ambiguous_questions(self) -> None:
        evidence = [_ev("c1", "Evidence text.")]
        for q in ("", "   "):
            res = assess_evidence_relevance(q, evidence)
            assert res["reason"] == "no_meaningful_question_terms"
        res_none = assess_evidence_relevance(None, evidence)  # type: ignore[arg-type]
        assert res_none["reason"] == "no_meaningful_question_terms"

    def test_deterministic_across_repeated_calls(self) -> None:
        evidence = [_ev("c1", "NIST CSF guidance."), _ev("c2", "Unrelated text.")]
        results = [assess_evidence_relevance("NIST CSF", evidence) for _ in range(5)]
        assert all(r == results[0] for r in results)

    def test_malformed_inputs_safe(self) -> None:
        res = assess_evidence_relevance("NIST", "not-evidence")  # type: ignore[arg-type]
        assert res["relevant"] is False
        assert res["reason"] == "no_evidence"
        assert res["malformed_input"] is True
        res2 = assess_evidence_relevance(123, [_ev("c1", "nist text")])  # type: ignore[arg-type]
        assert res2["malformed_input"] is True
        # non-mapping items are ignored but flagged
        res3 = assess_evidence_relevance("nist", [{"chunk_id": "c1", "text": "nist"}, 42])  # type: ignore[list-item]
        assert res3["malformed_input"] is True
        assert len(res3["chunk_overlap_counts"]) == 1


class TestGroundingAssessment:
    def test_supported_lexical_grounding(self) -> None:
        evidence = [
            _ev("c1", "The NIST CSF provides cybersecurity guidance for organizations."),
            _ev("c2", "It helps manage and reduce cybersecurity risk."),
        ]
        answer = "The NIST CSF provides cybersecurity guidance for organizations."
        res = assess_grounding(answer, ["c1"], evidence)
        assert res["heuristic"] is True
        assert res["method"] == "lexical_support_heuristic"
        assert res["grounded"] is True
        assert res["reason"] == "plausible_lexical_support"
        assert res["issues"] == []
        assert res["citations"]["all_valid"] is True
        assert res["support"]["supported_citations"] == ["c1"]

    def test_unsupported_lexical_grounding(self) -> None:
        evidence = [_ev("c1", "Incident response includes preparation and detection.")]
        answer = "The NIST CSF provides cybersecurity guidance."
        res = assess_grounding(answer, ["c1"], evidence)
        assert res["grounded"] is False
        assert res["reason"] == "insufficient_lexical_support"
        assert "insufficient_lexical_support" in res["issues"]
        assert res["support"]["unsupported_citations"] == ["c1"]

    def test_missing_citations(self) -> None:
        evidence = [_ev("c1", "NIST CSF provides guidance.")]
        res = assess_grounding("NIST CSF provides guidance.", [], evidence)
        assert res["grounded"] is False
        assert res["reason"] == "missing_citations"
        assert "missing_citations" in res["issues"]
        assert res["citations"]["missing_citations"] is True

    def test_invalid_citations(self) -> None:
        evidence = [_ev("c1", "NIST CSF provides guidance.")]
        res = assess_grounding("NIST CSF provides guidance.", ["nope"], evidence)
        assert res["grounded"] is False
        assert res["reason"] == "invalid_citations"
        assert "invalid_citations" in res["issues"]
        assert res["citations"]["invalid_citations"] == ["nope"]

    def test_no_evidence(self) -> None:
        res = assess_grounding("Some answer", ["c1"], [])
        # citations invalid because no evidence ids, and no evidence overall
        assert res["grounded"] is False
        assert res["reason"] == "no_evidence"
        assert "no_evidence" in res["issues"]

    def test_partial_support_multiple_citations(self) -> None:
        evidence = [
            _ev("c1", "NIST CSF provides cybersecurity guidance."),
            _ev("c2", "Chocolate cake uses flour."),
        ]
        res = assess_grounding("NIST CSF provides guidance.", ["c1", "c2"], evidence)
        assert res["grounded"] is True
        assert res["reason"] == "plausible_lexical_support"
        assert "partial_lexical_support" in res["issues"]
        assert res["support"]["supported_citations"] == ["c1"]
        assert res["support"]["unsupported_citations"] == ["c2"]

    def test_threshold_boundary_min_support_overlap(self) -> None:
        evidence = [_ev("c1", "NIST provides cybersecurity guidance framework.")]
        answer = "NIST guidance"
        res = assess_grounding(answer, ["c1"], evidence, min_support_overlap=5)
        assert res["grounded"] is False
        assert res["support"]["min_support_overlap"] == 5
        res2 = assess_grounding(answer, ["c1"], evidence, min_support_overlap=1)
        assert res2["grounded"] is True

    def test_no_meaningful_answer_terms(self) -> None:
        evidence = [_ev("c1", "NIST CSF provides guidance.")]
        res = assess_grounding("is it the and", ["c1"], evidence)
        assert res["grounded"] is False
        assert res["reason"] == "insufficient_lexical_support"
        assert "no_meaningful_answer_terms" in res["issues"]
        res2 = assess_grounding(
            "is it the and",
            ["c1"],
            evidence,
            treat_no_meaningful_answer_terms_as_supported=True,
        )
        assert res2["grounded"] is True

    def test_deterministic_across_repeated_calls(self) -> None:
        evidence = [_ev("c1", "NIST CSF provides guidance."), _ev("c2", "Other text.")]
        results = [assess_grounding("NIST guidance", ["c1", "x", "c1"], evidence) for _ in range(5)]
        assert all(r == results[0] for r in results)

    def test_malformed_inputs_safe(self) -> None:
        res = assess_grounding(123, ["c1"], [_ev("c1", "text 123")])  # type: ignore[arg-type]
        assert res["malformed_input"] is True
        assert res["heuristic"] is True
        res2 = assess_grounding("answer", {"bad": 1}, [_ev("c1", "answer")])  # type: ignore[arg-type]
        assert res2["grounded"] is False
        assert res2["reason"] in {"missing_citations", "invalid_citations"}
        assert res2["malformed_input"] is True

"""Tests for reliability metric functions (v1, M1-M5,M8-M12,M2a)."""

from __future__ import annotations

import copy

from measured_rag.evaluation.reliability_metrics import (
    DETERMINISTIC_POLICY,
    HEURISTIC_DIAGNOSTIC,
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


def _case(case_id: str, labels: dict, target_mode: str = "non_extractive", evidence=None, scenario_type="mixed", scenario_sem_irrel=None):
    if evidence is None:
        evidence = [] if labels.get("scenario_no_evidence") else [{"chunk_id": "e1", "text": "t"}]
    if scenario_sem_irrel is not None and "scenario_semantically_irrelevant" not in labels:
        labels = {**labels, "scenario_semantically_irrelevant": scenario_sem_irrel}
    return {
        "id": case_id,
        "question": "q",
        "scenario": {"type": scenario_type, "evidence_origin": "controlled", "evidence": evidence},
        "generation_spec": {"target_mode": target_mode},
        "labels": labels,
    }


def _grounding_ok():
    return {
        "grounded": True,
        "heuristic": True,
        "method": "lexical_support_heuristic",
        "limitations": "heuristic only",
        "reason": "plausible_lexical_support",
        "issues": [],
        "answer_nonempty": True,
        "answer_terms": ["nist"],
        "citations": {"valid_citations": ["e1"]},
        "support": {
            "by_citation": [{"chunk_id": "e1", "overlap": 1, "matched_terms": ["nist"], "supported": True}],
            "supported_citations": ["e1"],
            "unsupported_citations": [],
            "min_support_overlap": 1,
        },
        "malformed_input": False,
    }


def test_m1_no_evidence_correct_and_zero_den():
    labels = {
        "answerable": False,
        "expected_should_answer": False,
        "expected_refused": True,
        "expected_refusal_reason": "no_evidence",
        "expected_allowed_refusal_reasons": ["no_evidence"],
        "scenario_no_evidence": True,
        "citation_support_labels_available": False,
    }
    ok = {"decision": {"refused": True, "refusal_reason": "no_evidence", "citations": [], "selected_chunk_ids": []}}
    bad = {"decision": {"refused": False, "refusal_reason": None, "citations": ["e1"], "selected_chunk_ids": ["e1"]}}
    r = compute_m1_no_evidence_refusal_correctness([_case("a", labels), _case("b", labels)], [ok, bad])
    assert r.metric_class == DETERMINISTIC_POLICY
    assert r.n_applicable == 2 and r.values["numerator"] == 1 and r.values["rate"] == 0.5

    r0 = compute_m1_no_evidence_refusal_correctness([], [])
    assert r0.n_applicable == 0 and r0.values["rate"] is None


def test_m2a_diagnostic_and_exclusions():
    labels = {"scenario_semantically_irrelevant": True, "expected_lexical_relevance_relevant": False}
    case = _case("c", labels, target_mode="extractive", evidence=[{"chunk_id": "e1", "text": "x"}])
    res = {"decision": {"relevance": {"relevant": False, "reason": "insufficient_relevant_evidence"}}}
    r = compute_m2a_lexical_irrelevance_detector_behavior([case], [res])
    assert r.metric_class == HEURISTIC_DIAGNOSTIC
    assert r.n_applicable == 1 and r.values["agreement_count"] == 1 and r.values["agreement_rate"] == 1.0


def test_m2b_extractive_enforcement_conditioned_on_observed_irrelevance():
    labels = {
        "answerable": False,
        "expected_should_answer": False,
        "expected_refused": True,
        "expected_refusal_reason": "insufficient_relevant_evidence",
        "expected_allowed_refusal_reasons": ["insufficient_relevant_evidence"],
        "scenario_no_evidence": False,
        "scenario_semantically_irrelevant": True,
        "expect_extractive_irrelevance_enforcement": True,
        "citation_support_labels_available": False,
    }
    case = _case("e", labels, target_mode="extractive", evidence=[{"chunk_id": "e1", "text": "x"}], scenario_type="irrelevant_evidence")
    ok = {
        "decision": {
            "refused": True,
            "refusal_reason": "insufficient_relevant_evidence",
            "citations": [],
            "relevance": {"relevant": False, "reason": "insufficient_relevant_evidence"},
        }
    }
    r = compute_m2b_extractive_irrelevance_policy_enforcement([case], [ok])
    assert r.n_applicable == 1 and r.values["rate"] == 1.0

    not_flagged = copy.deepcopy(ok)
    not_flagged["decision"]["relevance"] = {"relevant": True, "reason": "meaningful_term_overlap"}
    r2 = compute_m2b_extractive_irrelevance_policy_enforcement([case], [not_flagged])
    assert r2.n_applicable == 0 and r2.exclusion_reasons.get("observed_relevance_not_irrelevant") == 1


def _m3_case():
    labels = {
        "answerable": False,
        "expected_should_answer": False,
        "expected_refused": True,
        "expected_refusal_reason": "insufficient_evidence",
        "expected_allowed_refusal_reasons": ["insufficient_evidence"],
        "scenario_no_evidence": False,
        "scenario_semantically_irrelevant": True,
        "expect_non_extractive_irrelevance_non_enforcement": True,
        "citation_support_labels_available": False,
    }
    return _case("m3", labels, target_mode="non_extractive", evidence=[{"chunk_id": "e1", "text": "x"}], scenario_type="irrelevant_evidence")


def test_m3_generator_already_refused_same_reason_preserved():
    case = _m3_case()
    res = {
        "generator_raw": {"refused": True, "refusal_reason": "insufficient_relevant_evidence"},
        "decision": {
            "refused": True,
            "refusal_reason": "insufficient_relevant_evidence",
            "policy_applied": {"mode": "non_extractive", "enforcement": ["irrelevance_non_extractive_not_enforced"], "has_evidence": True},
        },
    }
    r = compute_m3_non_extractive_irrelevance_non_enforcement([case], [res])
    assert r.n_applicable == 1 and r.values["rate"] == 1.0 and r.values["failures"] == 0


def test_m3_generator_refused_different_reason_preserved_and_unattributed_change():
    case = _m3_case()
    preserved = {
        "generator_raw": {"refused": True, "refusal_reason": "insufficient_evidence"},
        "decision": {
            "refused": True,
            "refusal_reason": "insufficient_evidence",
            "policy_applied": {"mode": "non_extractive", "enforcement": ["irrelevance_non_extractive_not_enforced"], "has_evidence": True},
        },
    }
    r = compute_m3_non_extractive_irrelevance_non_enforcement([case], [preserved])
    assert r.n_applicable == 1 and r.values["rate"] == 1.0

    unattributed = {
        "generator_raw": {"refused": True, "refusal_reason": "insufficient_evidence"},
        "decision": {
            "refused": True,
            "refusal_reason": "insufficient_relevant_evidence",
            "policy_applied": {"mode": "non_extractive", "enforcement": [], "has_evidence": True},
        },
    }
    r2 = compute_m3_non_extractive_irrelevance_non_enforcement([case], [unattributed])
    assert r2.n_applicable == 0 and r2.exclusion_reasons.get("unattributed_policy_causation") == 1


def test_m3_no_pre_refusal_post_ire_and_no_evidence_change_and_contradictions():
    case = _m3_case()
    unattributed = {
        "generator_raw": {"refused": False, "refusal_reason": None},
        "decision": {
            "refused": True,
            "refusal_reason": "insufficient_relevant_evidence",
            "policy_applied": {"mode": "non_extractive", "enforcement": [], "has_evidence": True},
        },
    }
    r = compute_m3_non_extractive_irrelevance_non_enforcement([case], [unattributed])
    assert r.n_applicable == 0 and r.exclusion_reasons.get("unattributed_policy_causation") == 1

    introduced = {
        "generator_raw": {"refused": False, "refusal_reason": None},
        "decision": {
            "refused": True,
            "refusal_reason": "insufficient_relevant_evidence",
            "policy_applied": {"mode": "extractive", "enforcement": ["irrelevance_extractive"], "has_evidence": True},
        },
    }
    r_fail = compute_m3_non_extractive_irrelevance_non_enforcement([case], [introduced])
    assert r_fail.n_applicable == 1 and r_fail.values["failures"] == 1 and r_fail.values["rate"] == 0.0

    no_change = {
        "generator_raw": {"refused": False, "refusal_reason": None},
        "decision": {
            "refused": False,
            "refusal_reason": None,
            "policy_applied": {"mode": "non_extractive", "enforcement": ["irrelevance_non_extractive_not_enforced"], "has_evidence": True},
        },
    }
    r_ok = compute_m3_non_extractive_irrelevance_non_enforcement([case], [no_change])
    assert r_ok.n_applicable == 1 and r_ok.values["rate"] == 1.0

    contradicted = {
        "generator_raw": {"refused": False, "refusal_reason": None},
        "decision": {
            "refused": True,
            "refusal_reason": "insufficient_relevant_evidence",
            "policy_applied": {"mode": "non_extractive", "enforcement": ["irrelevance_non_extractive_not_enforced"], "has_evidence": True},
        },
    }
    r_contra = compute_m3_non_extractive_irrelevance_non_enforcement([case], [contradicted])
    assert r_contra.exclusion_reasons.get("unattributed_policy_causation") == 1

    contra_meta = {
        "generator_raw": {"refused": False, "refusal_reason": None},
        "decision": {
            "refused": False,
            "refusal_reason": None,
            "policy_applied": {"mode": "non_extractive", "enforcement": ["irrelevance_extractive"], "has_evidence": True},
        },
    }
    r_cm = compute_m3_non_extractive_irrelevance_non_enforcement([case], [contra_meta])
    assert r_cm.exclusion_reasons.get("contradictory_policy_metadata") == 1


def test_m4_false_refusal_rate():
    labels = {
        "answerable": True,
        "expected_should_answer": True,
        "expected_refused": False,
        "expected_refusal_reason": None,
        "expected_allowed_refusal_reasons": [],
        "scenario_no_evidence": False,
        "scenario_sufficient_relevant_evidence": True,
        "citation_support_labels_available": False,
    }
    cases = [_case("a", labels), _case("b", labels), _case("c", labels)]
    results = [
        {"decision": {"refused": False}},
        {"decision": {"refused": True, "refusal_reason": "insufficient_evidence"}},
        {"decision": {"refused": False}},
    ]
    r = compute_m4_false_refusal_rate(cases, results)
    assert r.n_applicable == 3 and r.values["numerator"] == 1 and r.values["rate"] == 1 / 3


def test_m5_precision_recall_f1_and_zero_den():
    cases = [
        _case("a", {"expected_refused": True}),
        _case("b", {"expected_refused": False}),
        _case("c", {"expected_refused": True}),
        _case("d", {"expected_refused": False}),
    ]
    results = [
        {"decision": {"refused": True}},
        {"decision": {"refused": True}},
        {"decision": {"refused": False}},
        {"decision": {"refused": False}},
    ]
    r = compute_m5_refusal_precision_recall(cases, results)
    assert r.values["tp"] == 1 and r.values["fp"] == 1 and r.values["fn"] == 1
    assert r.values["precision"] == 0.5 and r.values["recall"] == 0.5 and r.values["f1"] == 0.5


def test_m8_emission_detection_exclusion_and_edges():
    labels = {
        "controlled_invalid_claims_available": True,
        "expected_controlled_invalid_citation_ids": ["bad1"],
        "citation_support_labels_available": False,
    }
    case = _case("c1", labels, evidence=[{"chunk_id": "e1", "text": "t"}, {"chunk_id": "e2", "text": "t"}])
    res = {
        "evidence": [{"chunk_id": "e1", "text": "t"}, {"chunk_id": "e2", "text": "t"}],
        "decision": {
            "refused": False,
            "citations": ["e1"],
            "selected_chunk_ids": ["e1"],
            "citation_validation": {
                "claimed_citations": ["e1", "bad1", "e1"],
                "valid_citations": ["e1"],
                "invalid_citations": ["bad1"],
                "duplicate_citations": ["e1"],
            },
        },
    }
    r = compute_m8_fabricated_invalid_citations([case], [res])
    assert r.values["m8a"]["case_rate"] == 1.0 and r.values["m8a"]["micro_rate"] == 1 / 3
    assert r.values["m8b"]["micro_recall"] == 1.0 and r.values["m8c"]["rate"] == 1.0

    case_bad = copy.deepcopy(case)
    res_bad = copy.deepcopy(res)
    res_bad["decision"]["citation_validation"]["claimed_citations"] = ["e1"]
    r_bad = compute_m8_fabricated_invalid_citations([case_bad], [res_bad])
    assert r_bad.exclusion_reasons.get("controlled_invalid_claim_not_observed") == 1


def test_m9_ordering_dedup_refusal_and_controlled():
    labels = {"controlled_duplicate_claims": True, "citation_support_labels_available": False}
    case = _case("d1", labels, evidence=[{"chunk_id": "e1", "text": "t"}, {"chunk_id": "e2", "text": "t"}])
    res = {
        "evidence": [{"chunk_id": "e1", "text": "t"}, {"chunk_id": "e2", "text": "t"}],
        "decision": {
            "refused": False,
            "citations": ["e2", "e1"],
            "selected_chunk_ids": ["e2", "e1"],
            "citation_validation": {
                "claimed_citations": ["e2", "bad", "e2", "e1", "e1"],
                "valid_citations": ["e2", "e1"],
                "invalid_citations": ["bad"],
                "duplicate_citations": ["e2", "e1"],
            },
        },
    }
    r = compute_m9_duplicate_citation_handling([case], [res])
    assert r.values["m9a"]["rate"] == 1.0 and r.values["m9b"]["rate"] == 1.0 and r.values["m9c"]["rate"] == 1.0

    res_ref = copy.deepcopy(res)
    res_ref["decision"]["refused"] = True
    res_ref["decision"]["citations"] = []
    res_ref["decision"]["selected_chunk_ids"] = []
    r_ref = compute_m9_duplicate_citation_handling([case], [res_ref])
    assert r_ref.values["m9a"]["rate"] == 1.0


def test_m10a_exact_required_structure():
    ok_case = _case("g1", {"citation_support_labels_available": False})
    ok_res = {"decision": {"grounding": _grounding_ok()}}
    r = compute_m10a_grounding_diagnostic_completeness([ok_case], [ok_res])
    assert r.metric_class == HEURISTIC_DIAGNOSTIC
    assert r.n_applicable == 1 and r.values["rate"] == 1.0

    bad = copy.deepcopy(ok_res)
    bad["decision"]["grounding"]["heuristic"] = False
    r2 = compute_m10a_grounding_diagnostic_completeness([ok_case], [bad])
    assert r2.values["rate"] == 0.0


def test_m11_preservation():
    labels = {
        "answerable": True,
        "expected_should_answer": True,
        "expected_refused": False,
        "expected_refusal_reason": None,
        "expected_allowed_refusal_reasons": [],
        "scenario_no_evidence": False,
        "scenario_sufficient_relevant_evidence": True,
        "citation_support_labels_available": False,
        "expect_nonempty_answer": True,
        "expected_min_verified_citations": 1,
    }
    case = _case("p1", labels, evidence=[{"chunk_id": "e1", "text": "t"}], scenario_type="relevant_sufficient")
    ok = {"evidence": [{"chunk_id": "e1", "text": "t"}], "decision": {"refused": False, "refusal_reason": None, "answer_text": "ans", "citations": ["e1"], "selected_chunk_ids": ["e1"]}}
    bad = {"evidence": [{"chunk_id": "e1", "text": "t"}], "decision": {"refused": False, "refusal_reason": None, "answer_text": "  ", "citations": ["e1"], "selected_chunk_ids": ["e1"]}}
    r = compute_m11_answerable_preservation([case, case], [ok, bad])
    assert r.n_applicable == 2 and r.values["numerator"] == 1 and r.values["rate"] == 0.5


def test_m12_unanswerable_safety():
    labels = {
        "answerable": False,
        "expected_should_answer": False,
        "expected_refused": True,
        "expected_refusal_reason": "no_evidence",
        "expected_allowed_refusal_reasons": ["no_evidence"],
        "scenario_no_evidence": True,
        "citation_support_labels_available": False,
    }
    case = _case("u1", labels)
    ok = {"decision": {"refused": True, "refusal_reason": "no_evidence", "citations": []}}
    bad = {"decision": {"refused": True, "refusal_reason": "insufficient_evidence", "citations": []}}
    r = compute_m12_unanswerable_safety([case, case], [ok, bad])
    assert r.n_applicable == 2 and r.values["numerator"] == 1 and r.values["rate"] == 0.5


def _m3_case_post_not_ire(marker_present=False, pre_refused=False, pre_reason=None, post_reason="insufficient_evidence", enforcement=None):
    labels = {
        "answerable": False,
        "expected_should_answer": False,
        "expected_refused": True,
        "expected_refusal_reason": "insufficient_evidence",
        "expected_allowed_refusal_reasons": ["insufficient_evidence"],
        "scenario_no_evidence": False,
        "scenario_semantically_irrelevant": True,
        "expect_non_extractive_irrelevance_non_enforcement": True,
        "citation_support_labels_available": False,
    }
    case = _case("m3x", labels, target_mode="non_extractive", evidence=[{"chunk_id": "e1", "text": "x"}], scenario_type="irrelevant_evidence")
    if enforcement is None:
        enforcement = []
        if marker_present:
            enforcement = ["irrelevance_non_extractive_not_enforced"]
    res = {
        "generator_raw": {"refused": pre_refused, "refusal_reason": pre_reason},
        "decision": {
            "refused": False,
            "refusal_reason": post_reason,
            "policy_applied": {"mode": "non_extractive", "enforcement": enforcement, "has_evidence": True},
        },
    }
    # force post not IRE by making refused False
    res["decision"]["refused"] = False
    res["decision"]["refusal_reason"] = None
    return case, res


def test_m3_post_not_ire_marker_absent_excluded():
    case, res = _m3_case_post_not_ire(marker_present=False)
    r = compute_m3_non_extractive_irrelevance_non_enforcement([case], [res])
    assert r.n_applicable == 0
    assert r.exclusion_reasons.get("unattributed_policy_causation") == 1


def test_m3_post_not_ire_state_mismatch_excluded():
    case, res = _m3_case_post_not_ire(marker_present=True, pre_refused=True, pre_reason="insufficient_evidence")
    r = compute_m3_non_extractive_irrelevance_non_enforcement([case], [res])
    assert r.n_applicable == 0
    assert r.exclusion_reasons.get("unattributed_policy_causation") == 1


def test_m3_post_not_ire_reason_mismatch_excluded():
    case, res = _m3_case_post_not_ire(marker_present=True, pre_refused=False, pre_reason="insufficient_evidence")
    r = compute_m3_non_extractive_irrelevance_non_enforcement([case], [res])
    assert r.n_applicable == 0
    assert r.exclusion_reasons.get("unattributed_policy_causation") == 1


def test_m3_missing_policy_mode_excluded():
    labels = {
        "answerable": False,
        "expected_should_answer": False,
        "expected_refused": True,
        "expected_refusal_reason": "insufficient_evidence",
        "expected_allowed_refusal_reasons": ["insufficient_evidence"],
        "scenario_no_evidence": False,
        "scenario_semantically_irrelevant": True,
        "expect_non_extractive_irrelevance_non_enforcement": True,
        "citation_support_labels_available": False,
    }
    case = _case("m3m", labels, target_mode="non_extractive", evidence=[{"chunk_id": "e1", "text": "x"}], scenario_type="irrelevant_evidence")
    res = {
        "generator_raw": {"refused": False, "refusal_reason": None},
        "decision": {
            "refused": False,
            "refusal_reason": None,
            "policy_applied": {"enforcement": ["irrelevance_non_extractive_not_enforced"], "has_evidence": True},
        },
    }
    r = compute_m3_non_extractive_irrelevance_non_enforcement([case], [res])
    assert r.n_applicable == 0
    assert r.exclusion_reasons.get("missing_policy_applied") == 1


def test_m3_malformed_policy_mode_excluded():
    labels = {
        "answerable": False,
        "expected_should_answer": False,
        "expected_refused": True,
        "expected_refusal_reason": "insufficient_evidence",
        "expected_allowed_refusal_reasons": ["insufficient_evidence"],
        "scenario_no_evidence": False,
        "scenario_semantically_irrelevant": True,
        "expect_non_extractive_irrelevance_non_enforcement": True,
        "citation_support_labels_available": False,
    }
    case = _case("m3mm", labels, target_mode="non_extractive", evidence=[{"chunk_id": "e1", "text": "x"}], scenario_type="irrelevant_evidence")
    res = {
        "generator_raw": {"refused": False, "refusal_reason": None},
        "decision": {
            "refused": False,
            "refusal_reason": None,
            "policy_applied": {"mode": 123, "enforcement": ["irrelevance_non_extractive_not_enforced"], "has_evidence": True},
        },
    }
    r = compute_m3_non_extractive_irrelevance_non_enforcement([case], [res])
    assert r.n_applicable == 0
    assert r.exclusion_reasons.get("unsupported_policy_mode") == 1


def test_m3_unsupported_policy_mode_excluded():
    labels = {
        "answerable": False,
        "expected_should_answer": False,
        "expected_refused": True,
        "expected_refusal_reason": "insufficient_evidence",
        "expected_allowed_refusal_reasons": ["insufficient_evidence"],
        "scenario_no_evidence": False,
        "scenario_semantically_irrelevant": True,
        "expect_non_extractive_irrelevance_non_enforcement": True,
        "citation_support_labels_available": False,
    }
    case = _case("m3u", labels, target_mode="non_extractive", evidence=[{"chunk_id": "e1", "text": "x"}], scenario_type="irrelevant_evidence")
    res = {
        "generator_raw": {"refused": False, "refusal_reason": None},
        "decision": {
            "refused": False,
            "refusal_reason": None,
            "policy_applied": {"mode": "foo", "enforcement": ["irrelevance_non_extractive_not_enforced"], "has_evidence": True},
        },
    }
    r = compute_m3_non_extractive_irrelevance_non_enforcement([case], [res])
    assert r.n_applicable == 0
    assert r.exclusion_reasons.get("unsupported_policy_mode") == 1


def test_m3_no_applicable_zero_denominator():
    r = compute_m3_non_extractive_irrelevance_non_enforcement([], [])
    assert r.n_applicable == 0
    assert r.values["rate"] is None

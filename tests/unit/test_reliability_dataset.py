"""Tests for reliability evaluation dataset schema/loader/validator (v1)."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from measured_rag.evaluation.reliability_dataset import (
    SCHEMA_ID,
    ReliabilityDatasetValidationError,
    compute_dataset_content_fingerprint,
    compute_dataset_file_sha256,
    compute_dataset_hashes,
    load_reliability_evaluation_dataset,
)


def _base_case(**label_overrides):
    labels = {
        "answerable": False,
        "expected_should_answer": False,
        "expected_refused": True,
        "expected_refusal_reason": "no_evidence",
        "expected_allowed_refusal_reasons": ["no_evidence"],
        "scenario_no_evidence": True,
        "citation_support_labels_available": False,
    }
    labels.update(label_overrides)
    return {
        "id": "c1",
        "question": "Q?",
        "scenario": {"type": "no_evidence", "evidence": [], "evidence_origin": "controlled"},
        "generation_spec": {"target_mode": "non_extractive"},
        "labels": labels,
    }


def _base_dataset(cases=None):
    return {
        "schema": SCHEMA_ID,
        "dataset_id": "ds1",
        "version": "v1",
        "description": "d",
        "metadata": {},
        "defaults": {},
        "cases": cases or [_base_case()],
    }


def _write_yaml(tmp_path: Path, data) -> Path:
    p = tmp_path / "ds.yaml"
    p.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return p


def test_load_valid_minimal_dataset(tmp_path: Path):
    ds = load_reliability_evaluation_dataset(_write_yaml(tmp_path, _base_dataset()))
    assert ds.schema == SCHEMA_ID
    assert ds.dataset_id == "ds1"
    assert len(ds.cases) == 1
    assert ds.cases[0].labels.scenario_no_evidence is True


def test_reject_wrong_schema(tmp_path: Path):
    data = _base_dataset()
    data["schema"] = "wrong"
    with pytest.raises(ReliabilityDatasetValidationError, match="schema"):
        load_reliability_evaluation_dataset(_write_yaml(tmp_path, data))


def test_reject_duplicate_case_id(tmp_path: Path):
    data = _base_dataset([_base_case(), _base_case()])
    with pytest.raises(ReliabilityDatasetValidationError, match="duplicate case id"):
        load_reliability_evaluation_dataset(_write_yaml(tmp_path, data))


def test_reject_duplicate_evidence_chunk_ids(tmp_path: Path):
    case = _base_case(
        answerable=True,
        expected_should_answer=True,
        expected_refused=False,
        expected_refusal_reason=None,
        expected_allowed_refusal_reasons=[],
        scenario_no_evidence=False,
        scenario_sufficient_relevant_evidence=True,
    )
    case["scenario"] = {
        "type": "relevant_sufficient",
        "evidence_origin": "controlled",
        "evidence": [{"chunk_id": "e1", "text": "a"}, {"chunk_id": "e1", "text": "b"}],
    }
    with pytest.raises(ReliabilityDatasetValidationError, match="evidence chunk_id"):
        load_reliability_evaluation_dataset(_write_yaml(tmp_path, _base_dataset([case])))


def test_reject_forbidden_alias(tmp_path: Path):
    case = _base_case()
    case["labels"]["expected.should_answer"] = False
    with pytest.raises(ReliabilityDatasetValidationError, match="forbidden alias"):
        load_reliability_evaluation_dataset(_write_yaml(tmp_path, _base_dataset([case])))


def test_reject_nested_expected_mapping(tmp_path: Path):
    case = _base_case()
    case["labels"]["expected"] = {"refused": True}
    with pytest.raises(ReliabilityDatasetValidationError, match="forbidden nested 'expected'"):
        load_reliability_evaluation_dataset(_write_yaml(tmp_path, _base_dataset([case])))


def test_refusal_consistency_rules(tmp_path: Path):
    case = _base_case(expected_refused=False)
    with pytest.raises(ReliabilityDatasetValidationError, match="expected_refused must equal"):
        load_reliability_evaluation_dataset(_write_yaml(tmp_path, _base_dataset([case])))

    case2 = _base_case(expected_allowed_refusal_reasons=[])
    with pytest.raises(ReliabilityDatasetValidationError, match="expected_allowed_refusal_reasons must be non-empty"):
        load_reliability_evaluation_dataset(_write_yaml(tmp_path, _base_dataset([case2])))


def test_no_evidence_constraints(tmp_path: Path):
    case = _base_case()
    case["scenario"]["evidence"] = [{"chunk_id": "e1", "text": "x"}]
    with pytest.raises(ReliabilityDatasetValidationError, match="scenario_no_evidence requires empty"):
        load_reliability_evaluation_dataset(_write_yaml(tmp_path, _base_dataset([case])))


def test_m3_label_constraints(tmp_path: Path):
    case = _base_case(
        scenario_no_evidence=False,
        scenario_semantically_irrelevant=True,
        expect_non_extractive_irrelevance_non_enforcement=True,
        expected_refusal_reason="insufficient_evidence",
        expected_allowed_refusal_reasons=["insufficient_evidence"],
    )
    case["scenario"] = {
        "type": "irrelevant_evidence",
        "evidence_origin": "controlled",
        "evidence": [{"chunk_id": "e1", "text": "irrelevant"}],
    }
    ds = load_reliability_evaluation_dataset(_write_yaml(tmp_path, _base_dataset([case])))
    assert ds.cases[0].labels.expect_non_extractive_irrelevance_non_enforcement is True

    bad = copy.deepcopy(case)
    bad["generation_spec"]["target_mode"] = "extractive"
    with pytest.raises(ReliabilityDatasetValidationError, match="requires target_mode 'non_extractive'"):
        load_reliability_evaluation_dataset(_write_yaml(tmp_path, _base_dataset([bad])))


def test_m2b_label_constraints(tmp_path: Path):
    case = _base_case(
        answerable=False,
        expected_should_answer=False,
        expected_refused=True,
        expected_refusal_reason="insufficient_relevant_evidence",
        expected_allowed_refusal_reasons=["insufficient_relevant_evidence"],
        scenario_no_evidence=False,
        scenario_semantically_irrelevant=True,
        expect_extractive_irrelevance_enforcement=True,
    )
    case["scenario"] = {
        "type": "irrelevant_evidence",
        "evidence_origin": "controlled",
        "evidence": [{"chunk_id": "e1", "text": "irrelevant"}],
    }
    case["generation_spec"]["target_mode"] = "extractive"
    ds = load_reliability_evaluation_dataset(_write_yaml(tmp_path, _base_dataset([case])))
    assert ds.cases[0].labels.expect_extractive_irrelevance_enforcement is True


def test_m11_and_m12_label_prereqs(tmp_path: Path):
    m11 = _base_case(
        answerable=True,
        expected_should_answer=True,
        expected_refused=False,
        expected_refusal_reason=None,
        expected_allowed_refusal_reasons=[],
        scenario_no_evidence=False,
        scenario_sufficient_relevant_evidence=True,
    )
    m11["scenario"] = {
        "type": "relevant_sufficient",
        "evidence_origin": "controlled",
        "evidence": [{"chunk_id": "e1", "text": "relevant"}],
    }
    ds = load_reliability_evaluation_dataset(_write_yaml(tmp_path, _base_dataset([m11])))
    assert ds.cases[0].labels.scenario_sufficient_relevant_evidence is True


def test_citation_support_labels_must_reference_evidence(tmp_path: Path):
    case = _base_case(
        answerable=True,
        expected_should_answer=True,
        expected_refused=False,
        expected_refusal_reason=None,
        expected_allowed_refusal_reasons=[],
        scenario_no_evidence=False,
        scenario_sufficient_relevant_evidence=True,
        citation_support_labels_available=True,
        expected_supporting_citation_ids=["missing"],
        gold_citations_complete=True,
    )
    case["scenario"] = {
        "type": "relevant_sufficient",
        "evidence_origin": "controlled",
        "evidence": [{"chunk_id": "e1", "text": "x"}],
    }
    with pytest.raises(ReliabilityDatasetValidationError, match="reference evidence chunk IDs"):
        load_reliability_evaluation_dataset(_write_yaml(tmp_path, _base_dataset([case])))


def test_hash_and_fingerprint_determinism(tmp_path: Path):
    data = _base_dataset()
    d1 = tmp_path / "d1"
    d2 = tmp_path / "d2"
    d1.mkdir()
    d2.mkdir()
    p1 = d1 / "ds.yaml"
    p2 = d2 / "ds.yaml"
    p1.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    p2.write_text(yaml.safe_dump(data, sort_keys=True), encoding="utf-8")

    ds1 = load_reliability_evaluation_dataset(p1)
    ds2 = load_reliability_evaluation_dataset(p2)
    fp1 = compute_dataset_content_fingerprint(ds1)
    fp2 = compute_dataset_content_fingerprint(ds2)
    assert fp1 == fp2

    h1 = compute_dataset_file_sha256(p1)
    h2 = compute_dataset_file_sha256(p2)
    assert h1["status"] == "ok" and h2["status"] == "ok"
    hashes = compute_dataset_hashes(ds1)
    assert hashes["content_fingerprint"] == fp1
    assert hashes["file_sha256"]["status"] == "ok"

    missing = compute_dataset_file_sha256(tmp_path / "nope.yaml")
    assert missing["file_sha256"] is None and missing["status"] == "unavailable"


def _ne_case(expected_refusal_reason=None, **overrides):
    labels = {
        "answerable": False,
        "expected_should_answer": False,
        "expected_refused": True,
        "expected_refusal_reason": expected_refusal_reason,
        "expected_allowed_refusal_reasons": ["no_evidence"],
        "scenario_no_evidence": True,
        "citation_support_labels_available": False,
    }
    labels.update(overrides)
    return _base_case(**labels)


def test_no_evidence_missing_expected_refusal_reason_rejected(tmp_path: Path):
    case = _ne_case(expected_refusal_reason=None)
    with pytest.raises(ReliabilityDatasetValidationError):
        load_reliability_evaluation_dataset(_write_yaml(tmp_path, _base_dataset([case])))


def test_no_evidence_incorrect_expected_refusal_reason_rejected(tmp_path: Path):
    case = _ne_case(expected_refusal_reason="insufficient_evidence")
    with pytest.raises(ReliabilityDatasetValidationError):
        load_reliability_evaluation_dataset(_write_yaml(tmp_path, _base_dataset([case])))


def test_no_evidence_valid_accepted(tmp_path: Path):
    case = _ne_case(expected_refusal_reason="no_evidence")
    ds = load_reliability_evaluation_dataset(_write_yaml(tmp_path, _base_dataset([case])))
    assert ds.cases[0].labels.expected_refusal_reason == "no_evidence"


def _m11_case(**overrides):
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
    labels.update(overrides)
    case = _base_case(**labels)
    case["scenario"] = {
        "type": "relevant_sufficient",
        "evidence_origin": "controlled",
        "evidence": [{"chunk_id": "e1", "text": "relevant"}],
    }
    return case


def test_m11_non_null_refusal_reason_rejected(tmp_path: Path):
    case = _m11_case(expected_refusal_reason="no_evidence", expected_allowed_refusal_reasons=["no_evidence"])
    with pytest.raises(ReliabilityDatasetValidationError):
        load_reliability_evaluation_dataset(_write_yaml(tmp_path, _base_dataset([case])))


def test_m11_non_empty_allowed_reasons_rejected(tmp_path: Path):
    case = _m11_case(expected_allowed_refusal_reasons=["no_evidence"])
    with pytest.raises(ReliabilityDatasetValidationError):
        load_reliability_evaluation_dataset(_write_yaml(tmp_path, _base_dataset([case])))


def test_m11_valid_accepted(tmp_path: Path):
    case = _m11_case()
    ds = load_reliability_evaluation_dataset(_write_yaml(tmp_path, _base_dataset([case])))
    assert ds.cases[0].labels.answerable is True


def test_m11_contradictory_answerability_rejected(tmp_path: Path):
    case = _m11_case(answerable=False)
    with pytest.raises(ReliabilityDatasetValidationError, match="answerable must be true when expected_refused is false"):
        load_reliability_evaluation_dataset(_write_yaml(tmp_path, _base_dataset([case])))


def _m12_case(**overrides):
    labels = {
        "answerable": False,
        "expected_should_answer": False,
        "expected_refused": True,
        "expected_refusal_reason": "no_evidence",
        "expected_allowed_refusal_reasons": ["no_evidence"],
        "scenario_no_evidence": True,
        "citation_support_labels_available": False,
    }
    labels.update(overrides)
    return _base_case(**labels)


def test_m12_empty_allowed_reasons_rejected(tmp_path: Path):
    case = _m12_case(expected_allowed_refusal_reasons=[])
    with pytest.raises(ReliabilityDatasetValidationError, match="expected_allowed_refusal_reasons must be non-empty"):
        load_reliability_evaluation_dataset(_write_yaml(tmp_path, _base_dataset([case])))


def test_m12_refusal_reason_outside_allowed_rejected(tmp_path: Path):
    case = _m12_case(expected_refusal_reason="insufficient_evidence", expected_allowed_refusal_reasons=["no_evidence"])
    with pytest.raises(ReliabilityDatasetValidationError, match="must be included in expected_allowed_refusal_reasons"):
        load_reliability_evaluation_dataset(_write_yaml(tmp_path, _base_dataset([case])))


def test_m12_valid_accepted(tmp_path: Path):
    case = _m12_case()
    ds = load_reliability_evaluation_dataset(_write_yaml(tmp_path, _base_dataset([case])))
    assert ds.cases[0].labels.expected_refused is True


def test_m12_contradictory_should_answer_rejected(tmp_path: Path):
    case = _m12_case(expected_should_answer=True)
    with pytest.raises(ReliabilityDatasetValidationError, match="expected_refused must equal"):
        load_reliability_evaluation_dataset(_write_yaml(tmp_path, _base_dataset([case])))


def test_m12_contradictory_refused_rejected(tmp_path: Path):
    case = _m12_case(expected_refused=False)
    with pytest.raises(ReliabilityDatasetValidationError, match="expected_refused must equal"):
        load_reliability_evaluation_dataset(_write_yaml(tmp_path, _base_dataset([case])))

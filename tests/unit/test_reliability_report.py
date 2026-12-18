"""Tests for reliability evaluation report (D2-B)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from measured_rag.evaluation.reliability_dataset import (
    ReliabilityCase,
    ReliabilityEvaluationDataset,
    ReliabilityGenerationSpec,
    ReliabilityLabels,
    ReliabilityScenario,
)
from measured_rag.evaluation.reliability_report import (
    REPORT_SCHEMA,
    build_report,
    write_csv_summary,
    write_json_report,
)
from measured_rag.evaluation.reliability_runner import run_reliability_evaluation


def _make_case(case_id, target_mode="extractive", provider=None, co=None):
    labels = {
        "answerable": False,
        "expected_should_answer": False,
        "expected_refused": True,
        "expected_refusal_reason": "no_evidence",
        "expected_allowed_refusal_reasons": ["no_evidence"],
        "scenario_no_evidence": True,
        "citation_support_labels_available": False,
    }
    return ReliabilityCase(
        id=case_id,
        question="Q?",
        scenario=ReliabilityScenario(type="no_evidence", evidence=[], evidence_origin="controlled"),
        generation_spec=ReliabilityGenerationSpec(target_mode=target_mode, provider=provider, controlled_output=co),
        labels=ReliabilityLabels(**labels),
    )


def _make_dataset(cases):
    return ReliabilityEvaluationDataset(
        schema="measured_rag.reliability_eval.v1",
        dataset_id="ds",
        version="v1",
        description="d",
        metadata={},
        defaults={},
        cases=cases,
    )


def test_report_schema_version():
    case = _make_case("c1", target_mode="extractive", co={"text": "ans", "refused": False, "mode": "extractive"})
    ds = _make_dataset([case])
    eval_result = run_reliability_evaluation(dataset=ds, store=None, top_k=5, execution_mode_override="controlled")
    report = build_report(
        run_id="test_run",
        timestamp_utc="2026-01-01T00:00:00Z",
        dataset=ds,
        dataset_hashes={"file_sha256": {"file_sha256": "abc", "status": "ok", "reason": None, "path": None}, "content_fingerprint": "fp123"},
        execution_mode_override="controlled",
        results=eval_result["results"],
        metric_results=eval_result["metric_results"],
        config_snapshot={"strategy": "dense", "top_k": 5},
        store=None,
    )
    assert report["report_schema"] == "measured_rag.reliability_eval_report.v1"
    assert "metrics" in report
    assert "M1" in report["metrics"]
    assert "no_composite_score" in report["limitations"]


def test_report_json_serialization():
    case = _make_case("c1", target_mode="extractive", co={"text": "ans", "refused": False, "mode": "extractive"})
    ds = _make_dataset([case])
    eval_result = run_reliability_evaluation(dataset=ds, store=None, top_k=5, execution_mode_override="controlled")
    report = build_report(
        run_id="test_run",
        timestamp_utc="2026-01-01T00:00:00Z",
        dataset=ds,
        dataset_hashes={"file_sha256": {"file_sha256": "abc", "status": "ok", "reason": None, "path": None}, "content_fingerprint": "fp123"},
        execution_mode_override="controlled",
        results=eval_result["results"],
        metric_results=eval_result["metric_results"],
        config_snapshot={"strategy": "dense", "top_k": 5},
        store=None,
    )
    d = tempfile.mkdtemp()
    path = Path(d) / "report.json"
    write_json_report(report, path)
    assert path.exists()
    loaded = json.loads(path.read_text())
    assert loaded["report_schema"] == REPORT_SCHEMA


def test_report_deterministic():
    case = _make_case("c1", target_mode="extractive", co={"text": "ans", "refused": False, "mode": "extractive"})
    ds = _make_dataset([case])
    r1 = run_reliability_evaluation(dataset=ds, store=None, top_k=5, execution_mode_override="controlled")
    r2 = run_reliability_evaluation(dataset=ds, store=None, top_k=5, execution_mode_override="controlled")
    report1 = build_report(run_id="r", timestamp_utc="t", dataset=ds, dataset_hashes={"file_sha256": {"file_sha256": "abc", "status": "ok", "reason": None, "path": None}, "content_fingerprint": "fp"}, execution_mode_override="controlled", results=r1["results"], metric_results=r1["metric_results"], config_snapshot={}, store=None)
    report2 = build_report(run_id="r", timestamp_utc="t", dataset=ds, dataset_hashes={"file_sha256": {"file_sha256": "abc", "status": "ok", "reason": None, "path": None}, "content_fingerprint": "fp"}, execution_mode_override="controlled", results=r2["results"], metric_results=r2["metric_results"], config_snapshot={}, store=None)
    # Exclude timing-dependent measurements from determinism comparison
    for rep in (report1, report2):
        for pc in rep.get("per_case", []):
            pc.pop("measurements", None)
    assert json.dumps(report1, sort_keys=True) == json.dumps(report2, sort_keys=True)


def test_report_no_composite_score():
    case = _make_case("c1", target_mode="extractive", co={"text": "ans", "refused": False, "mode": "extractive"})
    ds = _make_dataset([case])
    eval_result = run_reliability_evaluation(dataset=ds, store=None, top_k=5, execution_mode_override="controlled")
    report = build_report(run_id="r", timestamp_utc="t", dataset=ds, dataset_hashes={"file_sha256": {"file_sha256": "abc", "status": "ok", "reason": None, "path": None}, "content_fingerprint": "fp"}, execution_mode_override="controlled", results=eval_result["results"], metric_results=eval_result["metric_results"], config_snapshot={}, store=None)
    assert "composite" not in str(report).lower() or "no_composite_score" in str(report)


def test_report_snapshot_no_index_fingerprint():
    case = _make_case("c1", target_mode="extractive", co={"text": "ans", "refused": False, "mode": "extractive"})
    ds = _make_dataset([case])
    eval_result = run_reliability_evaluation(dataset=ds, store=None, top_k=5, execution_mode_override="controlled")
    report = build_report(run_id="r", timestamp_utc="t", dataset=ds, dataset_hashes={"file_sha256": {"file_sha256": "abc", "status": "ok", "reason": None, "path": None}, "content_fingerprint": "fp"}, execution_mode_override="controlled", results=eval_result["results"], metric_results=eval_result["metric_results"], config_snapshot={}, store=None)
    assert report["index"] is None


def test_csv_summary():
    case = _make_case("c1", target_mode="extractive", co={"text": "ans", "refused": False, "mode": "extractive"})
    ds = _make_dataset([case])
    eval_result = run_reliability_evaluation(dataset=ds, store=None, top_k=5, execution_mode_override="controlled")
    d = tempfile.mkdtemp()
    path = Path(d) / "summary.csv"
    write_csv_summary(eval_result["metric_results"], path)
    assert path.exists()
    content = path.read_text()
    assert "metric_id" in content
    assert "M1" in content


def test_report_heuristic_labels():
    case = _make_case("c1", target_mode="extractive", co={"text": "ans", "refused": False, "mode": "extractive"})
    ds = _make_dataset([case])
    eval_result = run_reliability_evaluation(dataset=ds, store=None, top_k=5, execution_mode_override="controlled")
    report = build_report(run_id="r", timestamp_utc="t", dataset=ds, dataset_hashes={"file_sha256": {"file_sha256": "abc", "status": "ok", "reason": None, "path": None}, "content_fingerprint": "fp"}, execution_mode_override="controlled", results=eval_result["results"], metric_results=eval_result["metric_results"], config_snapshot={}, store=None)
    assert "heuristic" in str(report["limitations"]).lower()

def test_report_snapshot_provenance_fields():
    case = _make_case("c1", target_mode="extractive", co={"text": "ans", "refused": False, "mode": "extractive"})
    ds = _make_dataset([case])
    eval_result = run_reliability_evaluation(dataset=ds, store=None, top_k=5, execution_mode_override="controlled")
    snap = {
        "snapshot_id": "snap-1",
        "snapshot_file_sha256": "f" * 64,
        "index_content_fingerprint": "e" * 64,
        "snapshot_created_at_utc": "2026-01-02T00:00:00Z",
    }
    report = build_report(
        run_id="test_run",
        timestamp_utc="2026-01-01T00:00:00Z",
        dataset=ds,
        dataset_hashes={"file_sha256": {"file_sha256": "abc", "status": "ok", "reason": None, "path": None}, "content_fingerprint": "fp123"},
        execution_mode_override="controlled",
        results=eval_result["results"],
        metric_results=eval_result["metric_results"],
        config_snapshot={"strategy": "dense", "top_k": 5},
        store=None,
        index_snapshot=snap,
    )
    idx = report["index"]
    assert idx["snapshot_id"] == "snap-1"
    assert idx["snapshot_file_sha256"] == "f" * 64
    assert idx["index_content_fingerprint"] == "e" * 64
    assert idx["snapshot_created_at_utc"] == "2026-01-02T00:00:00Z"


def test_report_no_snapshot_preserves_behavior():
    case = _make_case("c1", target_mode="extractive", co={"text": "ans", "refused": False, "mode": "extractive"})
    ds = _make_dataset([case])
    eval_result = run_reliability_evaluation(dataset=ds, store=None, top_k=5, execution_mode_override="controlled")
    report = build_report(
        run_id="test_run",
        timestamp_utc="2026-01-01T00:00:00Z",
        dataset=ds,
        dataset_hashes={"file_sha256": {"file_sha256": "abc", "status": "ok", "reason": None, "path": None}, "content_fingerprint": "fp123"},
        execution_mode_override="controlled",
        results=eval_result["results"],
        metric_results=eval_result["metric_results"],
        config_snapshot={"strategy": "dense", "top_k": 5},
        store=None,
    )
    assert report["index"] is None
    assert "snapshot_id" not in (report["index"] or {})

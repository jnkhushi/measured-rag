"""Reliability evaluation report serialization (D2-B)."""

from __future__ import annotations

import csv
import json
import platform
import sys
from pathlib import Path
from typing import Any

REPORT_SCHEMA = "measured_rag.reliability_eval_report.v1"


def _ensure_dir(path: Path) -> None:
    from measured_rag.deployment import ensure_writable

    ensure_writable("writing reliability reports")
    path.mkdir(parents=True, exist_ok=True)


def write_json_report(report: dict[str, Any], path: str | Path) -> Path:
    path = Path(path)
    _ensure_dir(path.parent)
    path.write_text(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def write_csv_summary(metric_results: dict[str, Any], path: str | Path) -> Path:
    path = Path(path)
    _ensure_dir(path.parent)
    rows: list[dict[str, Any]] = []
    for mid, mr in metric_results.items():
        if hasattr(mr, "to_dict"):
            d = mr.to_dict()
        elif isinstance(mr, dict):
            d = mr
        else:
            d = {}
        # M8/M9 have nested sub-metrics
        if "m8a" in d or "m9a" in d:
            for sub in ("m8a", "m8b", "m8c", "m9a", "m9b", "m9c"):
                if sub in d and isinstance(d[sub], dict):
                    sd = d[sub]
                    rows.append({
                        "metric_id": mid,
                        "submetric": sub,
                        "n_applicable": sd.get("n_applicable"),
                        "n_excluded": None,
                        "numerator": sd.get("numerator", sd.get("case_rate_numerator", sd.get("micro_recall_numerator"))),
                        "denominator": sd.get("denominator", sd.get("case_rate_denominator", sd.get("micro_recall_denominator"))),
                        "rate": sd.get("rate", sd.get("case_rate", sd.get("micro_rate", sd.get("micro_recall")))),
                    })
        else:
            rows.append({
                "metric_id": mid,
                "submetric": mid,
                "n_applicable": d.get("n_applicable"),
                "n_excluded": d.get("n_excluded"),
                "numerator": d.get("numerator"),
                "denominator": d.get("denominator"),
                "rate": d.get("rate"),
            })
    fieldnames = ["metric_id", "submetric", "n_applicable", "n_excluded", "numerator", "denominator", "rate"]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def build_report(
    *,
    run_id: str,
    timestamp_utc: str,
    dataset: Any,
    dataset_hashes: dict[str, Any],
    execution_mode_override: str,
    results: list[dict[str, Any]],
    metric_results: dict[str, Any],
    config_snapshot: dict[str, Any],
    store: Any = None,
    repo_root: Any = None,
    index_snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    dataset_file_hash = dataset_hashes.get("file_sha256") or {}
    if not isinstance(dataset_file_hash, dict):
        dataset_file_hash = {"file_sha256": dataset_file_hash, "status": "ok", "reason": None, "path": None}

    index_info = None
    if store is not None or index_snapshot is not None:
        index_info = {}
        if store is not None:
            index_info.update({
                "path": str(getattr(store, "path", None)),
                "embedding_model_id": getattr(store, "embedding_model_id", None),
                "embedding_dimension": getattr(store, "embedding_dimension", None),
                "chunk_count": getattr(store, "count_chunks", lambda: None)() if hasattr(store, "count_chunks") else None,
            })
        if index_snapshot is not None:
            index_info["snapshot_id"] = index_snapshot.get("snapshot_id")
            index_info["snapshot_file_sha256"] = index_snapshot.get("snapshot_file_sha256")
            index_info["index_content_fingerprint"] = index_snapshot.get("index_content_fingerprint")
            index_info["snapshot_created_at_utc"] = index_snapshot.get("snapshot_created_at_utc")

    per_case = []
    for r in results:
        per_case.append({
            "case_id": r["case_id"],
            "question": r.get("question"),
            "execution_mode": r["execution_mode"],
            "evidence": r["evidence"],
            "decision": r["decision"],
            "measurements": r["measurements"],
        })

    metrics_out = {}
    for mid, mr in metric_results.items():
        if hasattr(mr, "to_dict"):
            metrics_out[mid] = mr.to_dict()
        elif isinstance(mr, dict):
            metrics_out[mid] = mr
        else:
            metrics_out[mid] = {}

    exclusions: dict[str, Any] = {}
    for mid, mr in metric_results.items():
        d = mr.to_dict() if hasattr(mr, "to_dict") else (mr if isinstance(mr, dict) else {})
        exclusions[mid] = d.get("exclusion_reasons", {})

    report = {
        "report_schema": REPORT_SCHEMA,
        "run_id": run_id,
        "timestamp_utc": timestamp_utc,
        "dataset": {
            "schema": getattr(dataset, "schema", None),
            "dataset_id": getattr(dataset, "dataset_id", None),
            "version": getattr(dataset, "version", None),
            "description": getattr(dataset, "description", None),
            "case_count": len(getattr(dataset, "cases", [])),
            "source_path": getattr(dataset, "source_path", None),
            "file_sha256": dataset_file_hash,
            "content_fingerprint": dataset_hashes.get("content_fingerprint"),
        },
        "execution": {
            "execution_mode_override": execution_mode_override,
            "strategy": config_snapshot.get("strategy"),
            "top_k": config_snapshot.get("top_k"),
            "generator_provider": config_snapshot.get("generator_provider"),
        },
        "index": index_info,
        "config": dict(config_snapshot or {}),
        "per_case": per_case,
        "metrics": metrics_out,
        "exclusions": exclusions,
        "limitations": {
            "heuristic_diagnostics": "M2a and M10a are heuristic diagnostics, not semantic verification.",
            "no_composite_score": "No composite reliability score is computed.",
            "mode_resolution": "Policy mode is derived from generator output, not forced by target_mode.",
        },
        "reproducibility": {
            "python_version": sys.version,
            "platform": platform.platform(),
        },
    }
    return report

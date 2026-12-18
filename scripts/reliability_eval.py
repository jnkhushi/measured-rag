#!/usr/bin/env python3
"""Run reliability evaluation against a reliability evaluation dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import yaml  # noqa: E402

from measured_rag.evaluation.reliability_dataset import (  # noqa: E402
    ReliabilityDatasetValidationError,
    compute_dataset_hashes,
    load_reliability_evaluation_dataset,
)
from measured_rag.evaluation.reliability_report import (  # noqa: E402
    build_report,
    write_csv_summary,
    write_json_report,
)
from measured_rag.evaluation.reliability_runner import run_reliability_evaluation  # noqa: E402
from measured_rag.indexing.local_store import LocalVectorStore, LocalVectorStoreError  # noqa: E402


def _load_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"config must be a mapping: {path}")
    return data


def _resolve(path_str: str, base: Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (base / p)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measured RAG reliability evaluation runner")
    parser.add_argument("--config", default="configs/eval/default_eval.yaml", help="Path to eval config YAML")
    parser.add_argument("--dataset", default=None, help="Override dataset path")
    parser.add_argument("--index", default=None, help="Override local index path")
    parser.add_argument("--output-dir", default=None, help="Override output directory")
    parser.add_argument("--execution-mode", default="auto", help="Execution mode: auto/controlled/retrieved_snapshot/live_retrieval")
    parser.add_argument("--strategy", default="dense", help="Retrieval strategy for live_retrieval")
    parser.add_argument("--top-k", type=int, default=5, help="Top-k for live retrieval")
    parser.add_argument("--csv", action="store_true", help="Write CSV summary")
    args = parser.parse_args(argv)

    cfg_path = _resolve(args.config, REPO_ROOT)
    if not cfg_path.exists():
        print(f"ERROR: config not found: {cfg_path}", file=sys.stderr)
        return 2
    cfg = _load_yaml(cfg_path)

    dataset_path = _resolve(args.dataset or cfg.get("reliability", {}).get("dataset", cfg.get("dataset", {}).get("path", "")), REPO_ROOT)
    if args.index:
        index_path = _resolve(args.index, REPO_ROOT)
    elif cfg.get("index", {}).get("path"):
        index_path = _resolve(cfg["index"]["path"], REPO_ROOT)
    else:
        index_path = None
    output_dir = _resolve(args.output_dir or cfg.get("reliability", {}).get("output_dir", cfg.get("reporting", {}).get("output_dir", "data/eval/runs")), REPO_ROOT)

    if not dataset_path or not dataset_path.exists():
        print(f"ERROR: dataset not found: {dataset_path}", file=sys.stderr)
        return 2

    try:
        dataset = load_reliability_evaluation_dataset(dataset_path)
    except (ReliabilityDatasetValidationError, OSError, ValueError) as exc:
        print(f"ERROR: failed to load dataset: {exc}", file=sys.stderr)
        return 2

    execution_mode_override = args.execution_mode or cfg.get("reliability", {}).get("execution_mode", "auto")

    # Determine if index needed
    from measured_rag.evaluation.reliability_runner import _resolve_mode

    needs_index = any(_resolve_mode(c, execution_mode_override) == "live_retrieval" for c in dataset.cases)
    store = None
    embedder = None
    if needs_index:
        if index_path is None or not index_path.exists():
            print(f"ERROR: index required for live_retrieval but not found: {index_path}", file=sys.stderr)
            return 3
        try:
            store = LocalVectorStore(index_path)
        except LocalVectorStoreError as exc:
            print(f"ERROR: existing index is missing or incompatible: {exc}", file=sys.stderr)
            return 3
        from measured_rag.pipeline.local import resolve_query_embedder

        embedder = resolve_query_embedder(store, None)

    try:
        eval_result = run_reliability_evaluation(
            dataset=dataset,
            store=store,
            embedder=embedder,
            generator=None,
            top_k=args.top_k,
            execution_mode_override=execution_mode_override,
        )
    except (ValueError, ReliabilityDatasetValidationError) as exc:
        print(f"ERROR: reliability evaluation failed: {exc}", file=sys.stderr)
        return 4

    from datetime import UTC, datetime

    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    timestamp_utc = datetime.now(UTC).isoformat()
    dataset_hashes = compute_dataset_hashes(dataset)

    config_snapshot = {
        "config_path": str(cfg_path),
        "dataset_path": str(dataset_path),
        "index_path": str(index_path) if index_path else None,
        "execution_mode": execution_mode_override,
        "strategy": args.strategy,
        "top_k": args.top_k,
        "generator_provider": None,
    }

    report = build_report(
        run_id=run_id,
        timestamp_utc=timestamp_utc,
        dataset=dataset,
        dataset_hashes=dataset_hashes,
        execution_mode_override=execution_mode_override,
        results=eval_result["results"],
        metric_results=eval_result["metric_results"],
        config_snapshot=config_snapshot,
        store=store,
    )

    json_path = output_dir / f"{run_id}_reliability.json"
    report["artifacts"] = {"json": str(json_path)}
    write_json_report(report, json_path)

    if args.csv:
        csv_path = output_dir / f"{run_id}_reliability_summary.csv"
        write_csv_summary(eval_result["metric_results"], csv_path)
        report["artifacts"]["csv_summary"] = str(csv_path)

    print(f"Reliability evaluation complete: {run_id}")
    print(f"JSON: {json_path}")
    if args.csv:
        print(f"CSV:  {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Run retrieval benchmarks (dense, bm25, hybrid_rrf) against an evaluation dataset.

Reads config/eval YAML, validates dataset labels against the actual local index,
executes per-question retrieval for each strategy, and writes reproducible JSON
and CSV reports. Does not fabricate results.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import yaml

# allow running as script from repo root
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from measured_rag.embeddings.hashing import HashingEmbedder  # noqa: E402
from measured_rag.evaluation.benchmark import StrategySpec, run_benchmark  # noqa: E402
from measured_rag.evaluation.dataset import (  # noqa: E402
    DatasetValidationError,
    load_evaluation_dataset,
)
from measured_rag.indexing.local_store import (  # noqa: E402
    LocalVectorStore,
    LocalVectorStoreError,
)


def _load_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"config must be a mapping: {path}")
    return data


def _resolve(path_str: str, base: Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (base / p)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measured RAG retrieval benchmark runner")
    parser.add_argument("--config", default="configs/eval/default_eval.yaml", help="Path to eval config YAML")
    parser.add_argument("--dataset", default=None, help="Override dataset path")
    parser.add_argument("--index", default=None, help="Override local index path")
    parser.add_argument("--output-dir", default=None, help="Override output directory")
    args = parser.parse_args(argv)

    cfg_path = _resolve(args.config, REPO_ROOT)
    if not cfg_path.exists():
        print(f"ERROR: config not found: {cfg_path}", file=sys.stderr)
        return 2
    cfg = _load_yaml(cfg_path)

    dataset_path = _resolve(args.dataset or cfg.get("dataset", {}).get("path", "data/eval/datasets/starter_dataset.yaml"), REPO_ROOT)
    index_path = _resolve(args.index or cfg.get("index", {}).get("path", ""), REPO_ROOT) if (args.index or cfg.get("index", {}).get("path")) else None
    output_dir = _resolve(args.output_dir or cfg.get("reporting", {}).get("output_dir", "data/eval/runs"), REPO_ROOT)

    if index_path is None or str(index_path) == "":
        print("ERROR: index path must be provided in config (index.path) or --index", file=sys.stderr)
        return 2
    if not index_path.exists():
        print(f"ERROR: existing index is missing or incompatible (not found): {index_path}", file=sys.stderr)
        return 3
    if not dataset_path.exists():
        print(f"ERROR: dataset not found: {dataset_path}", file=sys.stderr)
        return 2

    try:
        store = LocalVectorStore(index_path)
    except LocalVectorStoreError as exc:
        print(f"ERROR: existing index is missing or incompatible: {exc}", file=sys.stderr)
        return 3

    try:
        dataset = load_evaluation_dataset(dataset_path)
    except (DatasetValidationError, OSError, ValueError) as exc:
        print(f"ERROR: failed to load dataset: {exc}", file=sys.stderr)
        return 2

    k_values = cfg.get("retrieval", {}).get("k_values") or [1, 3, 5]
    k_values = [int(k) for k in k_values]

    strat_cfgs = cfg.get("strategies") or [
        {"name": "dense_vector"},
        {"name": "bm25"},
        {"name": "hybrid_rrf", "params": {"rrf_k": 60}},
    ]
    strategies = [StrategySpec(name=s.get("name"), params=s.get("params") or {}) for s in strat_cfgs]

    # Dense retriever needs an embedder matching the index dimension/model.
    embedder = None
    strategy_names = {s.name for s in strategies}
    if "dense_vector" in strategy_names or "dense" in strategy_names or "hybrid_rrf" in strategy_names or "hybrid" in strategy_names:
        dim = store.embedding_dimension or 384
        embedder = HashingEmbedder(dimension=dim)

    config_snapshot = {
        "config_path": str(cfg_path),
        "dataset_path": str(dataset_path),
        "index_path": str(index_path),
        "strategies": strat_cfgs,
        "k_values": k_values,
    }

    try:
        report = run_benchmark(
            dataset=dataset,
            store=store,
            strategies=strategies,
            k_values=k_values,
            output_dir=output_dir,
            embedder=embedder,
            experiment_id=cfg.get("experiment_id"),
            config_snapshot=config_snapshot,
            repo_root=REPO_ROOT,
        )
    except (DatasetValidationError, LocalVectorStoreError, ValueError) as exc:
        print(f"ERROR: benchmark failed: {exc}", file=sys.stderr)
        return 4

    print(f"Benchmark complete: {report.get('run_id')}")
    print(f"JSON: {report['artifacts']['json']}")
    print(f"CSV:  {report['artifacts']['csv_summary']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

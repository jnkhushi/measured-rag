"""Benchmark runner for retrieval strategy comparison."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import re
import statistics
import subprocess
import sys
import time
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

from measured_rag.indexing.local_store import LocalVectorStore
from measured_rag.retrieval.bm25 import BM25Retriever
from measured_rag.retrieval.hybrid import HybridRetriever
from measured_rag.retrieval.vector import DenseVectorRetriever

from .dataset import EvaluationDataset, compute_dataset_hashes, validate_dataset_against_store
from .metrics import mean_reciprocal_rank, ndcg_at_k, precision_at_k, recall_at_k


def _is_finite_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


@dataclass
class StrategySpec:
    name: str
    params: dict[str, Any]


def _percentile(values: Sequence[float], p: float) -> float | None:
    if not values:
        return None
    if p <= 0:
        return float(min(values))
    if p >= 100:
        return float(max(values))
    vals = sorted(float(v) for v in values)
    k = (len(vals) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return vals[int(k)]
    return vals[f] + (vals[c] - vals[f]) * (k - f)


def _mean(values: Sequence[float | None]) -> float | None:
    nums = [float(v) for v in values if v is not None and _is_finite_number(v)]
    if not nums:
        return None
    return float(statistics.fmean(nums))


def build_retrievers(
    store: LocalVectorStore,
    strategies: Sequence[StrategySpec],
    *,
    embedder: Any | None = None,
) -> dict[str, Any]:
    built: dict[str, Any] = {}
    for spec in strategies:
        name = spec.name
        if name in ("dense", "dense_vector"):
            if embedder is None:
                raise ValueError("dense_vector strategy requires an embedder")
            built[name] = DenseVectorRetriever(embedder=embedder, store=store, strategy_name="dense_vector")
        elif name == "bm25":
            params = dict(spec.params or {})
            built[name] = BM25Retriever.from_store(store, **params)
        elif name in ("hybrid_rrf", "hybrid"):
            params = dict(spec.params or {})
            dense = built.get("dense_vector") or built.get("dense")
            if dense is None:
                # allow specifying dense params is not necessary; require dense present for hybrid in this runner
                if embedder is None:
                    raise ValueError("hybrid_rrf requires dense_vector (embedder needed)")
                dense = DenseVectorRetriever(embedder=embedder, store=store, strategy_name="dense_vector")
                built["dense_vector"] = dense
            sparse = built.get("bm25")
            if sparse is None:
                sparse = BM25Retriever.from_store(store)
                built["bm25"] = sparse
            built[name] = HybridRetriever(dense=dense, sparse=sparse, **params)
        else:
            raise ValueError(f"unsupported strategy: {name}")
    return built


def _resolve_store(retriever: Any, fallback: LocalVectorStore | None = None) -> LocalVectorStore | None:
    if fallback is not None:
        return fallback
    store = getattr(retriever, "store", None)
    if store is not None:
        return store
    dense = getattr(retriever, "dense", None)
    if dense is not None and getattr(dense, "store", None) is not None:
        return dense.store
    return getattr(retriever, "_store", None)


def evaluate_retriever(
    retriever: Any,
    dataset: EvaluationDataset,
    *,
    strategy_name: str,
    k_values: Sequence[int],
    strategy_config: Mapping[str, Any] | None = None,
    store: LocalVectorStore | None = None,
) -> dict[str, Any]:
    """Evaluate a single retriever on a dataset.

    Retrieval metrics are computed ONLY over answerable questions.
    Unanswerable questions are recorded separately (no retrieval metrics scored).
    """
    resolved_store = _resolve_store(retriever, fallback=store)
    if resolved_store is not None:
        validate_dataset_against_store(dataset, resolved_store)

    per_question: list[dict[str, Any]] = []
    latencies_answerable: list[float] = []

    for q in dataset.questions:
        t0 = time.perf_counter()
        # request up to max K to support all cutoffs; keep deterministic
        max_k = max(k_values) if k_values else 5
        results = retriever.retrieve(q.question, top_k=max_k)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        ranked_ids = [r.chunk_id for r in results]

        rec: dict[str, Any] = {
            "question_id": q.id,
            "question": q.question,
            "answerable": q.answerable,
            "retrieved_chunk_ids": ranked_ids,
            "retrieved_count": len(ranked_ids),
            "latency_ms": latency_ms,
        }

        if q.answerable:
            metrics_by_k: dict[str, dict[str, float | None]] = {}
            for k in k_values:
                metrics_by_k[str(k)] = {
                    "recall_at_k": recall_at_k(ranked_ids, q.relevant_chunk_ids, k),
                    "precision_at_k": precision_at_k(ranked_ids, q.relevant_chunk_ids, k),
                    "mrr": mean_reciprocal_rank(ranked_ids, q.relevant_chunk_ids, k),
                    "ndcg_at_k": ndcg_at_k(ranked_ids, q.relevant_chunk_ids, k),
                }
            rec["retrieval_metrics"] = metrics_by_k
            rec["relevant_chunk_ids"] = list(q.relevant_chunk_ids)
            latencies_answerable.append(latency_ms)
        else:
            rec["unanswerable_evaluation"] = {
                "expected_refusal": bool(q.expected_refusal) if q.expected_refusal is not None else True,
                "retrieval_scored": False,
                "note": "excluded from retrieval metrics; refusal behavior evaluated separately",
            }
            rec["relevant_chunk_ids"] = []

        per_question.append(rec)

    # aggregate ONLY answerable
    aggregates: dict[str, Any] = {"by_k": {}, "latency_ms": {}}
    ans = [r for r in per_question if r.get("answerable")]
    for k in k_values:
        kkey = str(k)
        recalls = [r["retrieval_metrics"][kkey]["recall_at_k"] for r in ans]
        precisions = [r["retrieval_metrics"][kkey]["precision_at_k"] for r in ans]
        mrrs = [r["retrieval_metrics"][kkey]["mrr"] for r in ans]
        ndcgs = [r["retrieval_metrics"][kkey]["ndcg_at_k"] for r in ans]
        aggregates["by_k"][kkey] = {
            "recall_at_k_mean": _mean(recalls),
            "precision_at_k_mean": _mean(precisions),
            "mrr_mean": _mean(mrrs),
            "ndcg_at_k_mean": _mean(ndcgs),
            "n_questions": len(ans),
        }

    lat = latencies_answerable
    aggregates["latency_ms"] = {
        "count": len(lat),
        "mean": float(statistics.fmean(lat)) if lat else None,
        "median": float(statistics.median(lat)) if lat else None,
        "p95": _percentile(lat, 95),
        "min": float(min(lat)) if lat else None,
        "max": float(max(lat)) if lat else None,
    }

    return {
        "strategy": strategy_name,
        "strategy_config": dict(strategy_config or {}),
        "question_count": len(dataset.questions),
        "answerable_count": len(dataset.answerable_questions),
        "unanswerable_count": len(dataset.unanswerable_questions),
        "k_values": list(k_values),
        "aggregate": aggregates,
        "per_question": per_question,
    }


def _ensure_dir(path: Path) -> None:
    from measured_rag.deployment import ensure_writable

    ensure_writable("writing benchmark reports")
    path.mkdir(parents=True, exist_ok=True)


def write_json_report(report: dict[str, Any], path: str | Path) -> Path:
    path = Path(path)
    _ensure_dir(path.parent)
    path.write_text(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def write_csv_summary(report: dict[str, Any], path: str | Path) -> Path:
    path = Path(path)
    _ensure_dir(path.parent)
    rows: list[dict[str, Any]] = []
    for strat in report.get("strategies", []):
        name = strat.get("strategy")
        agg = strat.get("aggregate", {})
        by_k = agg.get("by_k", {})
        lat = agg.get("latency_ms", {})
        for k, vals in sorted(by_k.items(), key=lambda x: int(x[0])):
            rows.append(
                {
                    "strategy": name,
                    "k": int(k),
                    "answerable_questions": strat.get("answerable_count"),
                    "unanswerable_questions": strat.get("unanswerable_count"),
                    "recall_at_k_mean": vals.get("recall_at_k_mean"),
                    "precision_at_k_mean": vals.get("precision_at_k_mean"),
                    "mrr_mean": vals.get("mrr_mean"),
                    "ndcg_at_k_mean": vals.get("ndcg_at_k_mean"),
                    "latency_ms_mean": lat.get("mean"),
                    "latency_ms_median": lat.get("median"),
                    "latency_ms_p95": lat.get("p95"),
                }
            )
    fieldnames = [
        "strategy", "k", "answerable_questions", "unanswerable_questions",
        "recall_at_k_mean", "precision_at_k_mean", "mrr_mean", "ndcg_at_k_mean",
        "latency_ms_mean", "latency_ms_median", "latency_ms_p95",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


_CODE_FINGERPRINT_FILES: tuple[str, ...] = tuple(
    sorted(
        [
            "configs/eval/default_eval.yaml",
            "pyproject.toml",
            "scripts/benchmark.py",
            "src/measured_rag/embeddings/hashing.py",
            "src/measured_rag/evaluation/__init__.py",
            "src/measured_rag/evaluation/benchmark.py",
            "src/measured_rag/evaluation/dataset.py",
            "src/measured_rag/evaluation/metrics.py",
            "src/measured_rag/indexing/__init__.py",
            "src/measured_rag/indexing/local_store.py",
            "src/measured_rag/retrieval/__init__.py",
            "src/measured_rag/retrieval/base.py",
            "src/measured_rag/retrieval/bm25.py",
            "src/measured_rag/retrieval/hybrid.py",
            "src/measured_rag/retrieval/vector.py",
        ]
    )
)
_CODE_FINGERPRINT_CANONICALIZATION = (
    "posix-relative-sorted-paths; per-file record = UTF-8(path_posix) + \\0 + "
    "UTF-8(decimal_byte_length) + \\0 + raw_file_bytes; SHA-256 over concatenated records in order"
)


def _detect_repo_root(repo_root: str | Path | None) -> Path | None:
    if repo_root is not None:
        try:
            return Path(repo_root).resolve()
        except OSError:
            return Path(repo_root)
    try:
        start = Path(__file__).resolve()
    except OSError:
        return None
    for parent in (start, *start.parents):
        if (parent / "pyproject.toml").is_file():
            return parent
    return None


def _collect_python_metadata() -> dict[str, Any]:
    try:
        vi = sys.version_info
        version_info = [vi.major, vi.minor, vi.micro, vi.releaselevel, vi.serial]
        return {
            "version": sys.version,
            "version_info": version_info,
            "implementation": platform.python_implementation(),
            "status": "ok",
            "reason": None,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "version": None,
            "version_info": None,
            "implementation": None,
            "status": "unavailable",
            "reason": f"python metadata unavailable: {exc.__class__.__name__}: {exc}",
        }


def _normalize_distribution_name(spec: str) -> str | None:
    # Extract base distribution name from a PEP 508/requirement-like specifier.
    # Examples: "pydantic>=2.7", "psycopg[binary]>=3.2", "streamlit", "uvicorn[standard]".
    if not isinstance(spec, str):
        return None
    name = spec.strip()
    if not name:
        return None
    match = re.match(r"^([A-Za-z0-9_.-]+)", name)
    if not match:
        return None
    return match.group(1)


def _package_entry(specifier: str) -> dict[str, Any]:
    name = _normalize_distribution_name(specifier)
    if not name:
        return {
            "specifier": specifier,
            "version": None,
            "status": "unavailable",
            "reason": "unable to determine distribution name from specifier",
        }
    try:
        version = importlib_metadata.version(name)
        return {"specifier": specifier, "version": version, "status": "ok", "reason": None}
    except importlib_metadata.PackageNotFoundError:
        return {
            "specifier": specifier,
            "version": None,
            "status": "unavailable",
            "reason": f"package not installed: {name}",
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "specifier": specifier,
            "version": None,
            "status": "unavailable",
            "reason": f"package version unavailable: {name}: {exc.__class__.__name__}: {exc}",
        }


def _collect_package_metadata(repo_root: Path | None) -> dict[str, Any]:
    if repo_root is None:
        return {
            "status": "unavailable",
            "reason": "repository root unavailable; cannot read pyproject.toml",
            "required": {},
            "optional": {},
        }
    pyproject_path = repo_root / "pyproject.toml"
    try:
        raw = pyproject_path.read_bytes()
        data = tomllib.loads(raw.decode("utf-8"))
    except OSError as exc:
        return {
            "status": "unavailable",
            "reason": f"unable to read pyproject.toml: {exc.__class__.__name__}: {exc}",
            "required": {},
            "optional": {},
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "unavailable",
            "reason": f"unable to parse pyproject.toml: {exc.__class__.__name__}: {exc}",
            "required": {},
            "optional": {},
        }

    project = data.get("project") if isinstance(data, dict) else None
    if not isinstance(project, dict):
        return {
            "status": "unavailable",
            "reason": "pyproject.toml missing [project] table",
            "required": {},
            "optional": {},
        }

    required_specs = project.get("dependencies") or []
    if not isinstance(required_specs, list):
        required_specs = []
    required: dict[str, dict[str, Any]] = {}
    statuses: list[str] = []
    for spec in required_specs:
        if not isinstance(spec, str):
            spec_str = str(spec)
        else:
            spec_str = spec
        key = _normalize_distribution_name(spec_str) or spec_str
        entry = _package_entry(spec_str)
        required[key] = entry
        statuses.append(entry["status"])

    opt_specs = project.get("optional-dependencies") or {}
    if not isinstance(opt_specs, dict):
        opt_specs = {}
    optional: dict[str, dict[str, dict[str, Any]]] = {}
    for group in sorted(opt_specs.keys(), key=lambda x: str(x)):
        specs = opt_specs.get(group) or []
        if not isinstance(specs, list):
            specs = []
        group_entries: dict[str, dict[str, Any]] = {}
        for spec in specs:
            spec_str = spec if isinstance(spec, str) else str(spec)
            key = _normalize_distribution_name(spec_str) or spec_str
            entry = _package_entry(spec_str)
            group_entries[key] = entry
            statuses.append(entry["status"])
        optional[str(group)] = group_entries

    if not statuses:
        agg_status = "unavailable"
        reason = "no packages declared in pyproject.toml"
    elif all(s == "ok" for s in statuses):
        agg_status = "ok"
        reason = None
    elif any(s == "ok" for s in statuses):
        agg_status = "partial"
        reason = "one or more declared packages are unavailable"
    else:
        agg_status = "unavailable"
        reason = "declared packages are unavailable"
    return {"status": agg_status, "reason": reason, "required": required, "optional": optional}


def _collect_git_metadata(repo_root: Path | None) -> dict[str, Any]:
    if repo_root is None:
        return {
            "revision": None,
            "dirty": None,
            "status": "unavailable",
            "reason": "repository root unavailable",
        }
    base = {
        "revision": None,
        "dirty": None,
        "status": "unavailable",
        "reason": None,
    }
    try:
        rev_proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except FileNotFoundError:
        base["reason"] = "git executable not found"
        return base
    except subprocess.TimeoutExpired:
        base["reason"] = "git rev-parse timed out"
        return base
    except Exception as exc:  # noqa: BLE001
        base["reason"] = f"git revision unavailable: {exc.__class__.__name__}: {exc}"
        return base

    if rev_proc.returncode != 0:
        stderr = (rev_proc.stderr or "").strip()
        if "not a git repository" in stderr.lower():
            base["status"] = "not_a_repository"
            base["reason"] = stderr or "not a git repository"
        else:
            base["reason"] = stderr or f"git rev-parse failed with exit code {rev_proc.returncode}"
        return base

    revision = (rev_proc.stdout or "").strip() or None

    try:
        status_proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "revision": revision,
            "dirty": None,
            "status": "unavailable",
            "reason": "git status timed out",
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "revision": revision,
            "dirty": None,
            "status": "unavailable",
            "reason": f"git status unavailable: {exc.__class__.__name__}: {exc}",
        }

    if status_proc.returncode != 0:
        stderr = (status_proc.stderr or "").strip()
        return {
            "revision": revision,
            "dirty": None,
            "status": "unavailable",
            "reason": stderr or f"git status failed with exit code {status_proc.returncode}",
        }

    dirty = (status_proc.stdout or "").strip() != ""
    return {"revision": revision, "dirty": dirty, "status": "ok", "reason": None}


def _collect_code_fingerprint(repo_root: Path | None) -> dict[str, Any]:
    files = list(_CODE_FINGERPRINT_FILES)
    base: dict[str, Any] = {
        "algorithm": "sha256",
        "value": None,
        "canonicalization": _CODE_FINGERPRINT_CANONICALIZATION,
        "files": files,
        "status": "unavailable",
        "reason": None,
    }
    if repo_root is None:
        base["reason"] = "repository root unavailable"
        return base
    try:
        hasher = hashlib.sha256()
        for rel in files:
            # rel is POSIX-style relative path by definition
            path = repo_root / Path(rel)
            with path.open("rb") as f:
                content = f.read()
            hasher.update(rel.encode("utf-8"))
            hasher.update(b"\0")
            hasher.update(str(len(content)).encode("utf-8"))
            hasher.update(b"\0")
            hasher.update(content)
        base["value"] = hasher.hexdigest()
        base["status"] = "ok"
        base["reason"] = None
        return base
    except OSError as exc:
        base["value"] = None
        base["status"] = "unavailable"
        base["reason"] = f"unable to read fingerprint file: {exc.__class__.__name__}: {exc}"
        return base
    except Exception as exc:  # noqa: BLE001
        base["value"] = None
        base["status"] = "unavailable"
        base["reason"] = f"code fingerprint unavailable: {exc.__class__.__name__}: {exc}"
        return base


def _collect_reproducibility_metadata(repo_root: str | Path | None) -> dict[str, Any]:
    resolved_root = _detect_repo_root(repo_root)
    return {
        "schema_version": 1,
        "python": _collect_python_metadata(),
        "packages": _collect_package_metadata(resolved_root),
        "git": _collect_git_metadata(resolved_root),
        "code_fingerprint": _collect_code_fingerprint(resolved_root),
    }


def run_benchmark(
    *,
    dataset: EvaluationDataset,
    store: LocalVectorStore,
    strategies: Sequence[StrategySpec],
    k_values: Sequence[int],
    output_dir: str | Path,
    embedder: Any | None = None,
    experiment_id: str | None = None,
    config_snapshot: Mapping[str, Any] | None = None,
    run_label: str | None = None,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    from measured_rag.deployment import ensure_writable

    # A benchmark run always writes reports; refuse before doing any work.
    ensure_writable("running benchmarks")
    # validate dataset labels against actual index/chunks once
    validate_dataset_against_store(dataset, store)

    built = build_retrievers(store, strategies, embedder=embedder)

    results = []
    for spec in strategies:
        retriever = built.get(spec.name)
        if retriever is None:
            raise ValueError(f"failed to build strategy: {spec.name}")
        res = evaluate_retriever(
            retriever,
            dataset,
            strategy_name=spec.name,
            k_values=k_values,
            strategy_config=spec.params,
            store=store,
        )
        results.append(res)

    dataset_hashes = compute_dataset_hashes(dataset)
    dataset_file_hash = dataset_hashes.get("file_sha256") or {}
    dataset_source_path = dataset_file_hash.get("path")
    if dataset_source_path is None and dataset.source_path is not None:
        try:
            dataset_source_path = str(Path(dataset.source_path).resolve())
        except OSError:
            dataset_source_path = str(dataset.source_path)

    started = datetime.now(UTC).isoformat()
    report: dict[str, Any] = {
        "run_id": run_label or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"),
        "timestamp_utc": started,
        "experiment_id": experiment_id,
        "dataset": {
            "dataset_id": dataset.dataset_id,
            "version": dataset.version,
            "description": dataset.description,
            "question_count": len(dataset.questions),
            "answerable_count": len(dataset.answerable_questions),
            "unanswerable_count": len(dataset.unanswerable_questions),
            "metadata": dataset.metadata,
            "source_path": dataset_source_path,
            "file_sha256": dataset_file_hash,
            "content_fingerprint": dataset_hashes.get("content_fingerprint"),
        },
        "index": {
            "path": str(store.path),
            "embedding_model_id": store.embedding_model_id,
            "embedding_dimension": store.embedding_dimension,
            "chunk_count": store.count_chunks(),
        },
        "config": dict(config_snapshot or {}),
        "k_values": list(k_values),
        "strategies": results,
        "notes": {
            "retrieval_metrics_scope": "answerable questions only",
            "unanswerable_questions": "tracked separately; refusal evaluation not scored as retrieval metric",
        },
        "reproducibility": _collect_reproducibility_metadata(repo_root),
    }

    out_dir = Path(output_dir)
    json_path = out_dir / f"{report['run_id']}_benchmark.json"
    csv_path = out_dir / f"{report['run_id']}_benchmark_summary.csv"
    report["artifacts"] = {"json": str(json_path), "csv_summary": str(csv_path)}
    write_json_report(report, json_path)
    write_csv_summary(report, csv_path)
    return report

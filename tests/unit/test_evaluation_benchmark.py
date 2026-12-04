"""Unit tests for evaluation dataset validation and benchmark runner."""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path
from unittest import mock

import pytest

from measured_rag.embeddings.hashing import HashingEmbedder
from measured_rag.evaluation.benchmark import (
    _CODE_FINGERPRINT_FILES,
    StrategySpec,
    _collect_code_fingerprint,
    _collect_git_metadata,
    _collect_package_metadata,
    _collect_python_metadata,
    run_benchmark,
    write_csv_summary,
    write_json_report,
)
from measured_rag.evaluation.dataset import (
    DatasetValidationError,
    EvaluationDataset,
    EvaluationQuestion,
    compute_dataset_content_fingerprint,
    compute_dataset_file_sha256,
    load_evaluation_dataset,
    validate_dataset_against_store,
)
from measured_rag.indexing.local_store import LocalVectorStore


def _make_store(tmp_path: Path) -> LocalVectorStore:
    store = LocalVectorStore(tmp_path / "idx.json", embedding_dimension=8, embedding_model_id="hashing-8")
    chunks = [
        {"id": "doc::chunk-0", "document_id": "doc", "text": "govern cybersecurity risk strategy policy", "metadata": {"document_id": "doc"}},
        {"id": "doc::chunk-1", "document_id": "doc", "text": "incident response preparation detection analysis containment", "metadata": {"document_id": "doc"}},
        {"id": "doc::chunk-2", "document_id": "doc", "text": "vulnerability remediation patching exploited assets", "metadata": {"document_id": "doc"}},
    ]
    emb = HashingEmbedder(dimension=8)
    vecs = emb.embed_texts([c["text"] for c in chunks])
    # upsert via low-level internal-consistent path
    for c, v in zip(chunks, vecs, strict=True):
        store._chunks[c["id"]] = {"id": c["id"], "document_id": c["document_id"], "text": c["text"], "enriched_text": None, "metadata": dict(c["metadata"])}
        store._embeddings[c["id"]] = list(v)
    store._sources["doc"] = {"id": "doc", "metadata": {}, "provenance": None}
    store.save()
    return store


def _sample_dataset() -> EvaluationDataset:
    return EvaluationDataset(
        dataset_id="sample",
        version="v1",
        description="sample",
        questions=[
            EvaluationQuestion(id="q1", question="govern risk strategy policy", answerable=True, relevant_chunk_ids=["doc::chunk-0"]),
            EvaluationQuestion(id="q2", question="vulnerability remediation and patching", answerable=True, relevant_chunk_ids=["doc::chunk-2"]),
            EvaluationQuestion(id="q3", question="quantum pizza recipe", answerable=False, relevant_chunk_ids=[], expected_refusal=True),
        ],
    )


class TestDatasetValidation:
    def test_load_and_validate_real_dataset(self) -> None:
        root = Path(__file__).resolve().parents[2]
        ds_path = root / "data/eval/datasets/starter_dataset.yaml"
        if not ds_path.exists():
            pytest.skip("starter dataset not present")
        ds = load_evaluation_dataset(ds_path)
        assert len(ds.questions) == 12
        assert len(ds.answerable_questions) == 10
        assert len(ds.unanswerable_questions) == 2

        # Optional local stage index in the system temp folder (skipped when absent).
        index_path = Path(tempfile.gettempdir()) / "measured-rag-stage-c1-index.json"
        if not index_path.exists():
            pytest.skip("stage index not present")
        store = LocalVectorStore(index_path)
        validate_dataset_against_store(ds, store)

    def test_rejects_unknown_chunk_label(self, tmp_path: Path) -> None:
        store = _make_store(tmp_path)
        bad = EvaluationDataset(
            dataset_id="bad",
            version=None,
            description=None,
            questions=[
                EvaluationQuestion(id="q1", question="x", answerable=True, relevant_chunk_ids=["missing::chunk"]),
                EvaluationQuestion(id="q2", question="y", answerable=False, relevant_chunk_ids=[]),
            ],
        )
        with pytest.raises(DatasetValidationError, match="unknown chunk IDs"):
            validate_dataset_against_store(bad, store)

    def test_rejects_answerable_without_labels(self) -> None:
        ds = EvaluationDataset(
            dataset_id="x",
            version=None,
            description=None,
            questions=[
                EvaluationQuestion(id="q1", question="x", answerable=True, relevant_chunk_ids=[]),
                EvaluationQuestion(id="q2", question="y", answerable=False, relevant_chunk_ids=[]),
            ],
        )
        # validate_dataset_against_store checks answerable has labels; use store exposing known ids
        class S:
            def all_chunks(self):
                return [{"id": "doc::chunk-0"}]
        with pytest.raises(DatasetValidationError, match="answerable question has no relevant_chunk_ids"):
            validate_dataset_against_store(ds, S())

    def test_requires_unanswerable_question(self, tmp_path: Path) -> None:
        # build yaml missing unanswerable
        p = tmp_path / "ds.yaml"
        p.write_text(
            """
dataset_id: t
questions:
  - id: q1
    question: q
    answerable: true
    relevant_chunk_ids: [doc::chunk-0]
""",
            encoding="utf-8",
        )
        with pytest.raises(DatasetValidationError, match="unanswerable"):
            load_evaluation_dataset(p)


class TestBenchmarkRunner:
    def test_run_benchmark_bm25_and_reports(self, tmp_path: Path) -> None:
        store = _make_store(tmp_path)
        ds = _sample_dataset()
        out = tmp_path / "runs"
        report = run_benchmark(
            dataset=ds,
            store=store,
            strategies=[StrategySpec(name="bm25", params={})],
            k_values=[1, 3],
            output_dir=out,
            experiment_id="test-exp",
            config_snapshot={"x": 1},
            run_label="testrun",
        )

        assert report["run_id"] == "testrun"
        assert report["dataset"]["answerable_count"] == 2
        assert report["dataset"]["unanswerable_count"] == 1
        assert report["notes"]["retrieval_metrics_scope"] == "answerable questions only"

        strat = report["strategies"][0]
        assert strat["strategy"] == "bm25"
        # aggregates only over 2 answerable
        assert strat["aggregate"]["by_k"]["1"]["n_questions"] == 2
        assert "mean" in strat["aggregate"]["latency_ms"]
        assert strat["aggregate"]["latency_ms"]["count"] == 2

        per = {r["question_id"]: r for r in strat["per_question"]}
        assert "retrieval_metrics" in per["q1"]
        assert "unanswerable_evaluation" in per["q3"]
        assert per["q3"]["unanswerable_evaluation"]["retrieval_scored"] is False
        assert "retrieval_metrics" not in per["q3"]

        json_path = Path(report["artifacts"]["json"])
        csv_path = Path(report["artifacts"]["csv_summary"])
        assert json_path.exists() and csv_path.exists()
        loaded = json.loads(json_path.read_text(encoding="utf-8"))
        assert loaded["run_id"] == "testrun"
        with csv_path.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 2  # 1 strategy * 2 k values
        assert rows[0]["strategy"] == "bm25"

    def test_dense_and_hybrid_with_hashing_embedder(self, tmp_path: Path) -> None:
        store = _make_store(tmp_path)
        ds = _sample_dataset()
        out = tmp_path / "runs"
        emb = HashingEmbedder(dimension=8)
        report = run_benchmark(
            dataset=ds,
            store=store,
            strategies=[
                StrategySpec(name="dense_vector", params={}),
                StrategySpec(name="bm25", params={}),
                StrategySpec(name="hybrid_rrf", params={"rrf_k": 60}),
            ],
            k_values=[1, 3],
            output_dir=out,
            embedder=emb,
            run_label="all3",
        )
        names = [s["strategy"] for s in report["strategies"]]
        assert names == ["dense_vector", "bm25", "hybrid_rrf"]
        for s in report["strategies"]:
            assert s["answerable_count"] == 2
            assert s["unanswerable_count"] == 1
            # deterministic structure
            assert set(s["aggregate"]["by_k"]["1"].keys()) == {
                "recall_at_k_mean", "precision_at_k_mean", "mrr_mean", "ndcg_at_k_mean", "n_questions"
            }

    def test_report_helpers(self, tmp_path: Path) -> None:
        report = {
            "strategies": [
                {
                    "strategy": "bm25",
                    "answerable_count": 1,
                    "unanswerable_count": 1,
                    "aggregate": {
                        "by_k": {"1": {"recall_at_k_mean": 1.0, "precision_at_k_mean": 1.0, "mrr_mean": 1.0, "ndcg_at_k_mean": 1.0}},
                        "latency_ms": {"mean": 0.1, "median": 0.1, "p95": 0.1},
                    },
                }
            ]
        }
        jp = write_json_report({**report, "x": 1}, tmp_path / "r.json")
        cp = write_csv_summary(report, tmp_path / "r.csv")
        assert jp.exists() and cp.exists()

    def test_benchmark_report_includes_dataset_provenance_from_source_file(self, tmp_path: Path) -> None:
        store = _make_store(tmp_path)
        ds_path = tmp_path / "ds.yaml"
        ds_path.write_text(
            "\n".join(
                [
                    "dataset_id: prov",
                    "version: v1",
                    "description: provenance test",
                    "questions:",
                    "  - id: q1",
                    "    question: govern risk strategy policy",
                    "    answerable: true",
                    "    relevant_chunk_ids: [doc::chunk-0]",
                    "  - id: q2",
                    "    question: vulnerability remediation and patching",
                    "    answerable: true",
                    "    relevant_chunk_ids: [doc::chunk-2]",
                    "  - id: q3",
                    "    question: quantum pizza recipe",
                    "    answerable: false",
                    "    relevant_chunk_ids: []",
                    "    expected_refusal: true",
                    "",
                ]
            ),
            encoding="utf-8",
        )
        ds = load_evaluation_dataset(ds_path)
        out = tmp_path / "runs"
        report = run_benchmark(
            dataset=ds,
            store=store,
            strategies=[StrategySpec(name="bm25", params={})],
            k_values=[1, 3],
            output_dir=out,
            experiment_id="test-exp",
            config_snapshot={"x": 1},
            run_label="prov",
        )

        expected_source = str(ds_path.resolve())
        expected_file_hash = compute_dataset_file_sha256(ds_path)
        assert report["dataset"]["source_path"] == expected_source
        assert report["dataset"]["file_sha256"] == expected_file_hash
        assert report["dataset"]["file_sha256"]["file_sha256"] == hashlib.sha256(
            ds_path.read_bytes()
        ).hexdigest()
        assert report["dataset"]["file_sha256"]["status"] == "ok"
        assert report["dataset"]["file_sha256"]["reason"] is None
        assert report["dataset"]["file_sha256"]["path"] == expected_source
        assert report["dataset"]["content_fingerprint"] == compute_dataset_content_fingerprint(ds)

        # Existing JSON report fields retain previous names, types, and meanings (additive only).
        assert set(report.keys()) >= {
            "run_id",
            "timestamp_utc",
            "experiment_id",
            "dataset",
            "index",
            "config",
            "k_values",
            "strategies",
            "notes",
            "artifacts",
        }
        assert report["run_id"] == "prov"
        assert isinstance(report["timestamp_utc"], str)
        assert report["experiment_id"] == "test-exp"
        assert report["dataset"]["dataset_id"] == ds.dataset_id == "prov"
        assert report["dataset"]["version"] == ds.version == "v1"
        assert report["dataset"]["description"] == ds.description == "provenance test"
        assert report["dataset"]["question_count"] == 3
        assert report["dataset"]["answerable_count"] == 2
        assert report["dataset"]["unanswerable_count"] == 1
        assert report["dataset"]["metadata"] == ds.metadata == {}
        assert report["index"] == {
            "path": str(store.path),
            "embedding_model_id": store.embedding_model_id,
            "embedding_dimension": store.embedding_dimension,
            "chunk_count": store.count_chunks(),
        }
        assert report["config"] == {"x": 1}
        assert report["k_values"] == [1, 3]
        assert report["notes"] == {
            "retrieval_metrics_scope": "answerable questions only",
            "unanswerable_questions": "tracked separately; refusal evaluation not scored as retrieval metric",
        }
        assert report["artifacts"]["json"] == str(out / "prov_benchmark.json")
        assert report["artifacts"]["csv_summary"] == str(out / "prov_benchmark_summary.csv")
        strat = report["strategies"][0]
        assert strat["strategy"] == "bm25"
        assert strat["question_count"] == 3
        assert strat["answerable_count"] == 2
        assert strat["unanswerable_count"] == 1
        assert strat["k_values"] == [1, 3]
        assert strat["aggregate"]["by_k"]["1"]["n_questions"] == 2

        csv_path = Path(report["artifacts"]["csv_summary"])
        with csv_path.open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            assert reader.fieldnames == [
                "strategy",
                "k",
                "answerable_questions",
                "unanswerable_questions",
                "recall_at_k_mean",
                "precision_at_k_mean",
                "mrr_mean",
                "ndcg_at_k_mean",
                "latency_ms_mean",
                "latency_ms_median",
                "latency_ms_p95",
            ]
            rows = list(reader)
        assert [r["strategy"] for r in rows] == ["bm25", "bm25"]
        assert [int(r["k"]) for r in rows] == [1, 3]
        assert [int(r["answerable_questions"]) for r in rows] == [2, 2]
        assert [int(r["unanswerable_questions"]) for r in rows] == [1, 1]
        assert float(rows[0]["recall_at_k_mean"]) == strat["aggregate"]["by_k"]["1"]["recall_at_k_mean"]
        assert float(rows[1]["recall_at_k_mean"]) == strat["aggregate"]["by_k"]["3"]["recall_at_k_mean"]
        assert float(rows[0]["latency_ms_mean"]) == strat["aggregate"]["latency_ms"]["mean"]

    def test_benchmark_report_unavailable_dataset_provenance(self, tmp_path: Path) -> None:
        store = _make_store(tmp_path)
        ds = _sample_dataset()
        assert ds.source_path is None
        out = tmp_path / "runs_unavail"
        report = run_benchmark(
            dataset=ds,
            store=store,
            strategies=[StrategySpec(name="bm25", params={})],
            k_values=[1, 3],
            output_dir=out,
            run_label="unavail",
        )

        file_hash = report["dataset"]["file_sha256"]
        assert file_hash["file_sha256"] is None
        assert file_hash["status"] == "unavailable"
        assert isinstance(file_hash["reason"], str) and file_hash["reason"].strip()
        assert report["dataset"]["source_path"] is None
        assert report["dataset"]["content_fingerprint"] == compute_dataset_content_fingerprint(ds)

        # Existing core fields/meanings remain intact.
        assert report["run_id"] == "unavail"
        assert report["dataset"]["dataset_id"] == ds.dataset_id
        assert report["dataset"]["question_count"] == 3
        assert report["dataset"]["answerable_count"] == 2
        assert report["dataset"]["unanswerable_count"] == 1
        assert report["dataset"]["metadata"] == ds.metadata
        assert report["notes"]["retrieval_metrics_scope"] == "answerable questions only"
        assert report["strategies"][0]["strategy"] == "bm25"

    def test_historical_benchmark_reports_remain_readable_unmodified(self) -> None:
        root = Path(__file__).resolve().parents[2]
        json_path = root / "data/eval/runs/20261113T055318Z_benchmark.json"
        csv_path = root / "data/eval/runs/20261113T055318Z_benchmark_summary.csv"
        if not json_path.exists() or not csv_path.exists():
            pytest.skip("historical benchmark reports not present")

        json_baseline = "27E07B8105C7081F281716E6566E23FFEEFB8F047633C598461205083E32FBCC"
        csv_baseline = "D68E8E0879485399A48D0B7A5DDC4082CB9815295E3AB4FCD16124503E41541B"
        json_hash_before = hashlib.sha256(json_path.read_bytes()).hexdigest().upper()
        csv_hash_before = hashlib.sha256(csv_path.read_bytes()).hexdigest().upper()
        assert json_hash_before == json_baseline
        assert csv_hash_before == csv_baseline

        report = json.loads(json_path.read_text(encoding="utf-8"))
        assert report["run_id"] == "20261113T055318Z"
        assert isinstance(report.get("timestamp_utc"), str)
        assert set(report.keys()) >= {
            "run_id",
            "timestamp_utc",
            "experiment_id",
            "dataset",
            "index",
            "config",
            "k_values",
            "strategies",
            "notes",
            "artifacts",
        }
        assert report["dataset"]["dataset_id"] == "starter_nist_cisa_v1"
        assert report["dataset"]["answerable_count"] == 10
        assert report["dataset"]["unanswerable_count"] == 2
        assert report["notes"]["retrieval_metrics_scope"] == "answerable questions only"
        assert set(report["artifacts"].keys()) == {"json", "csv_summary"}
        for key, expected_path in (("json", json_path), ("csv_summary", csv_path)):
            recorded = Path(report["artifacts"][key])
            resolved = recorded.resolve() if recorded.is_absolute() else (root / recorded).resolve()
            assert resolved == expected_path.resolve()

        with csv_path.open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            assert reader.fieldnames == [
                "strategy",
                "k",
                "answerable_questions",
                "unanswerable_questions",
                "recall_at_k_mean",
                "precision_at_k_mean",
                "mrr_mean",
                "ndcg_at_k_mean",
                "latency_ms_mean",
                "latency_ms_median",
                "latency_ms_p95",
            ]
            rows = list(reader)
        assert len(rows) > 0

        json_hash_after = hashlib.sha256(json_path.read_bytes()).hexdigest().upper()
        csv_hash_after = hashlib.sha256(csv_path.read_bytes()).hexdigest().upper()
        assert json_hash_after == json_hash_before == json_baseline
        assert csv_hash_after == csv_hash_before == csv_baseline


class TestBenchmarkReproducibility:
    EXPECTED_TOP_LEVEL_KEYS = {
        "run_id",
        "timestamp_utc",
        "experiment_id",
        "dataset",
        "index",
        "config",
        "k_values",
        "strategies",
        "notes",
        "artifacts",
    }
    EXPECTED_CSV_HEADER = [
        "strategy",
        "k",
        "answerable_questions",
        "unanswerable_questions",
        "recall_at_k_mean",
        "precision_at_k_mean",
        "mrr_mean",
        "ndcg_at_k_mean",
        "latency_ms_mean",
        "latency_ms_median",
        "latency_ms_p95",
    ]

    @staticmethod
    def _write_temp_dataset(tmp_path: Path) -> Path:
        ds_path = tmp_path / "ds.yaml"
        ds_path.write_text(
            "\n".join(
                [
                    "dataset_id: prov",
                    "version: v1",
                    "description: provenance test",
                    "questions:",
                    "  - id: q1",
                    "    question: govern risk strategy policy",
                    "    answerable: true",
                    "    relevant_chunk_ids: [doc::chunk-0]",
                    "  - id: q2",
                    "    question: vulnerability remediation and patching",
                    "    answerable: true",
                    "    relevant_chunk_ids: [doc::chunk-2]",
                    "  - id: q3",
                    "    question: quantum pizza recipe",
                    "    answerable: false",
                    "    relevant_chunk_ids: []",
                    "    expected_refusal: true",
                    "",
                ]
            ),
            encoding="utf-8",
        )
        return ds_path

    @staticmethod
    def _make_fake_repo(tmp_path: Path, pyproject_text: str | None = None) -> Path:
        repo = tmp_path / "repo"
        for rel in _CODE_FINGERPRINT_FILES:
            p = repo / Path(rel)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(f"content:{rel}\n", encoding="utf-8")
        if pyproject_text is not None:
            (repo / "pyproject.toml").write_text(pyproject_text, encoding="utf-8")
        return repo

    @staticmethod
    def _default_pyproject_text() -> str:
        return "\n".join(
            [
                "[project]",
                "name = 'tmp'",
                "version = '0.0.0'",
                "dependencies = [",
                "  'pydantic>=2.7',",
                "  'missing-required-pkg>=1.0',",
                "]",
                "",
                "[project.optional-dependencies]",
                "dev = ['pytest>=8.0', 'missing-dev-pkg>=1.0']",
                "ui = ['streamlit']",
                "",
            ]
        )

    def test_python_metadata_ok(self) -> None:
        py = _collect_python_metadata()
        assert py["status"] == "ok"
        assert py["reason"] is None
        assert isinstance(py["version"], str) and py["version"]
        assert isinstance(py["version_info"], list)
        assert py["version_info"] == list(__import__("sys").version_info[:5])
        assert py["implementation"] == __import__("platform").python_implementation()
        assert set(py.keys()) == {"version", "version_info", "implementation", "status", "reason"}

    def test_python_metadata_unavailable_on_collection_failure(self) -> None:
        with mock.patch("measured_rag.evaluation.benchmark.platform.python_implementation", side_effect=RuntimeError("boom")):
            py = _collect_python_metadata()
        assert py["status"] == "unavailable"
        assert py["version"] is None
        assert py["version_info"] is None
        assert py["implementation"] is None
        assert isinstance(py["reason"], str) and "python metadata unavailable" in py["reason"]

    def test_package_metadata_required_optional_and_unavailable(self, tmp_path: Path) -> None:
        repo = self._make_fake_repo(tmp_path, self._default_pyproject_text())

        def fake_version(name: str) -> str:
            mapping = {"pydantic": "2.7.0", "pytest": "8.0.0", "streamlit": "1.0.0"}
            if name in mapping:
                return mapping[name]
            raise __import__("importlib").metadata.PackageNotFoundError(name)

        with mock.patch("measured_rag.evaluation.benchmark.importlib_metadata.version", side_effect=fake_version):
            meta = _collect_package_metadata(repo)

        assert meta["status"] == "partial"
        assert set(meta["required"].keys()) == {"pydantic", "missing-required-pkg"}
        assert meta["required"]["pydantic"] == {
            "specifier": "pydantic>=2.7",
            "version": "2.7.0",
            "status": "ok",
            "reason": None,
        }
        assert meta["required"]["missing-required-pkg"]["specifier"] == "missing-required-pkg>=1.0"
        assert meta["required"]["missing-required-pkg"]["version"] is None
        assert meta["required"]["missing-required-pkg"]["status"] == "unavailable"
        assert "package not installed" in (meta["required"]["missing-required-pkg"]["reason"] or "")

        assert set(meta["optional"].keys()) == {"dev", "ui"}
        assert meta["optional"]["dev"]["pytest"]["status"] == "ok"
        assert meta["optional"]["dev"]["pytest"]["version"] == "8.0.0"
        assert meta["optional"]["dev"]["missing-dev-pkg"]["status"] == "unavailable"
        assert meta["optional"]["dev"]["missing-dev-pkg"]["version"] is None
        assert meta["optional"]["ui"]["streamlit"]["status"] == "ok"
        assert meta["optional"]["ui"]["streamlit"]["version"] == "1.0.0"

    def test_package_metadata_missing_or_invalid_pyproject(self, tmp_path: Path) -> None:
        missing = _collect_package_metadata(tmp_path / "no-repo")
        assert missing["status"] == "unavailable"
        assert missing["required"] == {}
        assert missing["optional"] == {}
        assert isinstance(missing["reason"], str) and missing["reason"]

        repo = self._make_fake_repo(tmp_path)
        (repo / "pyproject.toml").write_text("not = [valid", encoding="utf-8")
        invalid = _collect_package_metadata(repo)
        assert invalid["status"] == "unavailable"
        assert invalid["required"] == {}
        assert invalid["optional"] == {}
        assert "unable to parse pyproject.toml" in (invalid["reason"] or "")

    def test_git_metadata_clean(self, tmp_path: Path) -> None:
        def run_clean(cmd, **kwargs):  # type: ignore[no-untyped-def]
            if cmd[:3] == ["git", "rev-parse", "HEAD"]:
                return subprocess.CompletedProcess(cmd, 0, stdout="abc123\n", stderr="")
            if cmd[:3] == ["git", "status", "--porcelain"]:
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            raise AssertionError(cmd)

        with mock.patch("measured_rag.evaluation.benchmark.subprocess.run", side_effect=run_clean):
            meta = _collect_git_metadata(tmp_path)
        assert meta == {"revision": "abc123", "dirty": False, "status": "ok", "reason": None}

    def test_git_metadata_dirty_includes_untracked(self, tmp_path: Path) -> None:
        def run_dirty(cmd, **kwargs):  # type: ignore[no-untyped-def]
            if cmd[:3] == ["git", "rev-parse", "HEAD"]:
                return subprocess.CompletedProcess(cmd, 0, stdout="abc123\n", stderr="")
            if cmd[:3] == ["git", "status", "--porcelain"]:
                return subprocess.CompletedProcess(cmd, 0, stdout=" M tracked.py\n?? untracked.txt\n", stderr="")
            raise AssertionError(cmd)

        with mock.patch("measured_rag.evaluation.benchmark.subprocess.run", side_effect=run_dirty):
            meta = _collect_git_metadata(tmp_path)
        assert meta["revision"] == "abc123"
        assert meta["dirty"] is True
        assert meta["status"] == "ok"
        assert meta["reason"] is None

    def test_git_metadata_unavailable_not_repo_failure_timeout(self, tmp_path: Path) -> None:
        with mock.patch("measured_rag.evaluation.benchmark.subprocess.run", side_effect=FileNotFoundError("git")):
            missing = _collect_git_metadata(tmp_path)
        assert missing["revision"] is None and missing["dirty"] is None
        assert missing["status"] == "unavailable"
        assert "git executable not found" in (missing["reason"] or "")

        def run_not_repo(cmd, **kwargs):  # type: ignore[no-untyped-def]
            return subprocess.CompletedProcess(cmd, 128, stdout="", stderr="fatal: not a git repository")

        with mock.patch("measured_rag.evaluation.benchmark.subprocess.run", side_effect=run_not_repo):
            not_repo = _collect_git_metadata(tmp_path)
        assert not_repo["revision"] is None and not_repo["dirty"] is None
        assert not_repo["status"] == "not_a_repository"
        assert isinstance(not_repo["reason"], str) and not_repo["reason"]

        def run_status_fail(cmd, **kwargs):  # type: ignore[no-untyped-def]
            if cmd[:3] == ["git", "rev-parse", "HEAD"]:
                return subprocess.CompletedProcess(cmd, 0, stdout="abc123\n", stderr="")
            if cmd[:3] == ["git", "status", "--porcelain"]:
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="status failed")
            raise AssertionError(cmd)

        with mock.patch("measured_rag.evaluation.benchmark.subprocess.run", side_effect=run_status_fail):
            failed = _collect_git_metadata(tmp_path)
        assert failed["revision"] == "abc123"
        assert failed["dirty"] is None
        assert failed["status"] == "unavailable"
        assert "status failed" in (failed["reason"] or "")

        with mock.patch("measured_rag.evaluation.benchmark.subprocess.run", side_effect=subprocess.TimeoutExpired(cmd="git", timeout=5)):
            timeout = _collect_git_metadata(tmp_path)
        assert timeout["status"] == "unavailable"
        assert timeout["revision"] is None and timeout["dirty"] is None
        assert isinstance(timeout["reason"], str) and "timed out" in timeout["reason"]

    def test_git_failures_do_not_crash_benchmark_execution(self, tmp_path: Path) -> None:
        store = _make_store(tmp_path)
        ds = load_evaluation_dataset(self._write_temp_dataset(tmp_path))
        repo = self._make_fake_repo(tmp_path, self._default_pyproject_text())
        for side_effect in [
            FileNotFoundError("git"),
            subprocess.TimeoutExpired(cmd="git", timeout=5),
            RuntimeError("boom"),
        ]:
            out = tmp_path / f"runs_{side_effect.__class__.__name__}"
            with mock.patch("measured_rag.evaluation.benchmark.subprocess.run", side_effect=side_effect):
                report = run_benchmark(
                    dataset=ds,
                    store=store,
                    strategies=[StrategySpec(name="bm25", params={})],
                    k_values=[1, 3],
                    output_dir=out,
                    run_label="nogit",
                    repo_root=repo,
                )
            git_meta = report["reproducibility"]["git"]
            assert git_meta["status"] in {"unavailable", "not_a_repository"}
            assert git_meta["revision"] is None
            assert git_meta["dirty"] is None
            assert report["run_id"] == "nogit"
            assert Path(report["artifacts"]["json"]).exists()
            assert Path(report["artifacts"]["csv_summary"]).exists()

    def test_code_fingerprint_deterministic_sensitivity_and_exclusions(self, tmp_path: Path) -> None:
        repo = self._make_fake_repo(tmp_path, self._default_pyproject_text())
        fp1 = _collect_code_fingerprint(repo)
        fp2 = _collect_code_fingerprint(repo)
        assert fp1["status"] == "ok" and fp1["reason"] is None
        assert fp1["algorithm"] == "sha256"
        assert isinstance(fp1["value"], str) and len(fp1["value"]) == 64
        assert fp1["files"] == list(_CODE_FINGERPRINT_FILES)
        assert fp1["files"] == sorted(fp1["files"])
        assert "posix-relative-sorted-paths" in fp1["canonicalization"]
        assert fp1 == fp2

        excluded = repo / "data" / "eval" / "runs" / "ignored.txt"
        excluded.parent.mkdir(parents=True, exist_ok=True)
        excluded.write_text("volatile", encoding="utf-8")
        fp_excluded = _collect_code_fingerprint(repo)
        assert fp_excluded["status"] == "ok"
        assert fp_excluded["value"] == fp1["value"]

        target = repo / Path(_CODE_FINGERPRINT_FILES[0])
        target.write_text("changed-content", encoding="utf-8")
        fp_changed = _collect_code_fingerprint(repo)
        assert fp_changed["status"] == "ok"
        assert fp_changed["value"] != fp1["value"]

    def test_code_fingerprint_correct_sha256_framing(self, tmp_path: Path) -> None:
        repo = self._make_fake_repo(tmp_path, self._default_pyproject_text())
        fp = _collect_code_fingerprint(repo)
        hasher = hashlib.sha256()
        for rel in _CODE_FINGERPRINT_FILES:
            content = (repo / Path(rel)).read_bytes()
            hasher.update(rel.encode("utf-8"))
            hasher.update(b"\0")
            hasher.update(str(len(content)).encode("utf-8"))
            hasher.update(b"\0")
            hasher.update(content)
        assert fp["status"] == "ok"
        assert fp["value"] == hasher.hexdigest()

    def test_code_fingerprint_missing_or_unreadable_returns_unavailable(self, tmp_path: Path) -> None:
        repo = self._make_fake_repo(tmp_path, self._default_pyproject_text())
        missing_path = repo / Path(_CODE_FINGERPRINT_FILES[0])
        missing_path.unlink()
        fp = _collect_code_fingerprint(repo)
        assert fp["algorithm"] == "sha256"
        assert fp["files"] == list(_CODE_FINGERPRINT_FILES)
        assert fp["value"] is None
        assert fp["status"] == "unavailable"
        assert isinstance(fp["reason"], str) and "unable to read fingerprint file" in fp["reason"]

        repo2 = self._make_fake_repo(tmp_path / "r2", self._default_pyproject_text())
        with mock.patch("pathlib.Path.open", side_effect=OSError("denied")):
            fp2 = _collect_code_fingerprint(repo2)
        assert fp2["value"] is None
        assert fp2["status"] == "unavailable"
        assert isinstance(fp2["reason"], str) and fp2["reason"]

    def test_reproducibility_json_backward_compat_csv_and_direct_call(self, tmp_path: Path) -> None:
        store = _make_store(tmp_path)
        ds_path = self._write_temp_dataset(tmp_path)
        ds = load_evaluation_dataset(ds_path)
        out = tmp_path / "runs"
        k_values = [1, 3]
        config_snapshot = {"x": 1}

        with mock.patch(
            "measured_rag.evaluation.benchmark.subprocess.run",
            side_effect=FileNotFoundError("git"),
        ):
            report = run_benchmark(
                dataset=ds,
                store=store,
                strategies=[StrategySpec(name="bm25", params={})],
                k_values=k_values,
                output_dir=out,
                experiment_id="test-exp",
                config_snapshot=config_snapshot,
                run_label="repro",
            )

        # JSON backward compatibility + additive reproducibility
        assert set(report.keys()) >= self.EXPECTED_TOP_LEVEL_KEYS | {"reproducibility"}
        assert report["run_id"] == "repro"
        assert isinstance(report["timestamp_utc"], str)
        assert report["experiment_id"] == "test-exp"
        assert report["dataset"]["dataset_id"] == ds.dataset_id
        assert report["dataset"]["version"] == ds.version
        assert report["dataset"]["description"] == ds.description
        assert report["dataset"]["question_count"] == 3
        assert report["dataset"]["answerable_count"] == 2
        assert report["dataset"]["unanswerable_count"] == 1
        assert report["dataset"]["metadata"] == ds.metadata
        # P1 Step 1/2 dataset provenance intact
        assert report["dataset"]["source_path"] == str(ds_path.resolve())
        assert report["dataset"]["file_sha256"] == compute_dataset_file_sha256(ds_path)
        assert report["dataset"]["content_fingerprint"] == compute_dataset_content_fingerprint(ds)
        assert report["index"] == {
            "path": str(store.path),
            "embedding_model_id": store.embedding_model_id,
            "embedding_dimension": store.embedding_dimension,
            "chunk_count": store.count_chunks(),
        }
        assert report["config"] == config_snapshot
        assert report["k_values"] == k_values
        assert report["notes"] == {
            "retrieval_metrics_scope": "answerable questions only",
            "unanswerable_questions": "tracked separately; refusal evaluation not scored as retrieval metric",
        }
        assert report["artifacts"] == {
            "json": str(out / "repro_benchmark.json"),
            "csv_summary": str(out / "repro_benchmark_summary.csv"),
        }
        strat = report["strategies"][0]
        assert strat["strategy"] == "bm25"
        assert strat["question_count"] == 3
        assert strat["answerable_count"] == 2
        assert strat["unanswerable_count"] == 1
        assert strat["k_values"] == k_values
        assert strat["aggregate"]["by_k"]["1"]["n_questions"] == 2

        repro = report["reproducibility"]
        assert repro["schema_version"] == 1
        assert set(repro.keys()) == {"schema_version", "python", "packages", "git", "code_fingerprint"}
        assert repro["python"]["status"] == "ok"
        assert repro["python"]["version_info"] == list(__import__("sys").version_info[:5])
        assert "sys.executable" not in json.dumps(repro["python"])
        assert isinstance(repro["packages"]["required"], dict)
        assert isinstance(repro["packages"]["optional"], dict)
        assert repro["git"]["status"] == "unavailable"
        assert repro["git"]["revision"] is None and repro["git"]["dirty"] is None
        assert repro["code_fingerprint"]["algorithm"] == "sha256"
        assert repro["code_fingerprint"]["files"] == list(_CODE_FINGERPRINT_FILES)
        assert isinstance(repro["code_fingerprint"]["canonicalization"], str)

        # CSV header, column order and values unchanged
        csv_path = Path(report["artifacts"]["csv_summary"])
        with csv_path.open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            assert reader.fieldnames == self.EXPECTED_CSV_HEADER
            rows = list(reader)
        assert len(rows) == 2
        for row, k in zip(rows, k_values, strict=True):
            kkey = str(k)
            vals = strat["aggregate"]["by_k"][kkey]
            lat = strat["aggregate"]["latency_ms"]
            assert list(row.keys()) == self.EXPECTED_CSV_HEADER
            assert row["strategy"] == "bm25"
            assert int(row["k"]) == k
            assert int(row["answerable_questions"]) == strat["answerable_count"]
            assert int(row["unanswerable_questions"]) == strat["unanswerable_count"]
            assert float(row["recall_at_k_mean"]) == vals["recall_at_k_mean"]
            assert float(row["precision_at_k_mean"]) == vals["precision_at_k_mean"]
            assert float(row["mrr_mean"]) == vals["mrr_mean"]
            assert float(row["ndcg_at_k_mean"]) == vals["ndcg_at_k_mean"]
            assert float(row["latency_ms_mean"]) == lat["mean"]
            assert float(row["latency_ms_median"]) == lat["median"]
            assert float(row["latency_ms_p95"]) == lat["p95"]

        # backward-compatible direct call without repo_root accepted (report produced)
        loaded = json.loads(Path(report["artifacts"]["json"]).read_text(encoding="utf-8"))
        assert "reproducibility" in loaded
        assert set(loaded.keys()) >= self.EXPECTED_TOP_LEVEL_KEYS | {"reproducibility"}

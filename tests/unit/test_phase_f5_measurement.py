import json
from pathlib import Path

from measured_rag.performance import (
    PerformanceObservation,
    aggregate_durations,
    run_performance_measurement,
)


def test_aggregate_durations_handles_empty_and_values():
    assert aggregate_durations([])["count"] == 0
    result = aggregate_durations([1.0, 2.0, 3.0])
    assert result["count"] == 3
    assert result["min_ms"] == 1.0
    assert result["max_ms"] == 3.0
    assert result["median_ms"] == 2.0


def test_performance_observation_serializes():
    obs = PerformanceObservation("retrieval_bm25", 1.5, True, None, {"result_count": 2})
    assert obs.component == "retrieval_bm25"
    assert obs.metadata["result_count"] == 2


def test_run_performance_measurement_creates_unique_json(tmp_path):
    index_path = Path("data/index/nist-only-index.json").resolve()
    run = run_performance_measurement(
        index_path=index_path,
        queries=["What are the six CSF 2.0 Functions?"],
        strategies=["bm25"],
        top_k=2,
        warmup_runs=0,
        measured_runs=1,
        output_dir=tmp_path / "runs",
    )
    files = list((tmp_path / "runs").glob("*.json"))
    assert len(files) == 1
    data = json.loads(files[0].read_text(encoding="utf-8"))
    assert data["run_id"] == run.run_id
    assert data["corpus"] == "nist-only"
    assert any(obs["component"] == "pipeline" for obs in data["observations"])
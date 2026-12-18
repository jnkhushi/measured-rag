from __future__ import annotations

from pathlib import Path

import yaml

from measured_rag.indexing.local_store import LocalVectorStore


def test_retrieval_dataset_schema():
    data = yaml.safe_load(Path("data/eval/datasets/retrieval_eval_nist_v1.yaml").read_text(encoding="utf-8"))
    assert data["dataset_id"] == "nist-retrieval-eval-v1"
    assert len(data["queries"]) >= 6
    store = LocalVectorStore("data/index/snapshots/nist-only-reliability-v1/nist-only-index.json", auto_load=True)
    valid = set(store._chunks.keys())
    for q in data["queries"]:
        for rid in q.get("relevant_chunk_ids", []):
            assert rid in valid


def test_retrieval_eval_script_exists():
    assert Path("scripts/retrieval_eval.py").exists()

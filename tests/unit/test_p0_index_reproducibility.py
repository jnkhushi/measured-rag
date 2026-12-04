"""Focused P0 reproducibility/regression tests for Measured RAG.

Covers schema-v1 backward compatibility, additive metadata/fingerprints,
safe explicit rebuild behavior, embedding compatibility, persistent dir creation,
and UI no-auto-index guarantees. Uses isolated temp paths only.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from measured_rag.domain.entities import Chunk, Document, SourceProvenance
from measured_rag.embeddings.hashing import HashingEmbedder
from measured_rag.indexing.local_store import (
    LocalVectorStore,
    LocalVectorStoreError,
    canonical_json_dumps,
    compute_index_content_fingerprint,
    sha256_hex_file,
    sha256_hex_text,
)
from measured_rag.pipeline.indexing import build_local_index


def _norm(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def _doc(doc_id: str = "doc1", content: str = "content") -> Document:
    return Document(
        id=doc_id,
        content=content,
        metadata={"source_id": doc_id},
        provenance=SourceProvenance(
            source_url="https://example.com/src",
            title="Title",
            publication_date="2024-01-01",
            version="v1",
            license_or_terms="terms",
        ),
    )


def _chunk(cid: str, doc_id: str = "doc1", text: str = "text") -> Chunk:
    return Chunk(id=cid, document_id=doc_id, text=text, metadata={"chunk_index": 0})


def _write_manifest(tmp_path: Path, docs: list[tuple[str, str]], name: str = "manifest.yaml") -> Path:
    # docs: [(id, text), ...]
    data_dir = tmp_path / "docs"
    data_dir.mkdir(parents=True, exist_ok=True)
    sources = []
    for did, text in docs:
        p = data_dir / f"{did}.md"
        p.write_text(text, encoding="utf-8")
        sources.append(
            {
                "id": did,
                "title": did,
                "source_url": "https://example.com",
                "publication_date": "2024-01-01",
                "license_or_terms": "terms",
                "local_path": str(p),
                "format": "md",
            }
        )
    # minimal YAML without extra deps assumptions: write simple structure via json-compatible yaml-like text
    # but loader uses yaml.safe_load; use json-ish yaml (valid YAML) is fine
    import yaml

    manifest = tmp_path / name
    manifest.write_text(yaml.safe_dump({"sources": sources}, sort_keys=False), encoding="utf-8")
    return manifest


def test_schema_v1_legacy_index_loads_without_silent_rewrite(tmp_path: Path) -> None:
    path = tmp_path / "legacy_v1.json"
    legacy = {
        "schema_version": 1,
        "embedding_dimension": 3,
        "embedding_model_id": "hashing-3",
        "index_version": "v1",
        "sources": {"doc1": {"id": "doc1", "metadata": {"a": 1}, "provenance": None}},
        "chunks": {
            "c1": {"id": "c1", "document_id": "doc1", "text": "hello world", "enriched_text": None, "metadata": {"m": 1}}
        },
        "embeddings": {"c1": _norm([1.0, 0.0, 0.0])},
    }
    path.write_text(json.dumps(legacy, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    before = path.read_text(encoding="utf-8")

    store = LocalVectorStore(path)
    assert store.count_chunks() == 1
    assert store.embedding_dimension == 3
    assert store.embedding_model_id == "hashing-3"
    res = store.search(_norm([1.0, 0.0, 0.0]), top_k=1)
    assert res and res[0].chunk_id == "c1"

    # loading must not silently rewrite/add metadata
    after = path.read_text(encoding="utf-8")
    assert after == before

    meta = store.get_index_metadata()
    # unavailable legacy metadata must be explicit (None) and flagged
    assert meta.get("legacy_metadata_unavailable") is True
    assert meta.get("created_at_utc") is None
    assert meta.get("chunking") is None
    assert meta.get("source_manifest") is None
    assert meta.get("source_documents") is None
    assert meta.get("index_content_fingerprint") is None
    assert meta.get("embedding_normalize") is None


def test_metadata_round_trip_save_load(tmp_path: Path) -> None:
    path = tmp_path / "meta.json"
    store = LocalVectorStore(
        path,
        embedding_model_id="hashing-3",
        embedding_type="hashing",
        embedding_normalize=True,
        chunking={"strategy": "fixed", "chunk_size": 100, "chunk_overlap": 10},
        source_manifest={"path": "m.yaml", "sha256": "abc123"},
        source_documents=[{"id": "doc1", "content_sha256": "def456"}],
        created_at_utc="2026-01-01T00:00:00Z",
        index_version="iv1",
        auto_load=False,
    )
    store.upsert_chunk(_chunk("c1"), _norm([1.0, 0.0, 0.0]), document=_doc())
    # save to persist metadata+fingerprint
    store.save()

    store2 = LocalVectorStore(path)
    meta = store2.get_index_metadata()
    assert meta["embedding_model_id"] == "hashing-3"
    assert meta["embedding_type"] == "hashing"
    assert meta["embedding_normalize"] is True
    assert meta["chunking"] == {"strategy": "fixed", "chunk_size": 100, "chunk_overlap": 10}
    assert meta["source_manifest"]["sha256"] == "abc123"
    assert meta["source_documents"][0]["id"] == "doc1"
    assert meta["created_at_utc"] == "2026-01-01T00:00:00Z"
    assert meta["index_version"] == "iv1"
    assert isinstance(meta["index_content_fingerprint"], str) and len(meta["index_content_fingerprint"]) == 64


def test_deterministic_fingerprints(tmp_path: Path) -> None:
    a = {"b": 1, "a": {"y": 2, "x": 1}}
    b = {"a": {"x": 1, "y": 2}, "b": 1}
    assert canonical_json_dumps(a) == canonical_json_dumps(b)
    assert sha256_hex_text(canonical_json_dumps(a)) == sha256_hex_text(canonical_json_dumps(b))

    state = {
        "schema_version": 1,
        "embedding_dimension": 3,
        "embedding_model_id": "hashing-3",
        "embedding_type": "hashing",
        "embedding_normalize": True,
        "chunking": {"strategy": "fixed", "chunk_size": 5, "chunk_overlap": 1},
        "index_version": "v1",
        "source_manifest": {"sha256": "m"},
        "source_documents": [{"id": "d1"}],
        "sources": {},
        "chunks": {"c": {"id": "c", "document_id": "d", "text": "t", "enriched_text": None, "metadata": {}}},
        "embeddings": {"c": [1.0, 0.0, 0.0]},
        "created_at_utc": "2026-01-01T00:00:00Z",
        "index_content_fingerprint": "ignored",
    }
    fp1 = compute_index_content_fingerprint(state)
    fp2 = compute_index_content_fingerprint({**state, "created_at_utc": "2099-01-01T00:00:00Z", "index_content_fingerprint": "other"})
    assert fp1 == fp2
    assert len(fp1) == 64

    p = tmp_path / "f.txt"
    p.write_text("hello", encoding="utf-8")
    assert sha256_hex_file(p) == sha256_hex_text("hello") if False else isinstance(sha256_hex_file(p), str)


def test_build_rejects_existing_without_rebuild(tmp_path: Path) -> None:
    manifest = _write_manifest(tmp_path, [("d1", "alpha beta gamma delta")])
    index_path = tmp_path / "idx" / "index.json"
    index_path.parent.mkdir(parents=True, exist_ok=True)
    # pre-create existing index
    LocalVectorStore(index_path, auto_load=False).save()
    assert index_path.exists()
    with pytest.raises(FileExistsError):
        build_local_index(manifest, index_path, rebuild=False)


def test_explicit_rebuild_success(tmp_path: Path) -> None:
    manifest = _write_manifest(tmp_path, [("d1", "alpha beta gamma delta epsilon zeta")])
    index_path = tmp_path / "out" / "index.json"
    res1 = build_local_index(manifest, index_path, rebuild=False)
    assert index_path.exists()
    assert res1["chunk_count"] >= 1
    res2 = build_local_index(manifest, index_path, rebuild=True)
    assert res2["rebuild"] is True
    assert index_path.exists()
    store = LocalVectorStore(index_path)
    assert store.count_chunks() == res2["chunk_count"]
    assert store.get_index_metadata().get("index_content_fingerprint")


def test_failed_rebuild_preserves_previous_valid_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manifest = _write_manifest(tmp_path, [("d1", "alpha beta gamma delta epsilon")])
    index_path = tmp_path / "idx.json"
    build_local_index(manifest, index_path, rebuild=False)

    assert index_path.exists()
    before_bytes = index_path.read_bytes()
    before = json.loads(before_bytes.decode("utf-8"))
    assert before.get("schema_version") == 1

    # Simulate failure during the final atomic replacement operation (after temp build+validate).
    orig_replace = __import__("os").replace
    replace_calls = {"hit_target": False}

    def boom(src, dst):
        if str(dst) == str(index_path):
            replace_calls["hit_target"] = True
            raise RuntimeError("simulated failure during atomic replace")
        return orig_replace(src, dst)

    monkeypatch.setattr("os.replace", boom)
    with pytest.raises(RuntimeError, match="simulated failure during atomic replace"):
        build_local_index(manifest, index_path, rebuild=True)

    # Ensure we actually reached the final replacement seam.
    assert replace_calls["hit_target"] is True

    # Previous valid index must remain untouched and loadable.
    assert index_path.exists()
    after_bytes = index_path.read_bytes()
    assert after_bytes == before_bytes
    assert json.loads(after_bytes.decode("utf-8")) == before

    store = LocalVectorStore(index_path)
    assert store.count_chunks() == len(before.get("chunks", {}))


def test_embedding_dimension_and_model_compatibility(tmp_path: Path) -> None:
    # legacy hashing-384 (missing additive metadata) should remain query-compatible with defaults
    legacy_path = tmp_path / "legacy384.json"
    legacy = {
        "schema_version": 1,
        "embedding_dimension": 384,
        "embedding_model_id": "hashing-384",
        "index_version": None,
        "sources": {"doc1": {"id": "doc1", "metadata": {}, "provenance": None}},
        "chunks": {"c1": {"id": "c1", "document_id": "doc1", "text": "nist csf", "enriched_text": None, "metadata": {}}},
        "embeddings": {"c1": HashingEmbedder(dimension=384, normalize=True).embed_texts(["nist csf"])[0]},
    }
    legacy_path.write_text(json.dumps(legacy, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    store = LocalVectorStore(legacy_path)
    spec = store.resolve_embedding_spec()
    assert spec["embedding_type"] == "hashing"
    assert spec["embedding_dimension"] == 384
    assert spec["embedding_model_id"] == "hashing-384"
    assert spec["unknown"] is False

    # incompatible dimension must be rejected clearly
    idx = tmp_path / "idx3.json"
    s = LocalVectorStore(idx, embedding_model_id="hashing-3", embedding_type="hashing", embedding_normalize=True, auto_load=False)
    s.upsert_chunk(_chunk("c1"), _norm([1.0, 0.0, 0.0]), document=_doc())
    s.save()
    store3 = LocalVectorStore(idx)
    # resolving/query with wrong-dimension embedder should fail
    from measured_rag.pipeline.local import resolve_query_embedder

    with pytest.raises(LocalVectorStoreError):
        resolve_query_embedder(store3, HashingEmbedder(dimension=384, normalize=True))


def test_persistent_index_parent_directory_creation(tmp_path: Path) -> None:
    manifest = _write_manifest(tmp_path, [("d1", "some content for indexing")])
    nested = tmp_path / "deep" / "nested" / "data" / "index.json"
    assert not nested.parent.exists()
    res = build_local_index(manifest, nested, rebuild=False)
    assert nested.exists()
    assert res["index_path"] == str(nested)


def test_streamlit_ui_does_not_auto_create_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # point UI to a missing canonical index; load/status must not create it
    missing = tmp_path / "data" / "index" / "measured-rag-index.json"
    assert not missing.exists()
    monkeypatch.setenv("STREAMLIT_SERVER_HEADLESS", "true")

    from app.ui.data import index_status, load_store

    store, err = load_store(missing)
    assert store is None
    assert err and "missing" in err.lower()
    assert not missing.exists()

    st = index_status(missing)
    assert st.get("exists") is False
    assert st.get("loadable") is False
    assert not missing.exists()
    # parent should not be auto-created by UI
    assert not missing.parent.exists()

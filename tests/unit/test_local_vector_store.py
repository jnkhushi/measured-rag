"""Unit tests for LocalVectorStore (JSON persistence, cosine search, validation)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from measured_rag.domain.entities import Chunk, Document, SourceProvenance
from measured_rag.indexing.local_store import LocalVectorStore, LocalVectorStoreError


def _l2(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def _doc(doc_id: str = "doc1") -> Document:
    return Document(
        id=doc_id,
        content="content",
        metadata={"doc_meta": "keep", "nested": {"a": 1}},
        provenance=SourceProvenance(
            source_url="https://example.com/src",
            title="Title",
            publication_date="2024-01-01",
            version="v1",
            license_or_terms="terms",
        ),
    )


def _chunk(cid: str, doc_id: str = "doc1", text: str = "text") -> Chunk:
    return Chunk(
        id=cid,
        document_id=doc_id,
        text=text,
        metadata={"chunk_meta": cid, "nested": {"x": [1, 2]}},
        enriched_text=None,
    )


def test_empty_store_and_missing_file(tmp_path: Path) -> None:
    path = tmp_path / "missing" / "index.json"
    store = LocalVectorStore(path)
    assert path.exists() is False
    assert store.count_chunks() == 0
    assert store.search([1.0, 0.0], top_k=5) == []
    assert store.chunk_texts() == {}


def test_persistence_and_reload_across_instances(tmp_path: Path) -> None:
    path = tmp_path / "index.json"
    store = LocalVectorStore(path, embedding_model_id="hashing-3")
    store.upsert_chunk(_chunk("c1"), _l2([1.0, 0.0, 0.0]), document=_doc())
    store.upsert_chunk(_chunk("c2", text="other"), _l2([0.9, 0.1, 0.0]), document=_doc())

    assert path.exists()
    store2 = LocalVectorStore(path)
    assert store2.count_chunks() == 2
    assert store2.embedding_dimension == 3
    assert store2.embedding_model_id == "hashing-3"
    assert store2.chunk_texts()["c1"] == "text"
    res = store2.search(_l2([1.0, 0.0, 0.0]), top_k=1)
    assert [r.chunk_id for r in res] == ["c1"]


def test_top_k_and_cosine_similarity_ranking(tmp_path: Path) -> None:
    path = tmp_path / "index.json"
    store = LocalVectorStore(path)
    store.upsert_chunk(_chunk("c_best"), _l2([1.0, 0.0, 0.0]), document=_doc())
    store.upsert_chunk(_chunk("c_mid"), _l2([0.7, 0.7, 0.0]), document=_doc())
    store.upsert_chunk(_chunk("c_low"), _l2([0.0, 1.0, 0.0]), document=_doc())

    res = store.search(_l2([1.0, 0.0, 0.0]), top_k=2)
    assert [r.chunk_id for r in res] == ["c_best", "c_mid"]
    assert [r.rank for r in res] == [1, 2]
    assert res[0].score >= res[1].score


def test_deterministic_tie_break_by_chunk_id(tmp_path: Path) -> None:
    path = tmp_path / "index.json"
    store = LocalVectorStore(path)
    # identical vectors -> identical cosine scores
    v = _l2([1.0, 0.0])
    store.upsert_chunk(_chunk("b_chunk"), v, document=_doc())
    store.upsert_chunk(_chunk("a_chunk"), v, document=_doc())
    store.upsert_chunk(_chunk("c_chunk"), v, document=_doc())
    res = store.search(v, top_k=3)
    assert [r.chunk_id for r in res] == ["a_chunk", "b_chunk", "c_chunk"]
    assert all(r.score == res[0].score for r in res)


def test_duplicate_id_upsert_updates_records(tmp_path: Path) -> None:
    path = tmp_path / "index.json"
    store = LocalVectorStore(path)
    store.upsert_chunk(_chunk("c1", text="old"), _l2([1.0, 0.0]), document=_doc())
    store.upsert_chunk(_chunk("c1", text="new"), _l2([0.0, 1.0]), document=_doc())
    assert store.count_chunks() == 1
    assert store.chunk_texts()["c1"] == "new"
    # query aligned with updated vector
    res = store.search(_l2([0.0, 1.0]), top_k=1)
    assert res[0].chunk_id == "c1"
    # persisted
    store2 = LocalVectorStore(path)
    assert store2.chunk_texts()["c1"] == "new"


def test_metadata_and_provenance_preserved_and_relationships(tmp_path: Path) -> None:
    path = tmp_path / "index.json"
    store = LocalVectorStore(path)
    doc = _doc("docA")
    chunk = _chunk("cA", doc_id="docA")
    store.upsert_chunk(chunk, _l2([1.0, 0.0]), document=doc)

    src = store.get_source("docA")
    assert src is not None
    assert src["id"] == "docA"
    assert src["metadata"]["doc_meta"] == "keep"
    assert src["provenance"]["title"] == "Title"
    assert src["provenance"]["source_url"] == "https://example.com/src"
    assert src["provenance"]["license_or_terms"] == "terms"

    rec = store.get_chunk("cA")
    assert rec is not None
    assert rec["document_id"] == "docA"
    assert rec["metadata"]["chunk_meta"] == "cA"

    res = store.search(_l2([1.0, 0.0]), top_k=1)
    assert res[0].metadata["chunk_meta"] == "cA"


def test_returned_metadata_are_copies(tmp_path: Path) -> None:
    path = tmp_path / "index.json"
    store = LocalVectorStore(path)
    store.upsert_chunk(_chunk("c1"), _l2([1.0, 0.0]), document=_doc())

    res = store.search(_l2([1.0, 0.0]), top_k=1)
    res[0].metadata["chunk_meta"] = "MUTATED"
    res[0].metadata["nested"]["x"].append(999)

    res2 = store.search(_l2([1.0, 0.0]), top_k=1)
    assert res2[0].metadata["chunk_meta"] == "c1"
    assert res2[0].metadata["nested"]["x"] == [1, 2]

    got = store.get_chunk("c1")
    assert got is not None
    got["metadata"]["chunk_meta"] = "CHANGED"
    assert store.get_chunk("c1")["metadata"]["chunk_meta"] == "c1"


@pytest.mark.parametrize(
    "bad_vec",
    [
        [],
        [True, False],
        [1.0, float("nan")],
        [1.0, float("inf")],
        [1.0, float("-inf")],
        [1.0, "x"],
        "not-a-vector",
        [1.0, None],
    ],
)
def test_invalid_vectors_rejected(tmp_path: Path, bad_vec: object) -> None:
    path = tmp_path / "index.json"
    store = LocalVectorStore(path)
    with pytest.raises(LocalVectorStoreError):
        store.upsert_chunk(_chunk("c1"), bad_vec)  # type: ignore[arg-type]
    assert store.count_chunks() == 0
    assert not path.exists()


def test_inconsistent_dimensions_rejected_and_no_overwrite(tmp_path: Path) -> None:
    path = tmp_path / "index.json"
    store = LocalVectorStore(path)
    store.upsert_chunk(_chunk("c1"), _l2([1.0, 0.0, 0.0]), document=_doc())
    with pytest.raises(LocalVectorStoreError, match="dimension"):
        store.upsert_chunk(_chunk("c2"), _l2([1.0, 0.0]), document=_doc())
    assert store.count_chunks() == 1
    # persisted state unchanged
    store2 = LocalVectorStore(path)
    assert store2.count_chunks() == 1
    assert store2.embedding_dimension == 3


def test_incompatible_model_identity_not_overwritten(tmp_path: Path) -> None:
    path = tmp_path / "index.json"
    store = LocalVectorStore(path, embedding_model_id="model-a")
    store.upsert_chunk(_chunk("c1"), _l2([1.0, 0.0]), document=_doc())

    # opening with incompatible configured identity must fail (no silent overwrite)
    with pytest.raises(LocalVectorStoreError, match="incompatible embedding_model_id"):
        LocalVectorStore(path, embedding_model_id="model-b")
    assert store.count_chunks() == 1

    # upserting with incompatible identity must fail and not mutate
    with pytest.raises(LocalVectorStoreError, match="incompatible embedding_model_id"):
        store.upsert_chunk(_chunk("c2"), _l2([0.0, 1.0]), document=_doc(), embedding_model_id="model-b")
    assert store.count_chunks() == 1
    store2 = LocalVectorStore(path)
    assert store2.count_chunks() == 1


def test_incompatible_dimension_on_open_not_overwritten(tmp_path: Path) -> None:
    path = tmp_path / "index.json"
    store = LocalVectorStore(path)
    store.upsert_chunk(_chunk("c1"), _l2([1.0, 0.0, 0.0]), document=_doc())
    with pytest.raises(LocalVectorStoreError, match="incompatible embedding dimension"):
        LocalVectorStore(path, embedding_dimension=2)
    # file still valid and unchanged
    store2 = LocalVectorStore(path)
    assert store2.embedding_dimension == 3
    assert store2.count_chunks() == 1


def test_invalid_query_vector_rejected(tmp_path: Path) -> None:
    path = tmp_path / "index.json"
    store = LocalVectorStore(path)
    store.upsert_chunk(_chunk("c1"), _l2([1.0, 0.0]), document=_doc())
    with pytest.raises(LocalVectorStoreError):
        store.search([1.0, float("nan")], top_k=1)
    with pytest.raises(LocalVectorStoreError):
        store.search([], top_k=1)


def test_malformed_files_raise_clear_errors(tmp_path: Path) -> None:
    path = tmp_path / "index.json"

    path.write_text("{not-json", encoding="utf-8")
    with pytest.raises(LocalVectorStoreError, match="malformed index JSON"):
        LocalVectorStore(path)

    path.write_text("[]", encoding="utf-8")
    with pytest.raises(LocalVectorStoreError, match="root must be an object"):
        LocalVectorStore(path)

    path.write_text("", encoding="utf-8")
    with pytest.raises(LocalVectorStoreError, match="empty file"):
        LocalVectorStore(path)

    # wrong schema/version
    path.write_text(json.dumps({"schema_version": 999, "sources": {}, "chunks": {}, "embeddings": {}}), encoding="utf-8")
    with pytest.raises(LocalVectorStoreError, match="unsupported schema_version"):
        LocalVectorStore(path)

    # embeddings referencing missing chunk
    bad = {
        "schema_version": 1,
        "embedding_dimension": 2,
        "embedding_model_id": None,
        "index_version": None,
        "sources": {},
        "chunks": {},
        "embeddings": {"c1": [1.0, 0.0]},
    }
    path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(LocalVectorStoreError, match="missing chunk"):
        LocalVectorStore(path)


def test_top_k_zero_returns_empty(tmp_path: Path) -> None:
    path = tmp_path / "index.json"
    store = LocalVectorStore(path)
    store.upsert_chunk(_chunk("c1"), _l2([1.0, 0.0]), document=_doc())
    assert store.search(_l2([1.0, 0.0]), top_k=0) == []
    assert store.search(_l2([1.0, 0.0]), top_k=-1) == []


def test_atomic_write_produces_json_file(tmp_path: Path) -> None:
    path = tmp_path / "index.json"
    store = LocalVectorStore(path)
    store.upsert_chunk(_chunk("c1"), _l2([1.0, 0.0]), document=_doc())
    # file is valid json and readable
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["schema_version"] == 1
    assert "c1" in data["chunks"]
    # no leftover temp files
    leftovers = [p for p in tmp_path.iterdir() if p.name != "index.json"]
    assert leftovers == []

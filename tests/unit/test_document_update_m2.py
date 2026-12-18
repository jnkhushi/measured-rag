"""M2: a document update replaces that document's indexed chunks.

Chunk ids are positional ("<doc>::chunk-<i>"). Before the fix, an update that
produced fewer chunks overwrote only the low-numbered ids, so the old
version's remaining chunks stayed indexed and searchable while the registry
listed only the new ones. These tests use isolated temp directories, the
deterministic HashingEmbedder, and no protected data.
"""

from __future__ import annotations

import json
import multiprocessing as mp
from pathlib import Path

import pytest

from measured_rag.chunking.fixed import FixedSizeChunker
from measured_rag.document_registry import DocumentRegistry
from measured_rag.document_upload import DocumentUploadService
from measured_rag.domain.entities import Document
from measured_rag.indexing.local_store import LocalVectorStore
from measured_rag.journal import JournalStore

CTX = mp.get_context("spawn")
WAIT = 60.0


def _text_with_chunks(target: int, word: str) -> str:
    """Deterministic text that the service's chunker splits into exactly *target* chunks."""
    chunker = FixedSizeChunker()
    for n in range(1, 2000):
        text = (f"{word} sentence number {n % 7} about retention. ") * n
        if len(chunker.chunk(Document(id="probe", content=text))) == target:
            return text
    raise AssertionError(f"no text found producing {target} chunks")


def _service(tmp: Path) -> DocumentUploadService:
    storage = tmp / "storage"
    storage.mkdir(exist_ok=True)
    return DocumentUploadService(
        storage_root=storage,
        index=LocalVectorStore(path=tmp / "index.json"),
        registry=DocumentRegistry(tmp / "registry.json"),
        lock_timeout=10,
    )


def _put(service: DocumentUploadService, name: str, text: str):
    (service.storage_root / name).write_text(text, encoding="utf-8")
    return service.upload(name)


def _persisted(tmp: Path) -> dict:
    """Exact persisted index content and registry documents."""
    idx = json.loads((tmp / "index.json").read_text(encoding="utf-8"))
    reg = json.loads((tmp / "registry.json").read_text(encoding="utf-8"))
    return {
        "sources": idx["sources"],
        "chunks": idx["chunks"],
        "embeddings": idx["embeddings"],
        "registry": reg["documents"],
    }


def _doc_chunks(state: dict, doc_id: str) -> dict[str, dict]:
    return {cid: c for cid, c in state["chunks"].items() if c["document_id"] == doc_id}


def _other_doc_view(state: dict, doc_id: str) -> dict:
    """Everything belonging to *doc_id* (chunks, embeddings, source, record)."""
    chunks = _doc_chunks(state, doc_id)
    return {
        "chunks": chunks,
        "embeddings": {cid: state["embeddings"][cid] for cid in chunks},
        "source": state["sources"].get(doc_id),
        "record": state["registry"].get(doc_id),
    }


def _assert_consistent(state: dict, doc_id: str, expected_ids: set[str]) -> None:
    chunks = _doc_chunks(state, doc_id)
    assert set(chunks) == expected_ids
    assert set(state["registry"][doc_id]["chunk_ids"]) == expected_ids
    assert all(cid in state["embeddings"] for cid in expected_ids)
    # No embedding is left without its chunk.
    assert set(state["embeddings"]) == set(state["chunks"])


@pytest.fixture
def texts():
    return {
        "long": _text_with_chunks(14, "original"),
        "short": _text_with_chunks(1, "replacement"),
        "medium": _text_with_chunks(3, "medium"),
        "longer": _text_with_chunks(6, "expanded"),
        "other": _text_with_chunks(4, "unrelated"),
    }


# ---------------------------------------------------------------- Test 1


def test_shrinking_update_replaces_all_chunks(tmp_path, texts):
    svc = _service(tmp_path)
    other = _put(svc, "other.txt", texts["other"])
    r1 = _put(svc, "doc.txt", texts["long"])
    assert (r1.action, r1.chunk_count) == ("new", 14)
    before = _persisted(tmp_path)
    old_ids = set(_doc_chunks(before, r1.document_id))
    assert len(old_ids) == 14
    other_before = _other_doc_view(before, other.document_id)

    r2 = _put(svc, "doc.txt", texts["short"])
    assert (r2.action, r2.version, r2.chunk_count, r2.document_id) == ("updated", 2, 1, r1.document_id)

    after = _persisted(tmp_path)
    new_ids = {f"{r1.document_id}::chunk-0"}
    _assert_consistent(after, r1.document_id, new_ids)
    stale = old_ids - new_ids
    assert len(stale) == 13
    assert not stale & set(after["chunks"]) and not stale & set(after["embeddings"])
    only = after["chunks"][f"{r1.document_id}::chunk-0"]
    assert only["text"] in texts["short"] and only["metadata"]["document_version"] == "2"
    assert _other_doc_view(after, other.document_id) == other_before

    # A fresh reader sees the same: nothing stale is retrievable.
    store = LocalVectorStore(path=tmp_path / "index.json")
    assert {c["id"] for c in store.all_chunks() if c["document_id"] == r1.document_id} == new_ids


# ---------------------------------------------------------------- Test 2


def test_growing_update_keeps_only_new_version_chunks(tmp_path, texts):
    svc = _service(tmp_path)
    other = _put(svc, "other.txt", texts["other"])
    r1 = _put(svc, "doc.txt", texts["medium"])
    assert r1.chunk_count == 3
    other_before = _other_doc_view(_persisted(tmp_path), other.document_id)

    r2 = _put(svc, "doc.txt", texts["longer"])
    assert (r2.action, r2.chunk_count) == ("updated", 6)
    after = _persisted(tmp_path)
    expected = {f"{r1.document_id}::chunk-{i}" for i in range(6)}
    _assert_consistent(after, r1.document_id, expected)
    assert all(c["metadata"]["document_version"] == "2" for c in _doc_chunks(after, r1.document_id).values())
    assert all(c["text"] in texts["longer"] for c in _doc_chunks(after, r1.document_id).values())
    assert _other_doc_view(after, other.document_id) == other_before


# ---------------------------------------------------------------- Test 3


class _Boom(RuntimeError):
    pass


@pytest.mark.parametrize("fail_at", ["after_removal", "mid_insert", "registry"])
def test_failed_update_restores_complete_original_state(tmp_path, texts, fail_at):
    svc = _service(tmp_path)
    _put(svc, "other.txt", texts["other"])
    r1 = _put(svc, "doc.txt", texts["long"])
    original = _persisted(tmp_path)

    if fail_at == "after_removal":
        def fail(*a, **k):
            raise _Boom("upsert_document failed")
        svc.index.upsert_document = fail
    elif fail_at == "mid_insert":
        real, calls = svc.index.upsert_chunk, {"n": 0}

        def fail(*a, **k):
            calls["n"] += 1
            if calls["n"] == 2:
                raise _Boom("chunk insert failed")
            return real(*a, **k)
        svc.index.upsert_chunk = fail
    else:
        def fail(*a, **k):
            raise _Boom("registry write failed")
        svc.registry.replace_document_state = fail

    r2 = _put(svc, "doc.txt", texts["medium"])
    assert r2.valid is False and r2.action == "error"
    # The failure left a partial replacement on disk and an unresolved entry...
    assert _persisted(tmp_path) != original
    assert JournalStore(svc.journal.path).load().entries[-1].state == "prepared"

    # ...which the next transaction (here a restart) rolls back exactly.
    _service(tmp_path)
    restored = _persisted(tmp_path)
    assert restored == original
    _assert_consistent(restored, r1.document_id, set(_doc_chunks(original, r1.document_id)))
    states = [e.state for e in JournalStore(svc.journal.path).load().entries]
    assert states[-2:] == ["prepared", "rolled_back"]


# ---------------------------------------------------------------- Test 4


def _interrupted_update_worker(tmp: str, filename: str, partial_evt) -> None:
    """Update that is killed after the old chunks are gone and 2 new ones are written."""
    svc = _service(Path(tmp))
    real, calls = svc.index.upsert_chunk, {"n": 0}

    def upsert_then_hang(*a, **k):
        real(*a, **k)
        calls["n"] += 1
        if calls["n"] == 2:
            partial_evt.set()
            while True:  # the parent kills this process here
                pass

    svc.index.upsert_chunk = upsert_then_hang
    svc.upload(filename)


def test_recovery_after_killed_replacement_is_all_or_nothing(tmp_path, texts):
    svc = _service(tmp_path)
    other = _put(svc, "other.txt", texts["other"])
    r1 = _put(svc, "doc.txt", texts["long"])
    original = _persisted(tmp_path)
    old_ids = set(_doc_chunks(original, r1.document_id))
    (svc.storage_root / "doc.txt").write_text(texts["medium"], encoding="utf-8")

    partial = CTX.Event()
    proc = CTX.Process(target=_interrupted_update_worker, args=(str(tmp_path), "doc.txt", partial), daemon=True)
    proc.start()
    try:
        assert partial.wait(WAIT), "worker never reached the interruption point"
        proc.kill()
        proc.join(WAIT)
    finally:
        if proc.is_alive():
            proc.kill()
            proc.join(WAIT)

    # On disk now: old chunks removed, only 2 of 3 new chunks, registry still v1.
    crashed = _persisted(tmp_path)
    mixed_ids = set(_doc_chunks(crashed, r1.document_id))
    assert mixed_ids != old_ids and len(mixed_ids) == 2
    assert crashed["registry"][r1.document_id]["version"] == 1

    # Restart: recovery restores one consistent state - exactly the original.
    _service(tmp_path)
    recovered = _persisted(tmp_path)
    assert recovered == original
    _assert_consistent(recovered, r1.document_id, old_ids)
    assert _other_doc_view(recovered, other.document_id) == _other_doc_view(original, other.document_id)

    # Re-running the update now completes cleanly with only the new chunks.
    r2 = _service(tmp_path).upload("doc.txt")
    assert (r2.action, r2.version, r2.chunk_count) == ("updated", 2, 3)
    _assert_consistent(_persisted(tmp_path), r1.document_id, {f"{r1.document_id}::chunk-{i}" for i in range(3)})


def test_repeated_recovery_after_replacement_does_not_revert_it(tmp_path, texts):
    svc = _service(tmp_path)
    r1 = _put(svc, "doc.txt", texts["long"])
    svc.registry.replace_document_state = lambda *a, **k: (_ for _ in ()).throw(_Boom("fail once"))
    _put(svc, "doc.txt", texts["short"])  # fails, left PREPARED
    svc2 = _service(tmp_path)  # rolls back
    r2 = _put(svc2, "doc.txt", texts["short"])
    assert (r2.action, r2.chunk_count) == ("updated", 1)
    committed = _persisted(tmp_path)
    svc2.recover()
    _service(tmp_path).recover()
    assert _persisted(tmp_path) == committed
    _assert_consistent(committed, r1.document_id, {f"{r1.document_id}::chunk-0"})

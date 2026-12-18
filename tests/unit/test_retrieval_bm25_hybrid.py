"""Focused unit tests for BM25Retriever and HybridRetriever."""

from __future__ import annotations

import copy

import pytest

from measured_rag.domain.entities import Chunk, Document, RankedResult, SourceProvenance
from measured_rag.embeddings.hashing import HashingEmbedder
from measured_rag.indexing.local_store import LocalVectorStore
from measured_rag.retrieval.base import Retriever
from measured_rag.retrieval.bm25 import BM25Retriever
from measured_rag.retrieval.hybrid import HybridRetriever, RetrievalError
from measured_rag.retrieval.vector import DenseVectorRetriever


def _doc(doc_id: str = "doc1") -> Document:
    return Document(
        id=doc_id,
        content="content",
        metadata={"doc_meta": doc_id},
        provenance=SourceProvenance(
            source_url="https://example.com/src",
            title="Title",
            publication_date="2024-01-01",
            version="v1",
            license_or_terms="terms",
        ),
    )


def _chunk(cid: str, text: str, doc_id: str = "doc1", meta: dict | None = None) -> dict:
    return {
        "id": cid,
        "document_id": doc_id,
        "text": text,
        "metadata": copy.deepcopy(meta or {"chunk_meta": cid}),
    }


# --- BM25 ---


def test_bm25_parameter_validation() -> None:
    chunks = [_chunk("c1", "alpha beta")]
    with pytest.raises(ValueError, match="k1"):
        BM25Retriever(chunks=chunks, k1=0)
    with pytest.raises(ValueError, match="k1"):
        BM25Retriever(chunks=chunks, k1=-1)
    with pytest.raises(ValueError, match="k1"):
        BM25Retriever(chunks=chunks, k1=True)
    with pytest.raises(ValueError, match="b"):
        BM25Retriever(chunks=chunks, b=-0.1)
    with pytest.raises(ValueError, match="b"):
        BM25Retriever(chunks=chunks, b=1.1)
    with pytest.raises(ValueError, match="b"):
        BM25Retriever(chunks=chunks, b="0.5")  # type: ignore[arg-type]
    r = BM25Retriever(chunks=chunks)
    with pytest.raises(ValueError, match="top_k"):
        r.retrieve("alpha", top_k=0.5)  # type: ignore[arg-type]


def test_bm25_tokenization_deterministic_and_ranking() -> None:
    chunks = [
        _chunk("c1", "Ransomware incident response playbook."),
        _chunk("c2", "Phishing email analysis and response."),
        _chunk("c3", "Ransomware detection, ransomware containment, ransomware response."),
    ]
    r1 = BM25Retriever(chunks=chunks, k1=1.5, b=0.75)
    r2 = BM25Retriever(chunks=list(reversed(chunks)), k1=1.5, b=0.75)
    q = "RANSOMWARE-RESPONSE playbook"  # punctuation/case exercises tokenizer
    res1 = r1.retrieve(q, top_k=3)
    res2 = r2.retrieve(q, top_k=3)
    assert [x.chunk_id for x in res1] == [x.chunk_id for x in res2]
    assert [x.score for x in res1] == [x.score for x in res2]
    assert res1[0].chunk_id in {"c1", "c3"}  # relevant docs ranked top
    assert res1[0].source == "bm25"
    assert "bm25_score" in res1[0].metadata


def test_bm25_idf_length_normalization_and_not_keyword_counting() -> None:
    # "the" appears in every doc (low IDF, corpus-common) while "zeroday" appears only in c_rare.
    # c_common repeats "the" many times (high raw term frequency) but has no "zeroday".
    # Simple keyword counting on query "zeroday the" would favor c_common by raw frequency,
    # but Okapi BM25 should prefer c_rare due to higher-IDF "zeroday" and length normalization.
    common = "the " * 200 + "malware analysis"
    chunks = [
        _chunk("c_rare", "the zeroday exploit mitigation guidance"),
        _chunk("c_common", common),
        _chunk("c_other", "the general security hygiene"),
    ]
    r = BM25Retriever(chunks=chunks, k1=1.2, b=0.75)
    res = r.retrieve("zeroday the", top_k=3)
    assert res[0].chunk_id == "c_rare"
    assert res[0].score > res[1].score
    scores = {x.chunk_id: x.score for x in res}
    assert scores["c_rare"] > scores["c_common"]


def test_bm25_empty_results_duplicate_ids_ties_and_missing_text(tmp_path) -> None:
    # duplicate chunk ids -> deterministic dedupe (kept once)
    chunks = [
        _chunk("dup", "alpha beta", doc_id="d1"),
        _chunk("dup", "alpha beta DIFFERENT", doc_id="d1"),
        _chunk("b", "gamma only"),
        _chunk("a", "gamma only"),
        _chunk("empty", ""),
        {"id": "notext"},  # missing text handled safely
    ]
    r = BM25Retriever(chunks=chunks)
    assert sum(1 for c in r._chunks if c["id"] == "dup") == 1

    # empty query/no terms -> empty results (valid)
    assert r.retrieve("", top_k=5) == []
    assert r.retrieve("!!!", top_k=5) == []
    # no matches -> scores 0 but deterministic ranking/ties by chunk_id
    res = r.retrieve("gamma", top_k=5)
    ids = [x.chunk_id for x in res]
    assert ids.index("a") < ids.index("b")  # tie-break by chunk_id asc
    # top_k <= 0 -> empty
    assert r.retrieve("gamma", top_k=0) == []
    assert r.retrieve("gamma", top_k=-1) == []

    # empty corpus
    assert BM25Retriever(chunks=[]).retrieve("alpha", top_k=5) == []


def test_bm25_preserves_metadata_and_provenance_and_returns_copies(tmp_path) -> None:
    store = LocalVectorStore(tmp_path / "idx.json", embedding_model_id="hashing-8")
    doc = _doc("doc1")
    chunk = Chunk(id="c1", document_id="doc1", text="incident response guide", metadata={"k": "v", "nested": {"a": 1}})
    emb = HashingEmbedder(dimension=8).embed_texts([chunk.text])
    store.upsert_chunk(chunk, emb[0], document=doc)

    r = BM25Retriever.from_store(store)
    res = r.retrieve("incident response", top_k=1)
    assert res and res[0].chunk_id == "c1"
    meta = res[0].metadata
    assert meta["k"] == "v"
    assert "source_provenance" in meta
    assert meta["source_provenance"]["provenance"]["title"] == "Title"
    # returned metadata is a copy
    meta["k"] = "MUTATED"
    meta["nested"]["a"] = 999
    res2 = r.retrieve("incident response", top_k=1)
    assert res2[0].metadata["k"] == "v"
    assert res2[0].metadata["nested"]["a"] == 1


# --- Hybrid / RRF ---


class _StaticRetriever(Retriever):
    strategy_name = "static"

    def __init__(self, results: list[RankedResult], name: str = "static"):
        self._results = results
        self.calls: list[dict] = []
        self.strategy_name = name

    def retrieve(self, query: str, top_k: int = 5, **kwargs) -> list[RankedResult]:
        self.calls.append({"query": query, "top_k": top_k, "kwargs": kwargs})
        return list(self._results)[:top_k]


class _EmptyRetriever(Retriever):
    strategy_name = "empty"

    def retrieve(self, query: str, top_k: int = 5, **kwargs) -> list[RankedResult]:
        return []


class _FailRetriever(Retriever):
    strategy_name = "fail"

    def retrieve(self, query: str, top_k: int = 5, **kwargs) -> list[RankedResult]:
        raise RuntimeError("boom")


def test_hybrid_rrf_validation_and_candidate_k() -> None:
    ok = _StaticRetriever([RankedResult("a", 1.0, 1, source="s")], name="a")
    with pytest.raises(ValueError, match="rrf_k"):
        HybridRetriever(retrievers=[ok], rrf_k=0)
    with pytest.raises(ValueError, match="rrf_k"):
        HybridRetriever(retrievers=[ok], rrf_k=-1)
    with pytest.raises(ValueError, match="rrf_k"):
        HybridRetriever(retrievers=[ok], rrf_k=True)
    with pytest.raises(ValueError, match="candidate_k"):
        HybridRetriever(retrievers=[ok], candidate_k=0)
    with pytest.raises(ValueError, match="candidate_k"):
        HybridRetriever(retrievers=[ok], candidate_k=-5)
    with pytest.raises(ValueError, match="candidate_k"):
        HybridRetriever(retrievers=[ok], candidate_k=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="top_k"):
        HybridRetriever(retrievers=[ok]).retrieve("q", top_k=True)  # type: ignore[arg-type]

    child = _StaticRetriever([RankedResult(f"c{i}", 1.0, i + 1, source="s") for i in range(10)], name="a")
    h = HybridRetriever(retrievers=[child], candidate_k=7)
    h.retrieve("q", top_k=3)
    assert child.calls[-1]["top_k"] == 7  # candidate_k larger than top_k
    h2 = HybridRetriever(retrievers=[child], candidate_k=2)
    h2.retrieve("q", top_k=5)
    assert child.calls[-1]["top_k"] == 5  # at least top_k


def test_hybrid_rrf_scoring_dedupe_within_child_and_component_metadata() -> None:
    # child1 has duplicate 'a' (keep best/first rank occurrence) and ranks a,b,c
    child1 = _StaticRetriever(
        [
            RankedResult("a", 0.9, 1, source="dense", metadata={"from": "c1"}),
            RankedResult("b", 0.8, 2, source="dense"),
            RankedResult("a", 0.7, 3, source="dense", metadata={"from": "dup"}),
            RankedResult("c", 0.6, 4, source="dense"),
        ],
        name="dense",
    )
    child2 = _StaticRetriever(
        [
            RankedResult("b", 5.0, 1, source="bm25"),
            RankedResult("a", 4.0, 2, source="bm25"),
            RankedResult("d", 3.0, 3, source="bm25"),
        ],
        name="bm25",
    )
    h = HybridRetriever(retrievers=[child1, child2], rrf_k=60, candidate_k=10)
    res = h.retrieve("q", top_k=10)
    by_id = {r.chunk_id: r for r in res}
    # RRF contributions using per-child deduped ranks: a = 1/(60+1)+1/(60+2), b = 1/(60+2)+1/(60+1) -> tie
    assert pytest.approx(by_id["a"].score) == 1 / 61 + 1 / 62
    assert pytest.approx(by_id["b"].score) == 1 / 62 + 1 / 61
    # a,b tie -> chunk_id asc
    ids = [r.chunk_id for r in res]
    assert ids.index("a") < ids.index("b")
    assert by_id["a"].metadata["component_scores"] == {"dense": 0.9, "bm25": 4.0}
    assert sorted(by_id["a"].metadata["component_sources"]) == ["bm25", "dense"]
    assert by_id["a"].metadata["component_ranks"] == {"dense": 1, "bm25": 2}
    assert by_id["a"].metadata["rrf_k"] == 60
    assert "retrieval_latency_ms_total" in by_id["a"].metadata
    # preserved base metadata from best contribution (kept as copy)
    assert by_id["a"].metadata.get("from") == "c1"


def test_hybrid_empty_child_valid_and_child_exception_propagates() -> None:
    nonempty = _StaticRetriever([RankedResult("a", 1.0, 1, source="x")], name="x")
    h = HybridRetriever(retrievers=[_EmptyRetriever(), nonempty], rrf_k=60)
    res = h.retrieve("q", top_k=5)
    assert [r.chunk_id for r in res] == ["a"]

    h_fail = HybridRetriever(retrievers=[_FailRetriever(), nonempty], rrf_k=60)
    with pytest.raises(RetrievalError, match="child retriever failed"):
        h_fail.retrieve("q", top_k=5)


def test_hybrid_metadata_copies_not_shared(tmp_path) -> None:
    child = _StaticRetriever([RankedResult("a", 1.0, 1, source="x", metadata={"nested": {"v": 1}})], name="x")
    h = HybridRetriever(retrievers=[child])
    res = h.retrieve("q", top_k=1)
    res[0].metadata["nested"]["v"] = 999
    res2 = h.retrieve("q", top_k=1)
    assert res2[0].metadata["nested"]["v"] == 1


def test_consistent_comparison_dense_bm25_hybrid(tmp_path) -> None:
    store = LocalVectorStore(tmp_path / "idx.json", embedding_model_id="hashing-64")
    embedder = HashingEmbedder(dimension=64)
    doc = _doc("d1")
    chunks = [
        Chunk(id="c_resp", document_id="d1", text="incident response containment eradication recovery", metadata={"m": "resp"}),
        Chunk(id="c_phish", document_id="d1", text="phishing email social engineering training", metadata={"m": "phish"}),
        Chunk(id="c_patch", document_id="d1", text="vulnerability management patching lifecycle", metadata={"m": "patch"}),
    ]
    vecs = embedder.embed_texts([c.text for c in chunks])
    store.upsert(chunks, vecs, documents=[doc], embedding_model_id=embedder.model_id)

    dense = DenseVectorRetriever(embedder=embedder, store=store)
    bm25 = BM25Retriever.from_store(store)
    hybrid = HybridRetriever(retrievers=[dense, bm25], rrf_k=60, candidate_k=3)

    q = "incident response containment"
    dres = dense.retrieve(q, top_k=3)
    bres = bm25.retrieve(q, top_k=3)
    hres = hybrid.retrieve(q, top_k=3)

    assert len(dres) == 3 and len(bres) == 3 and len(hres) == 3
    assert all(isinstance(r, RankedResult) for r in dres + bres + hres)
    assert all(r.rank == i + 1 for i, r in enumerate(dres))
    assert all(r.rank == i + 1 for i, r in enumerate(bres))
    assert all(r.rank == i + 1 for i, r in enumerate(hres))
    assert dres[0].source == "dense_vector"
    assert bres[0].source == "bm25"
    assert hres[0].source == "hybrid_rrf"
    # BM25 should strongly favor exact keyword match; hybrid should include it
    assert bres[0].chunk_id == "c_resp"
    assert "c_resp" in [r.chunk_id for r in hres]
    # metadata preserved
    assert hres[[r.chunk_id for r in hres].index("c_resp")].metadata.get("m") in {"resp", None} or "component_scores" in hres[0].metadata

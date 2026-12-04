"""Unit tests for HashingEmbedder (deterministic local fallback)."""

from __future__ import annotations

import math

import pytest

from measured_rag.embeddings.hashing import HashingEmbedder


def _l2_norm(vec: list[float]) -> float:
    return math.sqrt(sum(v * v for v in vec))


def test_default_and_custom_dimensions() -> None:
    default = HashingEmbedder()
    custom = HashingEmbedder(dimension=64)
    assert default.dimension == 384
    assert custom.dimension == 64
    assert len(default.embed_texts(["alpha"])[0]) == 384
    assert len(custom.embed_texts(["alpha"])[0]) == 64


@pytest.mark.parametrize("bad_dim", [0, -1, -128, True, False, 1.5, "384", None])
def test_invalid_dimensions_raise_value_error(bad_dim: object) -> None:
    with pytest.raises(ValueError, match="dimension must be a positive integer"):
        HashingEmbedder(dimension=bad_dim)  # type: ignore[arg-type]


def test_deterministic_output_for_identical_input() -> None:
    emb1 = HashingEmbedder(dimension=128)
    emb2 = HashingEmbedder(dimension=128)
    text = "CVE-2024-0001 buffer overflow mitigation"
    assert emb1.embed_texts([text])[0] == emb2.embed_texts([text])[0]
    assert emb1.embed_query(text) == emb2.embed_query(text)


def test_correct_vector_dimensions_batch() -> None:
    emb = HashingEmbedder(dimension=96)
    vecs = emb.embed_texts(["one", "two words", "three short tokens"])
    assert len(vecs) == 3
    assert all(len(v) == 96 for v in vecs)


def test_l2_normalization_when_enabled() -> None:
    emb = HashingEmbedder(dimension=128, normalize=True)
    for text in ["incident response", "nist csf", "x", ""]:
        vec = emb.embed_texts([text])[0]
        assert math.isclose(_l2_norm(vec), 1.0, rel_tol=1e-9, abs_tol=1e-9)


def test_batch_embedding_and_empty_input() -> None:
    emb = HashingEmbedder(dimension=64)
    texts = ["alpha", "beta", "gamma"]
    batch = emb.embed_texts(texts)
    assert len(batch) == 3
    for text, vec in zip(texts, batch, strict=True):
        assert vec == emb.embed_query(text)
    assert emb.embed_texts([]) == []


def test_model_id() -> None:
    assert HashingEmbedder().model_id == "hashing-384"
    assert HashingEmbedder(dimension=64).model_id == "hashing-64"


def test_cache_safety_returned_vectors_not_mutable_into_cache() -> None:
    emb = HashingEmbedder(dimension=32)
    text = "cached text"
    first = emb.embed_texts([text])[0]
    original = list(first)
    first[0] = 999.0
    first.append(123.0)

    second = emb.embed_texts([text])[0]
    assert second == original
    assert len(second) == 32

    again = emb.embed_query(text)
    assert again == original
    again[1] = -777.0
    assert emb.embed_texts([text])[0] == original

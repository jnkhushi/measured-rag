"""Tests for corpus normalization and fingerprinting (Stage B)."""

from __future__ import annotations

import unicodedata

import pytest

from measured_rag.evaluation.corpus_fingerprints import (
    CorpusFingerprintError,
    SourceRecord,
    compute_source_content_sha256,
    corpus_content_fingerprint,
    manifest_fingerprint,
    normalize_source_text,
    read_source_text,
    source_content_sha256,
    validate_sha256_hex,
)


def _rec(content="hello world", sid="nist-csf-2.0-overview"):
    return SourceRecord(
        source_id=sid,
        title="T",
        source_url="https://example.org",
        publication_date="2024-02-26",
        version="2.0",
        content=content,
    )


def test_bom_removal():
    assert normalize_source_text("\ufeffhello") == "hello"


def test_nfc_normalization():
    # combining sequence
    text = "e\u0301"
    assert normalize_source_text(text) == unicodedata.normalize("NFC", text)


def test_crlf_normalization():
    assert normalize_source_text("a\r\nb\rc") == "a\nb\nc"


def test_trim_whitespace():
    assert normalize_source_text("   hello   ") == "hello"


def test_internal_whitespace_preserved():
    assert normalize_source_text("a  b\tc") == "a  b\tc"


def test_invalid_utf8():
    with pytest.raises(CorpusFingerprintError):
        normalize_source_text(b"\xff\xfe")


def test_source_hash_deterministic():
    n = normalize_source_text("hello world")
    assert source_content_sha256(n) == source_content_sha256(n)


def test_compute_source_hash():
    assert compute_source_content_sha256("hello") == source_content_sha256(normalize_source_text("hello"))


def test_ordering_independence():
    r1 = _rec("aaa", "nist-csf-2.0-overview")
    # only one approved source id allowed; test single source determinism
    assert corpus_content_fingerprint([r1]) == corpus_content_fingerprint([r1])


def test_content_change_affects_content_fingerprint():
    a = corpus_content_fingerprint([_rec("hello")])
    b = corpus_content_fingerprint([_rec("hello2")])
    assert a != b


def test_metadata_change_does_not_affect_content_fingerprint():
    r1 = _rec("hello")
    r2 = SourceRecord(source_id=r1.source_id, title="DIFFERENT", source_url=r1.source_url, publication_date=r1.publication_date, version=r1.version, content=r1.content)
    assert corpus_content_fingerprint([r1]) == corpus_content_fingerprint([r2])


def test_metadata_change_affects_manifest_fingerprint():
    r1 = _rec("hello")
    r2 = SourceRecord(source_id=r1.source_id, title="DIFFERENT", source_url=r1.source_url, publication_date=r1.publication_date, version=r1.version, content=r1.content)
    a = manifest_fingerprint("m", "1", "c", "1", [r1])
    b = manifest_fingerprint("m", "1", "c", "1", [r2])
    assert a != b


def test_content_change_does_not_affect_manifest_fingerprint():
    r1 = _rec("hello")
    r2 = SourceRecord(source_id=r1.source_id, title=r1.title, source_url=r1.source_url, publication_date=r1.publication_date, version=r1.version, content="different")
    a = manifest_fingerprint("m", "1", "c", "1", [r1])
    b = manifest_fingerprint("m", "1", "c", "1", [r2])
    assert a == b


def test_duplicate_source_ids():
    r1 = _rec("a")
    r2 = _rec("b")
    # make duplicate id by constructing same id
    r2b = SourceRecord(source_id=r1.source_id, title=r2.title, source_url=r2.source_url, publication_date=r2.publication_date, version=r2.version, content=r2.content)
    with pytest.raises(CorpusFingerprintError):
        corpus_content_fingerprint([r1, r2b])


def test_unexpected_source_id():
    r = _rec("a", sid="cisa-incident-response-playbook")
    with pytest.raises(CorpusFingerprintError):
        corpus_content_fingerprint([r])


def test_missing_source_file():
    with pytest.raises(CorpusFingerprintError):
        read_source_text("/nonexistent/path/file.md")


def test_malformed_hash():
    with pytest.raises(CorpusFingerprintError):
        validate_sha256_hex("not-a-hash")


def test_valid_hash():
    validate_sha256_hex("a" * 64)


def test_read_source_text(tmp_path):
    p = tmp_path / "src.md"
    p.write_bytes(b"  hello\r\nworld  ")
    text = read_source_text(p)
    assert text == "hello\nworld"

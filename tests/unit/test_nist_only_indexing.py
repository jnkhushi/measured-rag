from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from measured_rag.embeddings.hashing import HashingEmbedder
from measured_rag.evaluation.corpus_fingerprints import (
    SourceRecord,
    corpus_content_fingerprint,
    manifest_fingerprint,
    normalize_source_text,
    source_content_sha256,
)
from measured_rag.pipeline.nist_only_indexing import (
    NistOnlyIndexError,
    build_nist_only_index,
)


def _make_source(tmp_path: Path, text: str = "NIST source text") -> Path:
    p = tmp_path / "nist_csf_2_overview.md"
    p.write_text(text, encoding="utf-8")
    return p


def _make_manifest(tmp_path: Path, source: Path, **overrides) -> Path:
    normalized = normalize_source_text(source.read_text(encoding="utf-8"))
    content_hash = source_content_sha256(normalized)
    record = SourceRecord(
        source_id="nist-csf-2.0-overview",
        title="NIST CSF 2.0 Overview",
        source_url="https://example.com/nist",
        publication_date="2024-02-26",
        version="2.0",
        content=normalized,
    )
    corpus_fp = corpus_content_fingerprint([record])
    manifest_fp = manifest_fingerprint(
        "nist-only-corpus", "1.0.0", "nist-only", "1.0.0", [record]
    )
    data = {
        "manifest_id": "nist-only-corpus",
        "manifest_version": "1.0.0",
        "corpus_id": "nist-only",
        "corpus_version": "1.0.0",
        "sources": [
            {
                "id": "nist-csf-2.0-overview",
                "title": "NIST CSF 2.0 Overview",
                "source_url": "https://example.com/nist",
                "publication_date": "2024-02-26",
                "version": "2.0",
                "license_or_terms": "Public domain",
                "local_path": source.name,
                "content_sha256": content_hash,
                "corpus_content_fingerprint": corpus_fp,
                "manifest_fingerprint": manifest_fp,
            }
        ],
    }
    data.update(overrides)
    mp = tmp_path / "manifest.yaml"
    mp.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return mp


def test_successful_build(tmp_path: Path):
    source = _make_source(tmp_path)
    manifest = _make_manifest(tmp_path, source)
    index_path = tmp_path / "nist-only-index.json"
    result = build_nist_only_index(
        manifest_path=manifest,
        index_path=index_path,
        source_path=source,
        base_dir=tmp_path,
        embedder=HashingEmbedder(),
    )
    assert index_path.exists()
    assert result["nist_only"] is True
    assert result["document_count"] == 1
    data = json.loads(index_path.read_text(encoding="utf-8"))
    assert data["source_documents"][0]["id"] == "nist-csf-2.0-overview"


def test_no_overwrite_without_rebuild(tmp_path: Path):
    source = _make_source(tmp_path)
    manifest = _make_manifest(tmp_path, source)
    index_path = tmp_path / "nist-only-index.json"
    index_path.write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError):
        build_nist_only_index(manifest_path=manifest, index_path=index_path, source_path=source)


def test_explicit_rebuild(tmp_path: Path):
    source = _make_source(tmp_path)
    manifest = _make_manifest(tmp_path, source)
    index_path = tmp_path / "nist-only-index.json"
    index_path.write_text("{}", encoding="utf-8")
    build_nist_only_index(
        manifest_path=manifest,
        index_path=index_path,
        source_path=source,
        base_dir=tmp_path,
        rebuild=True,
        embedder=HashingEmbedder(),
    )
    data = json.loads(index_path.read_text(encoding="utf-8"))
    assert "sources" in data


def test_unexpected_source_rejected(tmp_path: Path):
    source = _make_source(tmp_path)
    manifest = _make_manifest(tmp_path, source)
    data = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    data["sources"][0]["id"] = "other-source"
    manifest.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(NistOnlyIndexError):
        build_nist_only_index(manifest_path=manifest, index_path=tmp_path / "nist-only-index.json", source_path=source)


def test_duplicate_source_rejected(tmp_path: Path):
    source = _make_source(tmp_path)
    manifest = _make_manifest(tmp_path, source)
    data = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    data["sources"].append(data["sources"][0].copy())
    manifest.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(NistOnlyIndexError):
        build_nist_only_index(manifest_path=manifest, index_path=tmp_path / "nist-only-index.json", source_path=source)


def test_cisa_reference_rejected(tmp_path: Path):
    source = _make_source(tmp_path, text="CISA reference")
    manifest = _make_manifest(tmp_path, source)
    data = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    data["sources"][0]["title"] = "CISA document"
    manifest.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(NistOnlyIndexError):
        build_nist_only_index(manifest_path=manifest, index_path=tmp_path / "nist-only-index.json", source_path=source)


def test_missing_fingerprint_rejected(tmp_path: Path):
    source = _make_source(tmp_path)
    manifest = _make_manifest(tmp_path, source)
    data = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    data["sources"][0]["content_sha256"] = None
    manifest.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(NistOnlyIndexError):
        build_nist_only_index(manifest_path=manifest, index_path=tmp_path / "nist-only-index.json", source_path=source)


def test_malformed_fingerprint_rejected(tmp_path: Path):
    source = _make_source(tmp_path)
    manifest = _make_manifest(tmp_path, source)
    data = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    data["sources"][0]["content_sha256"] = "zzzz"
    manifest.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(NistOnlyIndexError):
        build_nist_only_index(manifest_path=manifest, index_path=tmp_path / "nist-only-index.json", source_path=source)


def test_source_content_mismatch_rejected(tmp_path: Path):
    source = _make_source(tmp_path, text="original")
    manifest = _make_manifest(tmp_path, source)
    source.write_text("changed", encoding="utf-8")
    with pytest.raises(NistOnlyIndexError):
        build_nist_only_index(manifest_path=manifest, index_path=tmp_path / "nist-only-index.json", source_path=source)


def test_source_path_mismatch_rejected(tmp_path: Path):
    source = _make_source(tmp_path)
    manifest = _make_manifest(tmp_path, source)
    other = tmp_path / "other.md"
    other.write_text("other", encoding="utf-8")
    with pytest.raises(NistOnlyIndexError):
        build_nist_only_index(manifest_path=manifest, index_path=tmp_path / "nist-only-index.json", source_path=other)


def test_failed_build_preserves_destination(tmp_path: Path):
    source = _make_source(tmp_path)
    manifest = _make_manifest(tmp_path, source)
    index_path = tmp_path / "nist-only-index.json"
    index_path.write_text("PRESERVED", encoding="utf-8")
    # Force failure by making manifest invalid after creating destination
    data = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    data["sources"][0]["content_sha256"] = "0" * 64
    manifest.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(NistOnlyIndexError):
        build_nist_only_index(
            manifest_path=manifest,
            index_path=index_path,
            source_path=source,
            rebuild=True,
        )
    assert index_path.read_text(encoding="utf-8") == "PRESERVED"


def test_wrong_index_filename_rejected(tmp_path: Path):
    source = _make_source(tmp_path)
    manifest = _make_manifest(tmp_path, source)
    with pytest.raises(NistOnlyIndexError):
        build_nist_only_index(
            manifest_path=manifest,
            index_path=tmp_path / "other-index.json",
            source_path=source,
        )
def test_cisa_reference_in_manifest_body_rejected(tmp_path: Path):
    source = _make_source(tmp_path)
    manifest = _make_manifest(tmp_path, source)
    data = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    data["notes"] = "Includes CISA guidance"
    manifest.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(NistOnlyIndexError):
        build_nist_only_index(
            manifest_path=manifest,
            index_path=tmp_path / "nist-only-index.json",
            source_path=source,
            base_dir=tmp_path,
        )

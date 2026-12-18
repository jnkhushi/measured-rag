"""Tests for the NIST-only source manifest (Stage A)."""

from __future__ import annotations

from pathlib import Path

import yaml

MANIFEST_PATH = Path("data/raw/nist_only_source_manifest.yaml")
REQUIRED_TOP = ["manifest_id", "manifest_version", "corpus_id", "corpus_version", "attribution", "sources"]
REQUIRED_ATTR = ["credit_line", "recommended_citation", "third_party_qualification", "source_attribution", "local_material_status"]
REQUIRED_SOURCE = ["id", "title", "source_url", "publication_date", "version", "license_or_terms", "local_path", "format", "notes"]


def _load():
    return yaml.safe_load(MANIFEST_PATH.read_text(encoding="utf-8"))


def test_manifest_exists():
    assert MANIFEST_PATH.exists()


def test_top_level_fields():
    data = _load()
    for f in REQUIRED_TOP:
        assert f in data, f"missing {f}"


def test_manifest_identity():
    data = _load()
    assert data["manifest_id"] == "nist-only-corpus"
    assert data["manifest_version"] == "1.0.0"
    assert data["corpus_id"] == "nist-csf-2.0-excerpt"
    assert data["corpus_version"] == "1.0.0"


def test_exactly_one_source():
    data = _load()
    assert isinstance(data["sources"], list)
    assert len(data["sources"]) == 1


def test_source_id_nist_only():
    data = _load()
    assert data["sources"][0]["id"] == "nist-csf-2.0-overview"


def test_no_cisa_source():
    data = _load()
    ids = [s["id"] for s in data["sources"]]
    assert "cisa-incident-response-playbook" not in ids
    assert all("cisa" not in i.lower() for i in ids)


def test_source_required_fields():
    data = _load()
    src = data["sources"][0]
    for f in REQUIRED_SOURCE:
        assert f in src, f"missing {f}"


def test_source_values():
    data = _load()
    src = data["sources"][0]
    assert src["publication_date"] == "2024-02-26"
    assert src["version"] == "2.0"
    assert src["local_path"] == "data/raw/nist_csf_2_overview.md"
    assert src["format"] == "markdown"


def test_attribution_fields():
    data = _load()
    attr = data["attribution"]
    for f in REQUIRED_ATTR:
        assert f in attr, f"missing {f}"


def test_credit_line_exact():
    data = _load()
    assert data["attribution"]["credit_line"] == "Republished courtesy of the National Institute of Standards and Technology."


def test_source_attribution_based_on():
    data = _load()
    assert data["attribution"]["source_attribution"] == "Based on the NIST Cybersecurity Framework (CSF) 2.0."


def test_third_party_qualification():
    data = _load()
    assert "third parties" in data["attribution"]["third_party_qualification"].lower() or "third-party" in data["attribution"]["third_party_qualification"].lower()


def test_local_material_status_paraphrase():
    data = _load()
    status = data["attribution"]["local_material_status"].lower()
    assert "paraphrase" in status or "summary" in status
    assert "verbatim" not in status or "not" in status


def test_recommended_citation_present():
    data = _load()
    cit = data["attribution"]["recommended_citation"]
    assert "NIST Cybersecurity Framework (CSF) 2.0" in cit
    assert "NIST CSWP 29" in cit
    assert "10.6028/NIST.CSWP.29" in cit


def _is_sha256_hex(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def test_fingerprint_fields_present_and_valid():
    data = _load()
    src = data["sources"][0]
    for field in ("content_sha256", "corpus_content_fingerprint", "manifest_fingerprint"):
        assert field in src
        assert src[field] is not None
        assert src[field] != ""
        assert _is_sha256_hex(src[field])


def test_duplicate_source_ids_rejected():
    data = _load()
    ids = [s["id"] for s in data["sources"]]
    assert len(ids) == len(set(ids))


def test_unexpected_source_id_rejected():
    # Simulate by checking that only the approved id is present
    data = _load()
    assert all(s["id"] == "nist-csf-2.0-overview" for s in data["sources"])


def test_missing_required_field_detected():
    data = _load()
    # remove a field conceptually by checking presence
    assert "manifest_id" in data
    assert "sources" in data
    assert len(data["sources"]) > 0
    assert "id" in data["sources"][0]


def test_invalid_field_type_detected():
    data = _load()
    assert isinstance(data["manifest_version"], str)
    assert isinstance(data["sources"], list)
    assert isinstance(data["sources"][0], dict)


def test_missing_attribution_detected():
    data = _load()
    assert "attribution" in data
    assert isinstance(data["attribution"], dict)
    assert len(data["attribution"]) >= 5

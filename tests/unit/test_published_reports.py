"""Published NIST-only evaluation reports: pins, sanitization and fail-closed loading."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import re
from pathlib import Path

import pytest
import yaml

from measured_rag.published_reports import (
    PublishedReportsError,
    load_published_reports,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG = REPO_ROOT / "configs" / "deploy" / "public_reports.yaml"
LOCAL_PATH_RE = re.compile(r"\b[A-Za-z]:[\\/]|\\\\[^\\\s\"]+\\|/(?:home|Users)/|AppData", re.I)


def _load_script():
    spec = importlib.util.spec_from_file_location("publish_reports", REPO_ROOT / "scripts" / "publish_reports.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --- the committed, published reports -----------------------------------------


def test_published_reports_load_and_match_pins():
    pub = load_published_reports()
    assert set(pub.reports) == {"retrieval_eval", "ablation", "reliability_initial", "reliability_postfix"}
    for rep in pub.reports.values():
        assert _sha((REPO_ROOT / rep.path).read_bytes()) == rep.sha256
        assert rep.path.startswith("data/published/")
        assert rep.note, "every published report carries an explanatory note"
    assert pub.reports["retrieval_eval"].data["snapshot_id"] == "nist-only-snapshot-v1"
    assert len(pub.reports["ablation"].data) == 972
    for rid in ("reliability_initial", "reliability_postfix"):
        assert pub.reports[rid].data["dataset"]["dataset_id"] == "nist-only-reliability-v1"


def _public_demo_yaml() -> dict:
    # Read directly: the published reports must agree with the public-demo pins
    # whatever line endings this checkout gave the (separately pinned) manifest.
    return yaml.safe_load((REPO_ROOT / "configs" / "deploy" / "public_demo.yaml").read_text(encoding="utf-8"))


def test_published_sources_match_public_demo_corpus():
    pub = load_published_reports()
    demo = _public_demo_yaml()
    assert pub.approved_source_ids == tuple(demo["approved_source_ids"])
    assert pub.provenance["pinned_index"]["path"] == demo["index"]["path"]
    assert pub.provenance["pinned_index"]["sha256"] == demo["index"]["sha256"]
    assert _sha((REPO_ROOT / demo["index"]["path"]).read_bytes()) == demo["index"]["sha256"]


def test_published_files_hold_no_local_paths_or_cisa():
    for path in (REPO_ROOT / "data" / "published").rglob("*"):
        if path.is_file():
            text = path.read_text(encoding="ascii")
            assert not LOCAL_PATH_RE.search(text), path.name
            assert "cisa" not in text.lower(), path.name


def test_retrieval_eval_chunks_exist_in_pinned_index():
    pub = load_published_reports()
    index = json.loads((REPO_ROOT / _public_demo_yaml()["index"]["path"]).read_text(encoding="utf-8"))
    ids = {i for r in pub.reports["retrieval_eval"].data["results"] for i in r["retrieved_ids"] + r["relevant_ids"]}
    assert ids and ids <= set(index["chunks"])


def test_reliability_excerpt_traceability_is_disclosed_accurately():
    prov = load_published_reports().provenance
    rel = [e for e in prov["reports"].values() if e["kind"] == "reliability"]
    assert len(rel) == 2
    for entry in rel:
        counts = entry["excerpt_traceability"]["counts"]
        assert counts["excerpts"] == counts["every_sentence_found_in_pinned_source"] == 14
        assert counts["not_traceable_to_pinned_source"] == 0
        assert counts["cited_chunk_id_not_in_pinned_index"] == 0
        assert counts["combines_sentences_from_non_contiguous_source_locations"] == 6
        assert (counts["verbatim_substring_of_cited_chunk"]
                + counts["substring_of_cited_chunk_after_markup_normalization"]
                + counts["contiguous_in_pinned_source_but_not_within_cited_chunk"]
                + counts["combines_sentences_from_non_contiguous_source_locations"]) == 14
        statement = entry["excerpt_traceability"]["statement"]
        assert "non-contiguous" in statement and "not verbatim source passages" in statement
        assert "none was retrieved from the pinned index" in statement
        assert entry["evaluates"].endswith("not retrieval")
        assert entry["recorded_index_file_verified"] is False


def test_public_notes_disclose_scope_without_overstating():
    pub = load_published_reports()
    for rid in ("reliability_initial", "reliability_postfix"):
        note = pub.reports[rid].note
        assert "not retrieval" in note
        assert "fixed excerpts" in note or "fixed dataset excerpts" in note
    initial = pub.reports["reliability_initial"].note
    assert "non-contiguous" in initial and "not verbatim source passages" in initial
    assert "not verified" in initial
    ablation = pub.reports["ablation"].note
    assert "separate ablation indexes" in ablation and "not on the deployed index" in ablation
    for rep in pub.reports.values():
        lowered = rep.note.lower()
        for overclaim in ("verified retrieved", "retrieved from the deployed index", "verbatim source passage"):
            if overclaim in lowered:
                assert f"not {overclaim}" in lowered or f"not passages {overclaim}" in lowered, (rep.id, overclaim)


def test_ablation_indexes_share_the_pinned_source():
    entry = load_published_reports().provenance["reports"]["ablation_results.json"]["indexes"]
    assert entry["experiment_ids"] == 54
    if entry["local_ablation_index_files_found"]:
        assert entry["index_files_whose_only_source_matches_pinned_source_sha256"] == \
            entry["local_ablation_index_files_found"]


def test_published_line_endings_are_never_converted():
    attrs = (REPO_ROOT / ".gitattributes").read_text(encoding="utf-8")
    assert "data/published/** -text" in attrs


def _originals_present(script) -> bool:
    return all((REPO_ROOT / original).is_file() for _n, original, _k, _e in script.REPORTS)


def test_published_copies_are_up_to_date_with_originals():
    script = _load_script()
    if not _originals_present(script):
        pytest.skip("original evaluation reports are local-only (gitignored) and not present")
    assert script.main(["--check"]) == 0


def test_measured_values_are_copied_unchanged():
    script = _load_script()
    if not _originals_present(script):
        pytest.skip("original evaluation reports are local-only (gitignored) and not present")
    pub = load_published_reports()
    by_path = {r.source["original_path"]: r for r in pub.reports.values()}
    for _name, original, kind, _e in script.REPORTS:
        orig = json.loads((REPO_ROOT / original).read_text(encoding="utf-8"))
        body = by_path[original.as_posix()].data
        if kind == "ablation":
            assert body == orig
        elif kind == "retrieval_eval":
            assert body["results"] == orig["results"]
        else:
            for key in ("metrics", "per_case", "exclusions", "execution", "limitations", "dataset"):
                if key == "dataset":
                    assert body[key]["content_fingerprint"] == orig[key]["content_fingerprint"]
                    assert body[key]["case_count"] == orig[key]["case_count"]
                else:
                    assert body[key] == orig[key], key


# --- fail-closed loading --------------------------------------------------------


def _fake_repo(tmp_path: Path, mutate=None) -> Path:
    """Copy the published files and config into *tmp_path*, optionally mutating the config."""
    root = tmp_path / "repo"
    (root / "configs" / "deploy").mkdir(parents=True)
    dst = root / "data" / "published" / "nist-only"
    dst.mkdir(parents=True)
    for f in (REPO_ROOT / "data" / "published" / "nist-only").iterdir():
        (dst / f.name).write_bytes(f.read_bytes())
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    if mutate:
        mutate(cfg, root)
    (root / "configs" / "deploy" / "public_reports.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return root


def _write_doc(root: Path, name: str, doc: dict) -> tuple[str, str]:
    data = (json.dumps(doc) + "\n").encode("ascii")
    rel = f"data/published/nist-only/{name}"
    (root / rel).write_bytes(data)
    return rel, _sha(data)


def test_fake_repo_copy_loads(tmp_path):
    assert len(load_published_reports(repo_root=_fake_repo(tmp_path)).reports) == 4


def test_tampered_report_is_rejected(tmp_path):
    root = _fake_repo(tmp_path)
    p = root / "data" / "published" / "nist-only" / "retrieval_eval_nist_v1.json"
    p.write_bytes(p.read_bytes().replace(b'"mrr": 1.0', b'"mrr": 0.9', 1))
    with pytest.raises(PublishedReportsError, match="pinned SHA-256"):
        load_published_reports(repo_root=root)


@pytest.mark.parametrize("bad_path", [
    "data/eval/runs/retrieval_eval_nist_v1.json",
    "../outside.json",
    "/etc/passwd",
    "data/published/../eval/x.json",
])
def test_paths_outside_published_folder_are_rejected(tmp_path, bad_path):
    def mutate(cfg, _root):
        cfg["reports"][0]["path"] = bad_path

    with pytest.raises(PublishedReportsError, match="must be a path under"):
        load_published_reports(repo_root=_fake_repo(tmp_path, mutate))


@pytest.mark.parametrize("field,value", [("sha256", None), ("sha256", "abc"), ("path", "")])
def test_unpinned_or_missing_entries_are_rejected(tmp_path, field, value):
    def mutate(cfg, _root):
        cfg["reports"][1][field] = value

    with pytest.raises(PublishedReportsError):
        load_published_reports(repo_root=_fake_repo(tmp_path, mutate))


def test_missing_published_file_is_rejected(tmp_path):
    root = _fake_repo(tmp_path)
    (root / "data" / "published" / "nist-only" / "ablation_results.json").unlink()
    with pytest.raises(PublishedReportsError, match="missing"):
        load_published_reports(repo_root=root)


def _replace_report(cfg, root, index, doc):
    rel, sha = _write_doc(root, f"replacement_{index}.json", doc)
    cfg["reports"][index]["path"], cfg["reports"][index]["sha256"] = rel, sha


def _retrieval_doc():
    body = json.loads((REPO_ROOT / "data/published/nist-only/retrieval_eval_nist_v1.json").read_text())
    return copy.deepcopy(body)


def test_cisa_content_is_rejected_even_when_pinned(tmp_path):
    def mutate(cfg, root):
        doc = _retrieval_doc()
        doc["report"]["results"][0]["query"] = "CISA incident response playbook"
        _replace_report(cfg, root, 0, doc)

    with pytest.raises(PublishedReportsError, match="not approved"):
        load_published_reports(repo_root=_fake_repo(tmp_path, mutate))


def test_chunks_outside_approved_sources_are_rejected(tmp_path):
    def mutate(cfg, root):
        doc = _retrieval_doc()
        doc["report"]["results"][0]["retrieved_ids"][0] = "other-source::chunk-0"
        _replace_report(cfg, root, 0, doc)

    with pytest.raises(PublishedReportsError, match="outside the approved sources"):
        load_published_reports(repo_root=_fake_repo(tmp_path, mutate))


def test_mixed_corpus_reliability_dataset_is_rejected(tmp_path):
    def mutate(cfg, root):
        doc = json.loads((REPO_ROOT / "data/published/nist-only/reliability_20261127T190320Z.json").read_text())
        doc["report"]["dataset"]["dataset_id"] = "starter_mixed_v1"
        _replace_report(cfg, root, 2, doc)

    with pytest.raises(PublishedReportsError, match="unexpected dataset_id"):
        load_published_reports(repo_root=_fake_repo(tmp_path, mutate))


def test_wrong_kind_is_rejected(tmp_path):
    def mutate(cfg, _root):
        cfg["reports"][0]["kind"] = "reliability"

    with pytest.raises(PublishedReportsError, match="not a published report of kind"):
        load_published_reports(repo_root=_fake_repo(tmp_path, mutate))


def test_missing_config_is_rejected(tmp_path):
    with pytest.raises(PublishedReportsError, match="configuration is missing"):
        load_published_reports(repo_root=tmp_path)


# --- sanitizer ------------------------------------------------------------------


def test_sanitizer_rewrites_paths_and_drops_machine_details():
    script = _load_script()
    repo = Path("C:/work/measured-rag")
    report = {
        "artifacts": {"json": "C:\\work\\measured-rag\\data\\eval\\runs\\x.json"},
        "config": {"index_path": "C:\\work\\measured-rag\\data\\index\\i.json",
                   "other": "D:\\Users\\someone\\AppData\\Local\\Temp\\t.json",
                   "strategy": "dense"},
        "reproducibility": {"platform": "Windows-11", "python_version": "3.14.6 (tags/v3.14.6, MSC)"},
        "metrics": {"M1": {"rate": 1.0, "numerator": 3}},
    }
    changes: set[str] = set()
    script._drop_machine_details(report, changes)
    clean = script.sanitize(report, repo, changes)
    assert "artifacts" not in clean
    assert clean["config"]["index_path"] == "data/index/i.json"
    assert clean["config"]["other"] == "<external>/t.json"
    assert clean["config"]["strategy"] == "dense"
    assert clean["reproducibility"] == {"python_version": "3.14.6"}
    assert clean["metrics"] == {"M1": {"rate": 1.0, "numerator": 3}}
    assert "$.config.index_path" in changes


@pytest.mark.parametrize("text,report,match", [
    ('{"q": "CISA advisory"}', {}, "CISA"),
    ('{"p": "C:\\\\x\\\\y"}', {}, "local path"),
    ('{"id": "other::chunk-1"}', {"id": "other::chunk-1"}, "outside"),
])
def test_sanitizer_content_checks_fail_closed(text, report, match):
    script = _load_script()
    with pytest.raises(script.PublishError, match=match):
        script.check_published_content("x.json", text, report)


def test_sanitizer_rejects_unexpected_dataset():
    script = _load_script()
    with pytest.raises(script.PublishError):
        script._check_kind("x.json", "reliability", "nist-only-reliability-v1",
                           {"dataset": {"dataset_id": "starter_mixed_v1"}})

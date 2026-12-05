"""Publish sanitized copies of the NIST-only evaluation reports (read-only on the originals).

Reads the local, gitignored reports under ``data/eval/runs/`` and writes
sanitized copies to ``data/published/nist-only/``, plus ``provenance.json``.
The originals are only read, never modified. Measured values are copied
unchanged; sanitization only rewrites local filesystem paths and drops
machine details (output-file locations, OS platform string, Python build).

Fails (exit code 1, nothing written) when an input is missing, has an
unexpected dataset, mentions CISA, cites a chunk outside the approved NIST
source, or still contains a local path after sanitization.

Usage::

    python scripts/publish_reports.py            # write the published copies
    python scripts/publish_reports.py --check    # verify the committed copies are up to date

After writing, update the pins in ``configs/deploy/public_reports.yaml``
with the printed SHA-256 values.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS = Path("data/eval/runs")
OUT_DIR = Path("data/published/nist-only")
PINNED_INDEX = Path("data/index/snapshots/nist-only-reliability-v1/nist-only-index.json")

SANITIZER_VERSION = "1"
APPROVED_SOURCE_ID = "nist-csf-2.0-overview"
CHUNK_ID_RE = re.compile(r"^[a-z0-9][a-z0-9.\-]*::chunk-\d+$")

# (published file name, original path, kind, expected dataset/snapshot id)
REPORTS: tuple[tuple[str, Path, str, str], ...] = (
    ("retrieval_eval_nist_v1.json", RUNS / "retrieval_eval_nist_v1.json",
     "retrieval_eval", "nist-only-snapshot-v1"),
    ("ablation_results.json", RUNS / "ablation" / "ablation_results.json",
     "ablation", ""),
    ("reliability_20261127T190320Z.json", RUNS / "20261127T190320Z_reliability.json",
     "reliability", "nist-only-reliability-v1"),
    ("reliability_20261128T090638Z_postfix.json",
     RUNS / "postfix" / "20261128T090638Z_reliability.json",
     "reliability", "nist-only-reliability-v1"),
)

# Anything that still looks like a local filesystem location after sanitization.
_LOCAL_PATH_RE = re.compile(
    r"(?:\b[A-Za-z]:[\\/])|(?:\\\\[^\\\s\"]+\\)|(?:/(?:home|Users|tmp|var|mnt)/)|AppData",
    re.IGNORECASE,
)
_ABS_PATH_RE = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\|/)")


class PublishError(RuntimeError):
    pass


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sanitize_path(value: str, repo_root: Path) -> str:
    """Repository-relative POSIX path for a path inside the repo, else '<external>/<name>'."""
    norm = value.replace("\\", "/")
    root = str(repo_root).replace("\\", "/").rstrip("/")
    if norm.lower().startswith(root.lower() + "/"):
        return norm[len(root) + 1:]
    return "<external>/" + norm.rstrip("/").split("/")[-1]


def sanitize(obj: Any, repo_root: Path, changes: set[str], where: str = "$") -> Any:
    """Return a copy of *obj* with absolute local paths rewritten. Other values are unchanged."""
    if isinstance(obj, dict):
        return {k: sanitize(v, repo_root, changes, f"{where}.{k}") for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize(v, repo_root, changes, f"{where}[]") for v in obj]
    if isinstance(obj, str) and _ABS_PATH_RE.match(obj) and len(obj) < 1024 and "\n" not in obj:
        changes.add(where)
        return _sanitize_path(obj, repo_root)
    return obj


def _drop_machine_details(report: dict[str, Any], changes: set[str]) -> None:
    if "artifacts" in report:
        del report["artifacts"]
        changes.add("$.artifacts (removed: local output file locations)")
    repro = report.get("reproducibility")
    if isinstance(repro, dict):
        if "platform" in repro:
            del repro["platform"]
            changes.add("$.reproducibility.platform (removed)")
        py = repro.get("python_version")
        if isinstance(py, str) and " " in py:
            repro["python_version"] = py.split(" ", 1)[0]
            changes.add("$.reproducibility.python_version (build details removed)")


def _chunk_ids(obj: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(obj, dict):
        for v in obj.values():
            found |= _chunk_ids(v)
    elif isinstance(obj, list):
        for v in obj:
            found |= _chunk_ids(v)
    elif isinstance(obj, str) and CHUNK_ID_RE.match(obj):
        found.add(obj)
    return found


def check_published_content(name: str, text: str, report: Any) -> None:
    """Fail closed on CISA content, local paths or chunks outside the approved source."""
    if "cisa" in text.lower():
        raise PublishError(f"{name}: mentions CISA")
    hit = _LOCAL_PATH_RE.search(text)
    if hit:
        raise PublishError(f"{name}: still contains a local path ({hit.group(0)!r})")
    foreign = sorted(c for c in _chunk_ids(report) if not c.startswith(APPROVED_SOURCE_ID + "::"))
    if foreign:
        raise PublishError(f"{name}: cites chunks outside {APPROVED_SOURCE_ID}: {foreign[:3]}")


def _check_kind(name: str, kind: str, expected_id: str, report: Any) -> None:
    if kind == "retrieval_eval":
        if not isinstance(report, dict) or report.get("snapshot_id") != expected_id:
            raise PublishError(f"{name}: expected snapshot_id {expected_id}")
    elif kind == "reliability":
        ds = (report or {}).get("dataset") or {}
        if ds.get("dataset_id") != expected_id:
            raise PublishError(f"{name}: expected dataset_id {expected_id}")
    elif kind == "ablation":
        if not isinstance(report, list) or not report:
            raise PublishError(f"{name}: expected a non-empty list of ablation rows")


def _dump(kind: str, payload: dict[str, Any]) -> bytes:
    if kind == "ablation":
        text = json.dumps(payload, ensure_ascii=True, separators=(",", ":"))
    else:
        text = json.dumps(payload, ensure_ascii=True, indent=2)
    return (text + "\n").encode("ascii")


def _norm(s: str) -> str:
    """Compare text ignoring markdown markup, list bullets, curly quotes and whitespace."""
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = re.sub(r"[*_`#]", "", s)
    s = re.sub(r"(?m)^\s*[-+]\s+", " ", s)  # markdown list bullets
    return " ".join(s.split())


def _excerpt_traceability(report: dict[str, Any], index: dict[str, Any]) -> dict[str, Any]:
    """Compare the dataset's fixed evidence excerpts with the NIST source text stored in the pinned index.

    Text comparison only (markdown markup, list bullets, curly quotes and whitespace
    ignored). It shows where each excerpt's sentences occur in the source; it does
    not show that the excerpts were retrieved from the pinned index.
    """
    source = _norm(((index.get("sources") or {}).get(APPROVED_SOURCE_ID) or {}).get("content") or "")
    chunks = index.get("chunks") or {}
    counts = {
        "excerpts": 0,
        "every_sentence_found_in_pinned_source": 0,
        "verbatim_substring_of_cited_chunk": 0,
        "substring_of_cited_chunk_after_markup_normalization": 0,
        "contiguous_in_pinned_source_but_not_within_cited_chunk": 0,
        "combines_sentences_from_non_contiguous_source_locations": 0,
        "not_traceable_to_pinned_source": 0,
        "cited_chunk_id_not_in_pinned_index": 0,
    }
    for case in report.get("per_case") or []:
        for ev in case.get("evidence") or []:
            counts["excerpts"] += 1
            text = str(ev.get("text") or "")
            sentences = [s for s in re.split(r"(?<=[.!?])\s+", _norm(text)) if s]
            traceable = bool(source) and bool(sentences) and all(s in source for s in sentences)
            if traceable:
                counts["every_sentence_found_in_pinned_source"] += 1
            chunk = (chunks.get(ev.get("chunk_id")) or {}).get("text")
            if chunk is None:
                counts["cited_chunk_id_not_in_pinned_index"] += 1
            if not traceable:
                counts["not_traceable_to_pinned_source"] += 1
            elif chunk is not None and " ".join(text.split()) in " ".join(chunk.split()):
                counts["verbatim_substring_of_cited_chunk"] += 1
            elif chunk is not None and _norm(text) in _norm(chunk):
                counts["substring_of_cited_chunk_after_markup_normalization"] += 1
            elif _norm(text) in source:
                counts["contiguous_in_pinned_source_but_not_within_cited_chunk"] += 1
            else:
                counts["combines_sentences_from_non_contiguous_source_locations"] += 1
    n = counts["excerpts"]
    noncontig = counts["combines_sentences_from_non_contiguous_source_locations"]
    statement = (
        f"{counts['every_sentence_found_in_pinned_source']} of {n} excerpts have sentence-level "
        "traceability to the NIST source text stored in the pinned index (every sentence occurs in "
        "that text, ignoring markdown markup and whitespace). "
        f"{counts['verbatim_substring_of_cited_chunk']} are verbatim substrings of their cited chunk; "
        f"{counts['substring_of_cited_chunk_after_markup_normalization']} match their cited chunk only "
        f"after markup is ignored; {noncontig} combine sentences from non-contiguous locations in the "
        "source, so they are not verbatim source passages. The excerpts are fixed dataset text: none "
        "was retrieved from the pinned index in these runs."
    )
    return {"counts": counts, "statement": statement}


def _ablation_index_sources(rows: list[dict[str, Any]], repo_root: Path, pinned_sha: str) -> dict[str, Any]:
    """Check the local (unpublished) ablation indexes named by the rows' experiment IDs."""
    ids = sorted({str(r.get("experiment_id")) for r in rows})
    found = matching = 0
    for exp in ids:
        p = repo_root / "data" / "index" / "ablation" / f"{exp}.json"
        if not p.is_file():
            continue
        found += 1
        docs = json.loads(p.read_bytes()).get("source_documents") or []
        shas = {d.get("content_sha256") for d in docs if isinstance(d, dict)}
        ids_ = {d.get("id") for d in docs if isinstance(d, dict)}
        if shas == {pinned_sha} and ids_ == {APPROVED_SOURCE_ID}:
            matching += 1
    return {
        "experiment_ids": len(ids),
        "local_ablation_index_files_found": found,
        "index_files_whose_only_source_matches_pinned_source_sha256": matching,
        "statement": (
            f"Run on {len(ids)} separate ablation indexes, not on the deployed index. "
            f"{matching} of the {found} local ablation index files found record "
            f"{APPROVED_SOURCE_ID} as their only source, with the same source content SHA-256 as the "
            "pinned index. The ablation index files are not published; their chunk IDs do not refer "
            "to chunks of the deployed index."
        ),
    }


def build(repo_root: Path = REPO_ROOT) -> dict[str, bytes]:
    """Build every published file in memory. Raises PublishError; writes nothing."""
    index_bytes = (repo_root / PINNED_INDEX).read_bytes()
    index = json.loads(index_bytes)
    index_text = {k: v.get("text") or "" for k, v in (index.get("chunks") or {}).items()}
    source_docs = [d for d in index.get("source_documents") or [] if isinstance(d, dict)]
    pinned_source_sha = next(
        (d.get("content_sha256") for d in source_docs if d.get("id") == APPROVED_SOURCE_ID), None
    )
    snapshot_meta_path = repo_root / PINNED_INDEX.parent / "snapshot.json"
    snapshot_meta = json.loads(snapshot_meta_path.read_bytes()) if snapshot_meta_path.is_file() else {}

    outputs: dict[str, bytes] = {}
    provenance: dict[str, Any] = {
        "published_schema": "measured_rag.published_provenance.v1",
        "sanitizer_version": SANITIZER_VERSION,
        "approved_source_id": APPROVED_SOURCE_ID,
        "pinned_index": {"path": PINNED_INDEX.as_posix(), "sha256": sha256_bytes(index_bytes)},
        "reports": {},
    }
    for name, original, kind, expected_id in REPORTS:
        src = repo_root / original
        if not src.is_file():
            raise PublishError(f"missing original report: {original.as_posix()}")
        raw = src.read_bytes()
        report = json.loads(raw)
        _check_kind(name, kind, expected_id, report)
        changes: set[str] = set()
        if isinstance(report, dict):
            _drop_machine_details(report, changes)
        clean = sanitize(report, repo_root, changes)
        payload = {
            "published_schema": "measured_rag.published_report.v1",
            "kind": kind,
            "source": {"original_path": original.as_posix(), "original_sha256": sha256_bytes(raw)},
            "sanitization": sorted(changes),
            "report": clean,
        }
        data = _dump(kind, payload)
        check_published_content(name, data.decode("ascii"), clean)
        outputs[name] = data

        entry: dict[str, Any] = {"kind": kind, "original_path": original.as_posix(),
                                 "original_sha256": sha256_bytes(raw)}
        if kind == "retrieval_eval":
            ids = {i for r in clean["results"] for i in r["retrieved_ids"] + r["relevant_ids"]}
            missing = sorted(ids - set(index_text))
            snap_ok = (snapshot_meta.get("snapshot_id") == clean.get("snapshot_id")
                       and snapshot_meta.get("index_file_sha256") == sha256_bytes(index_bytes))
            entry["recorded_snapshot_id"] = clean.get("snapshot_id")
            entry["chunk_ids_missing_from_pinned_index"] = missing
            entry["statement"] = (
                f"The report records snapshot ID {clean.get('snapshot_id')} but no index hash. "
                + ("The local, unpublished snapshot metadata beside the pinned index carries the same "
                   "snapshot ID and records the pinned index's SHA-256; that link is by ID, not by a "
                   "hash recorded in the report. " if snap_ok else
                   "The snapshot ID could not be matched to the pinned index's metadata. ")
                + ("Every chunk ID the report references exists in the pinned index."
                   if not missing else f"{len(missing)} referenced chunk IDs are not in the pinned index.")
            )
        elif kind == "reliability":
            cfg = clean.get("config") or {}
            entry["execution_mode"] = cfg.get("execution_mode")
            entry["evaluates"] = "answer, citation and refusal behaviour on fixed dataset excerpts; not retrieval"
            entry["evidence_origin"] = (
                "fixed excerpts stored in the evaluation dataset (retrieved_snapshot mode); "
                "not retrieved from the pinned index"
            )
            entry["recorded_index_path"] = cfg.get("index_path")
            entry["recorded_index_file_verified"] = False
            entry["recorded_index_note"] = (
                "The run records this index path but no index hash; the file is not in the "
                "repository and was not compared with the pinned index."
            )
            entry["excerpt_traceability"] = _excerpt_traceability(clean, index)
        elif kind == "ablation":
            entry["rows"] = len(clean)
            entry["configurations"] = len({r.get("experiment_id") for r in clean})
            entry["indexes"] = _ablation_index_sources(clean, repo_root, str(pinned_source_sha))
        provenance["reports"][name] = entry

    outputs["provenance.json"] = (json.dumps(provenance, ensure_ascii=True, indent=2) + "\n").encode("ascii")
    return outputs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--check", action="store_true", help="verify committed copies match; write nothing")
    args = ap.parse_args(argv)
    try:
        outputs = build()
    except (PublishError, OSError, ValueError) as exc:
        print(f"publish_reports: {exc}", file=sys.stderr)
        return 1
    out_dir = REPO_ROOT / OUT_DIR
    if args.check:
        stale = [n for n, b in outputs.items()
                 if not (out_dir / n).is_file() or (out_dir / n).read_bytes() != b]
        for n in stale:
            print(f"out of date: {OUT_DIR.as_posix()}/{n}", file=sys.stderr)
        return 1 if stale else 0
    out_dir.mkdir(parents=True, exist_ok=True)
    for n, b in outputs.items():
        (out_dir / n).write_bytes(b)
        print(f"{sha256_bytes(b)}  {OUT_DIR.as_posix()}/{n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

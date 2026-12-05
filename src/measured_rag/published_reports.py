"""Read-only loader for the published NIST-only evaluation reports.

The reports are sanitized copies (made by ``scripts/publish_reports.py``)
listed and pinned in ``configs/deploy/public_reports.yaml``. Loading fails
closed (:class:`PublishedReportsError`) unless every file:

* is a repository-relative path under ``data/published/``;
* matches its pinned SHA-256;
* is a published-report document of the declared kind and dataset;
* mentions no CISA content and cites only chunks of the approved sources.

Nothing here writes files or recomputes any metric: the UI shows the
measured values exactly as recorded.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
PUBLIC_REPORTS_CONFIG = REPO_ROOT / "configs" / "deploy" / "public_reports.yaml"
PUBLISHED_DIR = Path("data") / "published"
REPORT_SCHEMA = "measured_rag.published_report.v1"
PROVENANCE_SCHEMA = "measured_rag.published_provenance.v1"
KINDS = ("retrieval_eval", "ablation", "reliability")

_CHUNK_ID_RE = re.compile(r"^[a-z0-9][a-z0-9.\-]*::chunk-\d+$")


class PublishedReportsError(RuntimeError):
    """A published report is missing, altered or not allowed. Messages hold no absolute paths."""


@dataclass(frozen=True)
class PublishedReport:
    id: str
    kind: str
    label: str
    note: str
    path: str  # repository-relative
    sha256: str
    source: dict[str, Any]
    sanitization: tuple[str, ...]
    data: Any  # the report body, exactly as published


@dataclass(frozen=True)
class PublishedReports:
    reports: dict[str, PublishedReport]
    provenance: dict[str, Any]
    approved_source_ids: tuple[str, ...] = field(default_factory=tuple)

    def of_kind(self, kind: str) -> list[PublishedReport]:
        return [r for r in self.reports.values() if r.kind == kind]


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _published_file(raw: Any, field_name: str, repo_root: Path) -> tuple[Path, str]:
    if not isinstance(raw, str) or not raw.strip():
        raise PublishedReportsError(f"public reports configuration: {field_name} is required")
    rel = Path(raw)
    if rel.is_absolute() or ".." in rel.parts or rel.parts[:2] != PUBLISHED_DIR.parts:
        raise PublishedReportsError(
            f"public reports configuration: {field_name} must be a path under {PUBLISHED_DIR.as_posix()}/"
        )
    return repo_root / rel, rel.as_posix()


def _read_pinned(path: Path, rel: str, expected: Any) -> bytes:
    if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
        raise PublishedReportsError(f"public reports configuration: sha256 for {rel} must be pinned")
    if not path.is_file():
        raise PublishedReportsError(f"published report is missing: {rel}")
    data = path.read_bytes()
    if _sha256(data) != expected.lower():
        raise PublishedReportsError(f"published report does not match its pinned SHA-256: {rel}")
    return data


def _chunk_ids(obj: Any) -> set[str]:
    found: set[str] = set()
    stack = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, dict):
            stack.extend(cur.values())
        elif isinstance(cur, list):
            stack.extend(cur)
        elif isinstance(cur, str) and _CHUNK_ID_RE.match(cur):
            found.add(cur)
    return found


def _check_body(rel: str, kind: str, expected_id: Any, body: Any) -> None:
    if kind == "retrieval_eval":
        if not isinstance(body, dict) or not isinstance(body.get("results"), list):
            raise PublishedReportsError(f"{rel}: not a retrieval evaluation report")
        if body.get("snapshot_id") != expected_id:
            raise PublishedReportsError(f"{rel}: unexpected snapshot_id")
    elif kind == "reliability":
        if not isinstance(body, dict) or not isinstance(body.get("metrics"), dict):
            raise PublishedReportsError(f"{rel}: not a reliability report")
        if ((body.get("dataset") or {}).get("dataset_id")) != expected_id:
            raise PublishedReportsError(f"{rel}: unexpected dataset_id")
    elif kind == "ablation":
        if not isinstance(body, list) or not body or not all(isinstance(r, dict) for r in body):
            raise PublishedReportsError(f"{rel}: not an ablation result list")


def load_published_reports(
    config_path: Path | None = None, repo_root: Path = REPO_ROOT
) -> PublishedReports:
    """Load and verify every published report. Raises PublishedReportsError."""
    config_path = config_path or (repo_root / "configs" / "deploy" / "public_reports.yaml")
    if not config_path.is_file():
        raise PublishedReportsError("public reports configuration is missing")
    try:
        cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except Exception as exc:
        raise PublishedReportsError(
            f"public reports configuration is not valid YAML ({type(exc).__name__})"
        ) from exc
    if not isinstance(cfg, dict) or cfg.get("published_schema") != REPORT_SCHEMA:
        raise PublishedReportsError(f"public reports configuration must declare {REPORT_SCHEMA}")
    approved = tuple(str(s) for s in (cfg.get("approved_source_ids") or []))
    if not approved:
        raise PublishedReportsError("public reports configuration: approved_source_ids is required")

    prov_cfg = cfg.get("provenance") or {}
    prov_path, prov_rel = _published_file(prov_cfg.get("path"), "provenance.path", repo_root)
    try:
        provenance = json.loads(_read_pinned(prov_path, prov_rel, prov_cfg.get("sha256")))
    except ValueError as exc:
        raise PublishedReportsError(f"{prov_rel}: not valid JSON") from exc
    if not isinstance(provenance, dict) or provenance.get("published_schema") != PROVENANCE_SCHEMA:
        raise PublishedReportsError(f"{prov_rel}: not a published provenance document")

    entries = cfg.get("reports")
    if not isinstance(entries, list) or not entries:
        raise PublishedReportsError("public reports configuration: reports is required")
    reports: dict[str, PublishedReport] = {}
    for i, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise PublishedReportsError(f"public reports configuration: reports[{i}] is invalid")
        rid, kind = str(entry.get("id") or ""), str(entry.get("kind") or "")
        if not rid or rid in reports:
            raise PublishedReportsError(f"public reports configuration: reports[{i}] needs a unique id")
        if kind not in KINDS:
            raise PublishedReportsError(f"public reports configuration: unsupported kind for {rid}")
        path, rel = _published_file(entry.get("path"), f"reports[{i}].path", repo_root)
        raw = _read_pinned(path, rel, entry.get("sha256"))
        if b"cisa" in raw.lower():
            raise PublishedReportsError(f"{rel}: contains content that is not approved for the public demo")
        try:
            doc = json.loads(raw)
        except ValueError as exc:
            raise PublishedReportsError(f"{rel}: not valid JSON") from exc
        if not isinstance(doc, dict) or doc.get("published_schema") != REPORT_SCHEMA or doc.get("kind") != kind:
            raise PublishedReportsError(f"{rel}: not a published report of kind {kind}")
        body = doc.get("report")
        _check_body(rel, kind, entry.get("expected_id"), body)
        foreign = sorted(c for c in _chunk_ids(body) if c.split("::", 1)[0] not in approved)
        if foreign:
            raise PublishedReportsError(f"{rel}: cites chunks outside the approved sources")
        reports[rid] = PublishedReport(
            id=rid,
            kind=kind,
            label=str(entry.get("label") or rid),
            note=" ".join(str(entry.get("note") or "").split()),
            path=rel,
            sha256=str(entry.get("sha256")).lower(),
            source=dict(doc.get("source") or {}),
            sanitization=tuple(str(s) for s in (doc.get("sanitization") or [])),
            data=body,
        )
    return PublishedReports(reports=reports, provenance=provenance, approved_source_ids=approved)

"""Deployment mode: local (default) or the public read-only demo.

The mode comes from the ``MEASURED_RAG_MODE`` environment variable:

* unset, empty or ``local``: the normal local application (every default unchanged);
* ``public_demo``: a public, read-only demo over the NIST-only snapshot,
  configured by ``configs/deploy/public_demo.yaml``;
* anything else: a configuration error. Write guards treat an invalid mode as
  read-only (fail closed), and loading the app configuration raises.

Read-only enforcement is server-side. :func:`ensure_writable` is called by the
persistence layer itself (index, registry, journal, lock files, benchmark,
reliability and performance reports, run artifacts) and by the document
upload service, so a public-demo process refuses those writes whether or not
the UI shows the controls.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

MODE_ENV_VAR = "MEASURED_RAG_MODE"
MODE_LOCAL = "local"
MODE_PUBLIC_DEMO = "public_demo"
_VALID_MODES = (MODE_LOCAL, MODE_PUBLIC_DEMO)

REPO_ROOT = Path(__file__).resolve().parents[2]
PUBLIC_DEMO_CONFIG = REPO_ROOT / "configs" / "deploy" / "public_demo.yaml"

READ_ONLY_MESSAGE = "This public demo is read-only"


class DeploymentModeError(RuntimeError):
    """MEASURED_RAG_MODE has an unsupported value."""


class DeploymentConfigError(RuntimeError):
    """The public-demo configuration or one of its files is missing or invalid.

    Messages name files relative to the repository and never include
    absolute server paths.
    """


class ReadOnlyModeError(PermissionError):
    """A write was attempted while the process runs as the public read-only demo."""


def current_mode() -> str:
    raw = os.environ.get(MODE_ENV_VAR, "")
    value = raw.strip().lower()
    if value == "":
        return MODE_LOCAL
    if value not in _VALID_MODES:
        raise DeploymentModeError(
            f"unsupported {MODE_ENV_VAR} value; expected one of: {', '.join(_VALID_MODES)}"
        )
    return value


def is_public_demo() -> bool:
    """True in public-demo mode. Raises DeploymentModeError for an invalid mode."""
    return current_mode() == MODE_PUBLIC_DEMO


def writes_blocked() -> bool:
    """True when persistent writes must be refused (public demo or invalid mode)."""
    try:
        return is_public_demo()
    except DeploymentModeError:
        return True


def ensure_writable(action: str) -> None:
    """Raise ReadOnlyModeError unless persistent writes are allowed in this process."""
    if writes_blocked():
        raise ReadOnlyModeError(f"{READ_ONLY_MESSAGE}: {action} is disabled.")


# --------------------------------------------------------------------------
# Public-demo configuration
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class PublicDemoConfig:
    config_path: Path
    index_path: Path
    manifest_path: Path
    corpus_label: str
    approved_source_ids: tuple[str, ...]
    k_values: tuple[int, ...]
    experiment_id: str
    historical_reports_note: str


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _rel(path: Path, repo_root: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return path.name


def _repo_file(raw: Any, field: str, repo_root: Path) -> Path:
    if not isinstance(raw, str) or not raw.strip():
        raise DeploymentConfigError(f"public demo configuration: {field} is required")
    p = Path(raw)
    if p.is_absolute() or ".." in p.parts:
        raise DeploymentConfigError(f"public demo configuration: {field} must be a repository-relative path")
    return repo_root / p


def load_public_demo_config(
    config_path: Path | None = None, repo_root: Path = REPO_ROOT
) -> PublicDemoConfig:
    """Load and verify the public-demo configuration. Fails closed.

    Verifies that the index and manifest exist and match their pinned SHA-256
    values, and that the manifest lists only the approved source IDs.
    """
    config_path = config_path or (repo_root / "configs" / "deploy" / "public_demo.yaml")
    if not config_path.is_file():
        raise DeploymentConfigError(
            f"public demo configuration is missing: {_rel(config_path, repo_root)}"
        )
    try:
        data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except Exception as exc:
        raise DeploymentConfigError(f"public demo configuration is not valid YAML ({type(exc).__name__})") from exc
    if not isinstance(data, dict) or data.get("mode") != MODE_PUBLIC_DEMO:
        raise DeploymentConfigError("public demo configuration must declare mode: public_demo")

    index_cfg = data.get("index") or {}
    manifest_cfg = data.get("manifest") or {}
    index_path = _repo_file(index_cfg.get("path"), "index.path", repo_root)
    manifest_path = _repo_file(manifest_cfg.get("path"), "manifest.path", repo_root)

    for label, path, expected in (
        ("index", index_path, index_cfg.get("sha256")),
        ("manifest", manifest_path, manifest_cfg.get("sha256")),
    ):
        if not path.is_file():
            raise DeploymentConfigError(
                f"public demo {label} file is missing: {_rel(path, repo_root)}"
            )
        if not isinstance(expected, str) or len(expected) != 64:
            raise DeploymentConfigError(f"public demo configuration: {label}.sha256 must be pinned")
        if _sha256(path) != expected.lower():
            raise DeploymentConfigError(
                f"public demo {label} file does not match its pinned SHA-256: {_rel(path, repo_root)}"
            )

    approved = tuple(str(s) for s in (data.get("approved_source_ids") or []))
    if not approved:
        raise DeploymentConfigError("public demo configuration: approved_source_ids is required")
    try:
        manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
        listed = [s.get("id") for s in manifest.get("sources") or [] if isinstance(s, dict)]
    except Exception as exc:
        raise DeploymentConfigError(f"public demo manifest is not readable ({type(exc).__name__})") from exc
    if not listed or set(listed) - set(approved):
        raise DeploymentConfigError("public demo manifest lists sources that are not approved")
    try:
        import json

        index = json.loads(index_path.read_text(encoding="utf-8"))
        indexed = set((index.get("sources") or {}).keys())
        indexed |= {c.get("document_id") for c in (index.get("chunks") or {}).values()}
    except Exception as exc:
        raise DeploymentConfigError(f"public demo index is not readable ({type(exc).__name__})") from exc
    if not indexed or indexed - set(approved):
        raise DeploymentConfigError("public demo index contains documents that are not approved")

    retrieval = data.get("retrieval") or {}
    k_values = tuple(int(k) for k in retrieval.get("k_values") or (1, 3, 5))
    return PublicDemoConfig(
        config_path=config_path,
        index_path=index_path,
        manifest_path=manifest_path,
        corpus_label=str(data.get("corpus_label") or "NIST-only corpus"),
        approved_source_ids=approved,
        k_values=k_values,
        experiment_id=str(data.get("experiment_id") or "public-demo"),
        historical_reports_note=str(data.get("historical_reports_note") or "").strip(),
    )

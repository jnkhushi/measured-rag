"""Deterministic, non-mutating startup validation for Measured RAG."""

from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from measured_rag.config.settings import get_settings
from measured_rag.config.validation import validate_app_configuration
from measured_rag.indexing.local_store import compute_index_content_fingerprint


@dataclass
class StartupCheck:
    name: str
    status: str
    message: str


def _check(name: str, ok: bool, message: str, warning: bool = False) -> StartupCheck:
    if ok:
        return StartupCheck(name, "PASS", message)
    return StartupCheck(name, "WARNING" if warning else "FAIL", message)


_REQUIRED_DEPENDENCIES = (
    ("pydantic", "pydantic"),
    ("pydantic-settings", "pydantic_settings"),
    ("PyYAML", "yaml"),
    ("python-dotenv", "dotenv"),
    ("SQLAlchemy", "sqlalchemy"),
    ("psycopg", "psycopg"),
    ("pgvector", "pgvector"),
    ("alembic", "alembic"),
    ("httpx", "httpx"),
    ("numpy", "numpy"),
    ("sentence-transformers", "sentence_transformers"),
    ("torch", "torch"),
    ("streamlit", "streamlit"),
)

_OPTIONAL_DEPENDENCIES = (("altair", "altair"),)

# Local-model embedding stack. The public read-only demo serves a hashing-
# embedding index and never loads these, so its startup does not import them
# (they are also absent from the deployment requirements).
_PUBLIC_DEMO_NOT_REQUIRED = frozenset({"sentence-transformers", "torch"})


def _load_paths() -> tuple[Path, Path | None]:
    from measured_rag.deployment import is_public_demo, load_public_demo_config

    if is_public_demo():
        demo = load_public_demo_config()
        return demo.config_path, demo.index_path
    repo_root = Path(__file__).resolve().parents[2]
    config_path = repo_root / "configs" / "eval" / "default_eval.yaml"
    index_path = None
    if config_path.exists():
        data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        raw_index = (data.get("index") or {}).get("path")
        if raw_index:
            candidate = Path(raw_index)
            index_path = candidate if candidate.is_absolute() else repo_root / candidate
    return config_path, index_path


def validate_index(index_path: Path | None, settings: Any = None) -> list[StartupCheck]:
    checks: list[StartupCheck] = []
    if index_path is None:
        checks.append(StartupCheck("index_path", "FAIL", "index path is not configured"))
        return checks
    if not index_path.exists():
        checks.append(StartupCheck("index_path_exists", "FAIL", f"missing index: {index_path}"))
        return checks
    if not index_path.is_file():
        checks.append(StartupCheck("index_path_file", "FAIL", f"index path is not a regular file: {index_path}"))
        return checks

    try:
        raw = index_path.read_text(encoding="utf-8")
        data = yaml.safe_load(raw) if False else __import__("json").loads(raw)
    except Exception as exc:
        checks.append(StartupCheck("index_json", "FAIL", f"index JSON could not be parsed: {type(exc).__name__}"))
        return checks

    if not isinstance(data, dict):
        checks.append(StartupCheck("index_schema", "FAIL", "index root must be a JSON object"))
        return checks

    required_fields = ("schema_version", "embedding_dimension", "embedding_model_id", "chunks", "sources")
    missing = [field for field in required_fields if field not in data]
    if missing:
        checks.append(StartupCheck("index_schema", "FAIL", f"missing required fields: {', '.join(missing)}"))
        return checks

    schema_version = data.get("schema_version")
    if schema_version != 1:
        checks.append(StartupCheck("index_schema_version", "FAIL", f"unsupported schema_version: {schema_version!r}"))
    else:
        checks.append(StartupCheck("index_schema_version", "PASS", "schema_version=1"))

    dimension = data.get("embedding_dimension")
    if not isinstance(dimension, int) or isinstance(dimension, bool) or dimension <= 0:
        checks.append(StartupCheck("index_embedding_dimension", "FAIL", f"invalid embedding_dimension: {dimension!r}"))
    else:
        checks.append(StartupCheck("index_embedding_dimension", "PASS", f"embedding_dimension={dimension}"))

    model_id = data.get("embedding_model_id")
    if not isinstance(model_id, str) or not model_id.strip():
        checks.append(StartupCheck("index_embedding_model", "FAIL", "embedding_model_id must be a non-empty string"))
    else:
        checks.append(StartupCheck("index_embedding_model", "PASS", f"embedding_model_id={model_id}"))

    embedding_type = data.get("embedding_type")
    if embedding_type is not None and not isinstance(embedding_type, str):
        checks.append(StartupCheck("index_embedding_type", "FAIL", "embedding_type must be a string or null"))
    else:
        checks.append(StartupCheck("index_embedding_type", "PASS", f"embedding_type={embedding_type}"))

    embedding_normalize = data.get("embedding_normalize")
    if embedding_normalize is not None and not isinstance(embedding_normalize, bool):
        checks.append(StartupCheck("index_embedding_normalize", "FAIL", "embedding_normalize must be a boolean or null"))
    else:
        checks.append(StartupCheck("index_embedding_normalize", "PASS", f"embedding_normalize={embedding_normalize}"))

    chunks = data.get("chunks")
    sources = data.get("sources")
    if not isinstance(chunks, dict):
        checks.append(StartupCheck("index_chunks", "FAIL", "chunks must be an object"))
    else:
        checks.append(StartupCheck("index_chunks", "PASS", f"chunks={len(chunks)}"))
    if not isinstance(sources, dict):
        checks.append(StartupCheck("index_sources", "FAIL", "sources must be an object"))
    else:
        checks.append(StartupCheck("index_sources", "PASS", f"sources={len(sources)}"))

    stored_fingerprint = data.get("index_content_fingerprint")
    if stored_fingerprint is not None:
        try:
            computed = compute_index_content_fingerprint(data)
        except Exception as exc:
            checks.append(StartupCheck("index_fingerprint", "FAIL", f"fingerprint could not be computed: {type(exc).__name__}"))
        else:
            if stored_fingerprint == computed:
                checks.append(StartupCheck("index_fingerprint", "PASS", "fingerprint matches"))
            else:
                checks.append(StartupCheck("index_fingerprint", "FAIL", "stored fingerprint does not match computed fingerprint"))
    else:
        checks.append(StartupCheck("index_fingerprint", "WARNING", "fingerprint is unavailable"))

    if isinstance(model_id, str) and isinstance(dimension, int):
        if model_id.startswith("hashing-") or embedding_type == "hashing":
            expected_model = f"hashing-{dimension}"
            if model_id != expected_model:
                checks.append(StartupCheck("embedding_compatibility", "FAIL", f"expected {expected_model}, found {model_id}"))
            else:
                checks.append(StartupCheck("embedding_compatibility", "PASS", "hashing model identity and dimension are compatible"))
        elif settings is not None and getattr(settings, "embedding_model", None) not in (None, model_id):
            checks.append(StartupCheck("embedding_compatibility", "FAIL", f"configured embedding model {settings.embedding_model!r} does not match index {model_id!r}"))
        else:
            checks.append(StartupCheck("embedding_compatibility", "PASS", f"embedding model identity={model_id}"))
    else:
        checks.append(StartupCheck("embedding_compatibility", "FAIL", "embedding metadata is incomplete"))

    return checks


def _check_dependencies(public_demo: bool = False) -> list[StartupCheck]:
    checks: list[StartupCheck] = []
    for distribution, module_name in _REQUIRED_DEPENDENCIES:
        if public_demo and distribution in _PUBLIC_DEMO_NOT_REQUIRED:
            checks.append(
                StartupCheck(
                    f"dependency:{distribution}",
                    "NOT APPLICABLE",
                    "not used by the public demo (hashing embeddings); not imported",
                )
            )
            continue
        try:
            importlib.import_module(module_name)
            checks.append(StartupCheck(f"dependency:{distribution}", "PASS", "available"))
        except Exception:
            checks.append(StartupCheck(f"dependency:{distribution}", "FAIL", "missing required dependency"))
    for distribution, module_name in _OPTIONAL_DEPENDENCIES:
        try:
            importlib.import_module(module_name)
            checks.append(StartupCheck(f"dependency:{distribution}", "PASS", "available"))
        except Exception:
            checks.append(StartupCheck(f"dependency:{distribution}", "WARNING", "optional dependency is unavailable"))
    return checks


def run_startup_checks() -> list[StartupCheck]:
    checks: list[StartupCheck] = []
    from measured_rag.deployment import (
        DeploymentConfigError,
        DeploymentModeError,
        current_mode,
    )

    checks.append(_check("python_version", sys.version_info >= (3, 11), f"Python {sys.version.split()[0]}"))
    try:
        mode = current_mode()
    except DeploymentModeError as exc:
        checks.append(StartupCheck("deployment_mode", "FAIL", str(exc)))
        return checks
    public_demo = mode == "public_demo"
    checks.append(StartupCheck("deployment_mode", "PASS", mode))
    checks.extend(_check_dependencies(public_demo=public_demo))

    try:
        config_path, index_path = _load_paths()
    except DeploymentConfigError as exc:
        checks.append(StartupCheck("public_demo_config", "FAIL", str(exc)))
        return checks
    if public_demo:
        checks.append(StartupCheck("public_demo_config", "PASS", "NIST-only snapshot and manifest verified"))
    else:
        checks.append(_check("eval_config", config_path.exists(), str(config_path)))
    checks.extend(validate_index(index_path, get_settings()))

    settings = get_settings()
    validation = validate_app_configuration(settings=settings, index_path=index_path, strategy="hybrid_rrf", top_k=settings.top_k)
    checks.append(_check("configuration", validation.ok, "; ".join(validation.messages) if validation.messages else "valid"))
    checks.append(_check("provider", settings.llm_provider in {"ollama", "openai_compat"}, settings.llm_provider))
    if settings.llm_provider == "openai_compat":
        checks.append(_check("provider_credentials", bool(settings.openai_compat_api_key), "OPENAI_COMPAT_API_KEY is required"))
    else:
        checks.append(StartupCheck("provider_credentials", "NOT APPLICABLE", "local Ollama provider does not require API credentials"))
    return checks
"""Centralized, deterministic application configuration validation for Phase F1."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from measured_rag.config.settings import AppSettings

SUPPORTED_STRATEGIES = {"dense", "dense_vector", "vector", "bm25", "hybrid", "hybrid_rrf"}
SUPPORTED_PROVIDERS = {"ollama", "openai_compat"}


@dataclass
class ValidationIssue:
    field: str
    message: str


@dataclass
class ValidationResult:
    ok: bool = True
    issues: list[ValidationIssue] = field(default_factory=list)

    @property
    def messages(self) -> list[str]:
        return [f"{issue.field}: {issue.message}" for issue in self.issues]


def _issue(result: ValidationResult, field: str, message: str) -> None:
    result.ok = False
    result.issues.append(ValidationIssue(field=field, message=message))


def _is_valid_url(value: str) -> bool:
    parsed = urlsplit(value)
    return bool(parsed.scheme and parsed.netloc)


def validate_app_configuration(
    *,
    settings: AppSettings | None = None,
    index_path: Any = None,
    strategy: str | None = None,
    top_k: Any = None,
    score_threshold: Any = None,
    provider: str | None = None,
) -> ValidationResult:
    result = ValidationResult()

    if index_path is not None:
        try:
            path = Path(index_path)
        except (TypeError, ValueError):
            _issue(result, "index_path", "must be a valid filesystem path")
        else:
            if not str(path).strip():
                _issue(result, "index_path", "is required")
            elif not path.exists():
                _issue(result, "index_path", "does not exist")
            elif not path.is_file():
                _issue(result, "index_path", "must point to an index file")

    if strategy is not None:
        normalized = str(strategy).strip().lower()
        if normalized not in SUPPORTED_STRATEGIES:
            _issue(result, "strategy", f"must be one of {sorted(SUPPORTED_STRATEGIES)}")

    if top_k is not None:
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            _issue(result, "top_k", "must be a positive integer")

    if score_threshold is not None:
        if isinstance(score_threshold, bool) or not isinstance(score_threshold, (int, float)):
            _issue(result, "score_threshold", "must be numeric")
        elif not 0.0 <= float(score_threshold) <= 1.0:
            _issue(result, "score_threshold", "must be between 0 and 1")

    effective_provider = provider
    if effective_provider is None and settings is not None:
        effective_provider = settings.llm_provider
    if effective_provider is not None:
        normalized_provider = str(effective_provider).strip().lower()
        if normalized_provider not in SUPPORTED_PROVIDERS:
            _issue(result, "llm_provider", f"must be one of {sorted(SUPPORTED_PROVIDERS)}")
        elif settings is not None:
            if normalized_provider == "ollama":
                if not settings.ollama_base_url or not _is_valid_url(settings.ollama_base_url):
                    _issue(result, "ollama_base_url", "must be a valid URL")
                if not settings.ollama_model or not str(settings.ollama_model).strip():
                    _issue(result, "ollama_model", "is required")
            else:
                if not settings.openai_compat_base_url or not _is_valid_url(settings.openai_compat_base_url):
                    _issue(result, "openai_compat_base_url", "must be a valid URL")
                if not settings.openai_compat_model or not str(settings.openai_compat_model).strip():
                    _issue(result, "openai_compat_model", "is required")
                if not settings.openai_compat_api_key or not str(settings.openai_compat_api_key).strip():
                    _issue(result, "openai_compat_api_key", "is required")

    if settings is not None:
        if settings.generation_timeout_s <= 0:
            _issue(result, "generation_timeout_s", "must be a positive integer")
        if settings.top_k <= 0:
            _issue(result, "top_k", "must be a positive integer")
        if settings.chunk_overlap >= settings.chunk_size if hasattr(settings, "chunk_size") else False:
            _issue(result, "chunk_overlap", "must be less than chunk_size")

    return result
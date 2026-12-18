"""LLM provider interfaces (M1)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


class ProviderError(Exception):
    """Base provider execution error."""


class ProviderTimeoutError(ProviderError):
    """Raised when a provider request times out."""


class ProviderUnavailableError(ProviderError):
    """Raised when a provider cannot be reached."""


class ProviderHTTPError(ProviderError):
    """Raised when a provider returns an HTTP error."""


class ProviderResponseError(ProviderError):
    """Raised when a provider response is malformed or missing required fields."""


@dataclass
class GenerationResult:
    text: str
    model: str | None = None
    provider: str | None = None
    usage: dict[str, Any] | None = None  # N/A if unavailable; never estimated
    latency_ms: float | None = None
    raw: dict[str, Any] = field(default_factory=dict)


class LLMProvider(ABC):
    @abstractmethod
    def generate(self, prompt: str, **kwargs: Any) -> GenerationResult:
        raise NotImplementedError

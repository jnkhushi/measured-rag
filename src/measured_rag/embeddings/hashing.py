"""Deterministic lightweight embedder for CPU/local fallback (no downloads)."""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field

from .base import Embedder

_TOKEN_RE = re.compile(r"[A-Za-z0-9_\-]+")


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


@dataclass
class HashingEmbedder(Embedder):
    dimension: int = 384
    normalize: bool = True
    _cache: dict[str, list[float]] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.dimension, int) or isinstance(self.dimension, bool) or self.dimension <= 0:
            raise ValueError("dimension must be a positive integer")

    @property
    def model_id(self) -> str:
        return f"hashing-{self.dimension}"

    @property
    def embedding_type(self) -> str:
        """Stable embedder type identifier for index metadata/compatibility."""
        return "hashing"

    def _embed_one(self, text: str) -> list[float]:
        if text in self._cache:
            return list(self._cache[text])
        vec = [0.0] * self.dimension
        tokens = _tokenize(text) or [text.lower()[:32] or ""]
        for tok in tokens:
            h = hashlib.md5(tok.encode("utf-8")).digest()
            idx = int.from_bytes(h[:4], "little") % self.dimension
            sign = 1.0 if (h[4] & 1) == 0 else -1.0
            vec[idx] += sign
        # add a character n-gram signal for short strings
        for i in range(max(0, len(text) - 2)):
            ng = text[i : i + 3].lower()
            h = hashlib.sha1(ng.encode("utf-8")).digest()
            idx = int.from_bytes(h[:4], "little") % self.dimension
            vec[idx] += 0.2
        if self.normalize:
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vec = [v / norm for v in vec]
        self._cache[text] = list(vec)
        return vec

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

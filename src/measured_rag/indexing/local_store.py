"""Persistent local vector/chunk store for CPU-friendly default mode (stdlib-only)."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from measured_rag.domain.entities import Chunk, Document, RankedResult


class LocalVectorStoreError(ValueError):
    """Base validation/data error for LocalVectorStore."""


# Explicit sentinel meaning "not reliably known for this (legacy) index" - never guessed.
LEGACY_METADATA_UNAVAILABLE = None


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    # deterministic accumulation; assumes validated, equal-length vectors
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b, strict=True):
        fx = float(x)
        fy = float(y)
        dot += fx * fy
        na += fx * fx
        nb += fy * fy
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return dot / (math.sqrt(na) * math.sqrt(nb))


def _serialize_provenance(document: Document) -> dict[str, Any] | None:
    prov = getattr(document, "provenance", None)
    if prov is None:
        return None
    return {
        "source_url": prov.source_url,
        "title": prov.title,
        "publication_date": prov.publication_date,
        "version": prov.version,
        "license_or_terms": prov.license_or_terms,
    }


def canonical_json_dumps(data: Any) -> str:
    """Deterministic JSON serialization for fingerprints/metadata (no secrets)."""
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_hex_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_hex_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_index_content_fingerprint(state: dict[str, Any]) -> str:
    """Deterministic fingerprint of index content and build-relevant metadata.

    Excludes volatile fields (created_at_utc and stored fingerprint itself) so identical
    content/config yields the same fingerprint.
    """
    content = {
        "schema_version": state.get("schema_version"),
        "embedding_dimension": state.get("embedding_dimension"),
        "embedding_model_id": state.get("embedding_model_id"),
        "embedding_type": state.get("embedding_type"),
        "embedding_normalize": state.get("embedding_normalize"),
        "chunking": state.get("chunking"),
        "index_version": state.get("index_version"),
        "source_manifest": state.get("source_manifest"),
        "source_documents": state.get("source_documents"),
        "sources": state.get("sources"),
        "chunks": state.get("chunks"),
        "embeddings": state.get("embeddings"),
    }
    return sha256_hex_text(canonical_json_dumps(content))


class LocalVectorStore:
    """JSON-persisted local vector index with cosine similarity search."""

    schema_version = 1

    def __init__(
        self,
        path: str | Path,
        embedding_dimension: int | None = None,
        embedding_model_id: str | None = None,
        index_version: str | None = None,
        *,
        auto_load: bool = True,
        # additive reproducibility metadata (optional; never guessed on load)
        embedding_type: str | None = None,
        embedding_normalize: bool | None = None,
        chunking: dict[str, Any] | None = None,
        source_manifest: dict[str, Any] | None = None,
        source_documents: list[dict[str, Any]] | None = None,
        created_at_utc: str | None = None,
    ) -> None:
        self.path = Path(path)
        self.embedding_dimension = self._validate_optional_dimension(embedding_dimension)
        self.embedding_model_id = embedding_model_id
        self.index_version = index_version
        # additive metadata (may be LEGACY_METADATA_UNAVAILABLE for legacy indexes)
        self.embedding_type = embedding_type
        self.embedding_normalize = embedding_normalize
        self.chunking = copy.deepcopy(chunking) if isinstance(chunking, dict) else chunking
        self.source_manifest = copy.deepcopy(source_manifest) if isinstance(source_manifest, dict) else source_manifest
        self.source_documents = copy.deepcopy(source_documents) if isinstance(source_documents, list) else source_documents
        self.created_at_utc = created_at_utc
        self.index_content_fingerprint: str | None = None
        self._sources: dict[str, dict[str, Any]] = {}
        self._chunks: dict[str, dict[str, Any]] = {}
        self._embeddings: dict[str, list[float]] = {}
        self._legacy_loaded: bool = False
        if auto_load:
            self.load()

    @staticmethod
    def _validate_optional_dimension(dimension: int | None) -> int | None:
        if dimension is None:
            return None
        if not isinstance(dimension, int) or isinstance(dimension, bool) or dimension <= 0:
            raise LocalVectorStoreError("embedding_dimension must be a positive integer")
        return dimension

    def _validate_optional_metadata(self) -> None:
        if self.embedding_type is not None and not isinstance(self.embedding_type, str):
            raise LocalVectorStoreError("embedding_type must be a string or null")
        if self.embedding_normalize is not None and not isinstance(self.embedding_normalize, bool):
            raise LocalVectorStoreError("embedding_normalize must be a boolean or null")
        if self.chunking is not None and not isinstance(self.chunking, dict):
            raise LocalVectorStoreError("chunking must be an object or null")
        if self.source_manifest is not None and not isinstance(self.source_manifest, dict):
            raise LocalVectorStoreError("source_manifest must be an object or null")
        if self.source_documents is not None and not isinstance(self.source_documents, list):
            raise LocalVectorStoreError("source_documents must be a list or null")
        if self.created_at_utc is not None and not isinstance(self.created_at_utc, str):
            raise LocalVectorStoreError("created_at_utc must be a string or null")
        if self.index_content_fingerprint is not None and not isinstance(self.index_content_fingerprint, str):
            raise LocalVectorStoreError("index_content_fingerprint must be a string or null")

    def _metadata_state(self, include_fingerprint: bool = True) -> dict[str, Any]:
        state: dict[str, Any] = {
            "embedding_type": self.embedding_type,
            "embedding_normalize": self.embedding_normalize,
            "chunking": copy.deepcopy(self.chunking) if isinstance(self.chunking, dict) else self.chunking,
            "source_manifest": copy.deepcopy(self.source_manifest) if isinstance(self.source_manifest, dict) else self.source_manifest,
            "source_documents": copy.deepcopy(self.source_documents) if isinstance(self.source_documents, list) else self.source_documents,
            "created_at_utc": self.created_at_utc,
        }
        if include_fingerprint:
            state["index_content_fingerprint"] = self.index_content_fingerprint
        return state

    def _state(self) -> dict[str, Any]:
        self._validate_optional_metadata()
        state: dict[str, Any] = {
            "schema_version": self.schema_version,
            "embedding_dimension": self.embedding_dimension,
            "embedding_model_id": self.embedding_model_id,
            "index_version": self.index_version,
            "sources": self._sources,
            "chunks": self._chunks,
            "embeddings": self._embeddings,
        }
        state.update(self._metadata_state(include_fingerprint=True))
        # compute/update deterministic fingerprint from current content+metadata (excludes volatile/stored fp)
        state["index_content_fingerprint"] = compute_index_content_fingerprint(state)
        self.index_content_fingerprint = state["index_content_fingerprint"]
        return state

    def load(self) -> None:
        if getattr(self, "_closed", False):
            raise LocalVectorStoreError("cannot load a closed store")
        if not self.path.exists():
            # keep configured/empty state
            return
        try:
            raw = self.path.read_text(encoding="utf-8")
        except OSError as exc:
            raise LocalVectorStoreError(f"failed to read index: {exc}") from exc
        if raw.strip() == "":
            # treat empty file as malformed persisted index
            raise LocalVectorStoreError("malformed index: empty file")
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise LocalVectorStoreError(f"malformed index JSON: {exc.msg}") from exc
        self._validate_and_set_loaded(data)

    def close(self) -> None:
        """Release request-owned in-memory index data.

        ``LocalVectorStore`` does not own external handles or native resources; it
        owns only Python data structures. This method releases those structures
        after a request-scoped store is no longer needed. It is idempotent and
        must not be called on a store shared by another caller.
        """
        if getattr(self, "_closed", False):
            return
        self._closed = True
        self._sources.clear()
        self._chunks.clear()
        self._embeddings.clear()

    def _validate_and_set_loaded(self, data: Any) -> None:
        if not isinstance(data, dict):
            raise LocalVectorStoreError("malformed index: root must be an object")
        schema = data.get("schema_version", self.schema_version)
        if schema != self.schema_version:
            raise LocalVectorStoreError(f"unsupported schema_version: {schema!r}")
        dim = data.get("embedding_dimension")
        if dim is not None:
            dim = self._validate_optional_dimension(dim)
        model_id = data.get("embedding_model_id")
        if model_id is not None and not isinstance(model_id, str):
            raise LocalVectorStoreError("embedding_model_id must be a string or null")
        idx_ver = data.get("index_version")
        if idx_ver is not None and not isinstance(idx_ver, str):
            raise LocalVectorStoreError("index_version must be a string or null")

        # additive metadata (optional; legacy indexes may omit -> explicit unavailable)
        has_additive = any(
            k in data
            for k in (
                "embedding_type",
                "embedding_normalize",
                "chunking",
                "source_manifest",
                "source_documents",
                "created_at_utc",
                "index_content_fingerprint",
            )
        )
        embedding_type = data.get("embedding_type", LEGACY_METADATA_UNAVAILABLE)
        if embedding_type is not None and not isinstance(embedding_type, str):
            raise LocalVectorStoreError("embedding_type must be a string or null")
        embedding_normalize = data.get("embedding_normalize", LEGACY_METADATA_UNAVAILABLE)
        if embedding_normalize is not None and not isinstance(embedding_normalize, bool):
            raise LocalVectorStoreError("embedding_normalize must be a boolean or null")
        chunking = data.get("chunking", LEGACY_METADATA_UNAVAILABLE)
        if chunking is not None and not isinstance(chunking, dict):
            raise LocalVectorStoreError("chunking must be an object or null")
        source_manifest = data.get("source_manifest", LEGACY_METADATA_UNAVAILABLE)
        if source_manifest is not None and not isinstance(source_manifest, dict):
            raise LocalVectorStoreError("source_manifest must be an object or null")
        source_documents = data.get("source_documents", LEGACY_METADATA_UNAVAILABLE)
        if source_documents is not None and not isinstance(source_documents, list):
            raise LocalVectorStoreError("source_documents must be a list or null")
        created_at_utc = data.get("created_at_utc", LEGACY_METADATA_UNAVAILABLE)
        if created_at_utc is not None and not isinstance(created_at_utc, str):
            raise LocalVectorStoreError("created_at_utc must be a string or null")
        index_content_fingerprint = data.get("index_content_fingerprint", LEGACY_METADATA_UNAVAILABLE)
        if index_content_fingerprint is not None and not isinstance(index_content_fingerprint, str):
            raise LocalVectorStoreError("index_content_fingerprint must be a string or null")

        sources = data.get("sources", {})
        chunks = data.get("chunks", {})
        embeddings = data.get("embeddings", {})
        if not isinstance(sources, dict) or not isinstance(chunks, dict) or not isinstance(embeddings, dict):
            raise LocalVectorStoreError("malformed index: sources/chunks/embeddings must be objects")

        # validate embeddings and consistency
        validated_embeddings: dict[str, list[float]] = {}
        for cid, vec in embeddings.items():
            if not isinstance(cid, str) or not cid:
                raise LocalVectorStoreError("embedding keys must be non-empty strings")
            v = self._validate_vector(vec, expected_dimension=dim, context=f"embedding[{cid}]")
            if dim is None:
                dim = len(v)
            validated_embeddings[cid] = v

        # validate chunks
        validated_chunks: dict[str, dict[str, Any]] = {}
        for cid, rec in chunks.items():
            if not isinstance(cid, str) or not cid:
                raise LocalVectorStoreError("chunk keys must be non-empty strings")
            if not isinstance(rec, dict):
                raise LocalVectorStoreError(f"chunk[{cid}] must be an object")
            rid = rec.get("id", cid)
            if rid != cid or not isinstance(rid, str):
                raise LocalVectorStoreError(f"chunk[{cid}] has invalid or mismatched id")
            doc_id = rec.get("document_id")
            if not isinstance(doc_id, str) or not doc_id:
                raise LocalVectorStoreError(f"chunk[{cid}] missing valid document_id")
            text = rec.get("text")
            if not isinstance(text, str):
                raise LocalVectorStoreError(f"chunk[{cid}] text must be a string")
            enriched = rec.get("enriched_text")
            if enriched is not None and not isinstance(enriched, str):
                raise LocalVectorStoreError(f"chunk[{cid}] enriched_text must be string or null")
            meta = rec.get("metadata", {})
            if meta is None:
                meta = {}
            if not isinstance(meta, dict):
                raise LocalVectorStoreError(f"chunk[{cid}] metadata must be an object")
            validated_chunks[cid] = {
                "id": cid,
                "document_id": doc_id,
                "text": text,
                "enriched_text": enriched,
                "metadata": copy.deepcopy(meta),
            }

        # validate sources
        validated_sources: dict[str, dict[str, Any]] = {}
        for sid, rec in sources.items():
            if not isinstance(sid, str) or not sid:
                raise LocalVectorStoreError("source keys must be non-empty strings")
            if not isinstance(rec, dict):
                raise LocalVectorStoreError(f"source[{sid}] must be an object")
            rid = rec.get("id", sid)
            if rid != sid or not isinstance(rid, str):
                raise LocalVectorStoreError(f"source[{sid}] has invalid or mismatched id")
            meta = rec.get("metadata", {})
            if meta is None:
                meta = {}
            if not isinstance(meta, dict):
                raise LocalVectorStoreError(f"source[{sid}] metadata must be an object")
            prov = rec.get("provenance")
            if prov is not None and not isinstance(prov, dict):
                raise LocalVectorStoreError(f"source[{sid}] provenance must be an object or null")
            validated_sources[sid] = {
                "id": sid,
                "metadata": copy.deepcopy(meta),
                "provenance": copy.deepcopy(prov) if prov is not None else None,
            }
            # optional content if present
            if "content" in rec:
                content = rec["content"]
                if content is not None and not isinstance(content, str):
                    raise LocalVectorStoreError(f"source[{sid}] content must be string or null")
                validated_sources[sid]["content"] = content

        # consistency: embeddings require chunks
        for cid in validated_embeddings:
            if cid not in validated_chunks:
                raise LocalVectorStoreError(f"embedding references missing chunk: {cid}")

        # compatibility with configured identity/dimension (never silently overwrite incompatible index)
        self._assert_compatible_index(model_id=model_id, dimension=dim)

        self._sources = validated_sources
        self._chunks = validated_chunks
        self._embeddings = validated_embeddings
        self.embedding_dimension = dim
        self.embedding_model_id = model_id if model_id is not None else self.embedding_model_id
        self.index_version = idx_ver if idx_ver is not None else self.index_version
        self.embedding_type = embedding_type
        self.embedding_normalize = embedding_normalize
        self.chunking = copy.deepcopy(chunking) if isinstance(chunking, dict) else chunking
        self.source_manifest = copy.deepcopy(source_manifest) if isinstance(source_manifest, dict) else source_manifest
        self.source_documents = copy.deepcopy(source_documents) if isinstance(source_documents, list) else source_documents
        self.created_at_utc = created_at_utc
        self.index_content_fingerprint = index_content_fingerprint
        self._legacy_loaded = not has_additive

    def _assert_compatible_index(self, model_id: str | None, dimension: int | None) -> None:
        # compare against existing loaded/configured state as applicable
        if (
            self.embedding_model_id is not None
            and model_id is not None
            and self.embedding_model_id != model_id
        ):
            raise LocalVectorStoreError(
                f"incompatible embedding_model_id: index has {model_id!r}, expected {self.embedding_model_id!r}"
            )
        if (
            self.embedding_dimension is not None
            and dimension is not None
            and self.embedding_dimension != dimension
        ):
            raise LocalVectorStoreError(
                f"incompatible embedding dimension: index has {dimension}, expected {self.embedding_dimension}"
            )

    def _validate_vector(
        self, vector: Any, expected_dimension: int | None = None, context: str = "embedding"
    ) -> list[float]:
        if isinstance(vector, (str, bytes)) or not isinstance(vector, Sequence):
            raise LocalVectorStoreError(f"{context} must be a sequence of numbers")
        vals = list(vector)
        if len(vals) == 0:
            raise LocalVectorStoreError(f"{context} must not be empty")
        out: list[float] = []
        for v in vals:
            if not _is_finite_number(v):
                raise LocalVectorStoreError(f"{context} contains invalid value (bool/NaN/inf/non-number)")
            out.append(float(v))
        dim = expected_dimension if expected_dimension is not None else self.embedding_dimension
        if dim is not None and len(out) != dim:
            raise LocalVectorStoreError(
                f"{context} dimension mismatch: expected {dim}, got {len(out)}"
            )
        return out

    def save(self) -> None:
        from measured_rag.deployment import ensure_writable

        ensure_writable("writing an index")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = self._state()
        # deterministic serialization
        fd, tmp_path = tempfile.mkstemp(
            dir=str(self.path.parent), prefix=f".{self.path.name}.", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
                json.dump(data, f, sort_keys=True, indent=2, ensure_ascii=False)
                f.write("\n")
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, self.path)
        except Exception:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
            raise

    def reload(self) -> None:
        self.load()

    def set_build_metadata(
        self,
        *,
        embedding_type: str | None = None,
        embedding_normalize: bool | None = None,
        chunking: dict[str, Any] | None = None,
        source_manifest: dict[str, Any] | None = None,
        source_documents: list[dict[str, Any]] | None = None,
        created_at_utc: str | None = None,
        index_version: str | None = None,
    ) -> None:
        """Set additive build metadata explicitly (no guessing)."""
        if embedding_type is not None or self.embedding_type is None:
            self.embedding_type = embedding_type
        if embedding_normalize is not None or self.embedding_normalize is None:
            self.embedding_normalize = embedding_normalize
        if chunking is not None:
            self.chunking = copy.deepcopy(chunking) if isinstance(chunking, dict) else chunking
        if source_manifest is not None:
            self.source_manifest = copy.deepcopy(source_manifest) if isinstance(source_manifest, dict) else source_manifest
        if source_documents is not None:
            self.source_documents = copy.deepcopy(source_documents) if isinstance(source_documents, list) else source_documents
        if created_at_utc is not None:
            self.created_at_utc = created_at_utc
        if index_version is not None:
            self.index_version = index_version

    def get_index_metadata(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "embedding_dimension": self.embedding_dimension,
            "embedding_model_id": self.embedding_model_id,
            "embedding_type": self.embedding_type,
            "embedding_normalize": self.embedding_normalize,
            "chunking": copy.deepcopy(self.chunking) if isinstance(self.chunking, dict) else self.chunking,
            "source_manifest": copy.deepcopy(self.source_manifest) if isinstance(self.source_manifest, dict) else self.source_manifest,
            "source_documents": copy.deepcopy(self.source_documents) if isinstance(self.source_documents, list) else self.source_documents,
            "created_at_utc": self.created_at_utc,
            "index_version": self.index_version,
            "index_content_fingerprint": self.index_content_fingerprint,
            "legacy_metadata_unavailable": bool(self._legacy_loaded),
        }

    def resolve_embedding_spec(self) -> dict[str, Any]:
        """Resolve effective embedding spec for runtime compatibility.

        Preserves legacy hashing-384 behavior when metadata is unavailable; reports unknown
        when required config cannot be determined safely for non-legacy/non-hashing indexes.
        """
        dim = self.embedding_dimension
        model = self.embedding_model_id
        etype = self.embedding_type
        normalize = self.embedding_normalize

        if etype is None and isinstance(model, str) and model.startswith("hashing-"):
            etype = "hashing"

        legacy_hash_default = (
            (etype in (None, "hashing"))
            and (model in (None, "hashing-384"))
            and (dim in (None, 384))
        )
        if etype is None and legacy_hash_default:
            etype = "hashing"
            if model is None:
                model = "hashing-384" if dim in (None, 384) else f"hashing-{dim}"
            if dim is None:
                dim = 384
            if normalize is None:
                normalize = True  # established project default for legacy hashing indexes

        if etype == "hashing" and isinstance(model, str) and model.startswith("hashing-"):
            try:
                m_dim = int(model.split("-", 1)[1])
            except Exception:
                m_dim = None
            if m_dim and dim is None:
                dim = m_dim
        if etype == "hashing" and normalize is None and legacy_hash_default:
            normalize = True

        unknown = (etype is None) or (dim is None)
        return {
            "embedding_type": etype,
            "embedding_model_id": model,
            "embedding_dimension": dim,
            "embedding_normalize": normalize,
            "legacy_defaulted": bool(self._legacy_loaded and legacy_hash_default),
            "unknown": bool(unknown),
        }

    def _ensure_model_compatible(self, embedding_model_id: str | None) -> None:
        if embedding_model_id is None:
            return
        if self.embedding_model_id is None:
            self.embedding_model_id = embedding_model_id
            return
        if self.embedding_model_id != embedding_model_id:
            raise LocalVectorStoreError(
                f"incompatible embedding_model_id: store has {self.embedding_model_id!r}, got {embedding_model_id!r}"
            )

    def upsert_document(self, document: Document) -> None:
        rec = {
            "id": document.id,
            "metadata": copy.deepcopy(document.metadata or {}),
            "provenance": _serialize_provenance(document),
        }
        # preserve content if available (not required by search, but useful)
        content = getattr(document, "content", None)
        if content is not None:
            rec["content"] = content
        self._sources[document.id] = rec
        self.save()

    def upsert_chunk(
        self,
        chunk: Chunk,
        embedding: Sequence[float],
        document: Document | None = None,
        embedding_model_id: str | None = None,
    ) -> None:
        self._ensure_model_compatible(embedding_model_id)
        vec = self._validate_vector(embedding, context=f"chunk[{chunk.id}] embedding")
        if self.embedding_dimension is None:
            self.embedding_dimension = len(vec)
        elif len(vec) != self.embedding_dimension:
            raise LocalVectorStoreError(
                f"chunk[{chunk.id}] embedding dimension mismatch: expected {self.embedding_dimension}, got {len(vec)}"
            )

        if document is not None:
            self._sources[document.id] = {
                "id": document.id,
                "metadata": copy.deepcopy(document.metadata or {}),
                "provenance": _serialize_provenance(document),
                **({"content": document.content} if getattr(document, "content", None) is not None else {}),
            }
        elif chunk.document_id not in self._sources:
            # ensure document-to-chunk relationship remains representable
            self._sources[chunk.document_id] = {
                "id": chunk.document_id,
                "metadata": {},
                "provenance": None,
            }

        self._chunks[chunk.id] = {
            "id": chunk.id,
            "document_id": chunk.document_id,
            "text": chunk.text,
            "enriched_text": chunk.enriched_text,
            "metadata": copy.deepcopy(chunk.metadata or {}),
        }
        self._embeddings[chunk.id] = vec
        self.save()

    def upsert(
        self,
        chunks: Sequence[Chunk],
        embeddings: Sequence[Sequence[float]],
        documents: Sequence[Document] | None = None,
        embedding_model_id: str | None = None,
    ) -> None:
        if len(chunks) != len(embeddings):
            raise LocalVectorStoreError("chunks and embeddings must have the same length")
        self._ensure_model_compatible(embedding_model_id)
        doc_map = {d.id: d for d in (documents or [])}
        # validate all first to avoid partial incompatible mutation
        prepared: list[tuple[Chunk, list[float]]] = []
        dim = self.embedding_dimension
        for chunk, emb in zip(chunks, embeddings, strict=True):
            vec = self._validate_vector(emb, expected_dimension=dim, context=f"chunk[{chunk.id}] embedding")
            if dim is None:
                dim = len(vec)
            prepared.append((chunk, vec))

        # apply
        if self.embedding_dimension is None and dim is not None:
            self.embedding_dimension = dim
        for chunk, vec in prepared:
            document = doc_map.get(chunk.document_id)
            if document is not None:
                self._sources[document.id] = {
                    "id": document.id,
                    "metadata": copy.deepcopy(document.metadata or {}),
                    "provenance": _serialize_provenance(document),
                    **({"content": document.content} if getattr(document, "content", None) is not None else {}),
                }
            elif chunk.document_id not in self._sources:
                self._sources[chunk.document_id] = {"id": chunk.document_id, "metadata": {}, "provenance": None}
            self._chunks[chunk.id] = {
                "id": chunk.id,
                "document_id": chunk.document_id,
                "text": chunk.text,
                "enriched_text": chunk.enriched_text,
                "metadata": copy.deepcopy(chunk.metadata or {}),
            }
            self._embeddings[chunk.id] = vec
        self.save()

    def search(self, query_vector: Sequence[float], top_k: int = 5, **kwargs: Any) -> list[RankedResult]:
        if top_k <= 0 or not self._embeddings:
            return []
        q = self._validate_vector(query_vector, context="query_vector")
        scored: list[tuple[float, str]] = []
        for cid, vec in self._embeddings.items():
            score = _cosine_similarity(q, vec)
            scored.append((score, cid))
        scored.sort(key=lambda x: (-x[0], x[1]))
        results: list[RankedResult] = []
        for rank, (score, cid) in enumerate(scored[:top_k], start=1):
            chunk = self._chunks.get(cid, {})
            meta = copy.deepcopy(chunk.get("metadata") or {})
            results.append(
                RankedResult(
                    chunk_id=cid,
                    score=float(score),
                    rank=rank,
                    source="dense_vector",
                    metadata=meta,
                )
            )
        return results

    def get_chunk(self, chunk_id: str) -> dict[str, Any] | None:
        rec = self._chunks.get(chunk_id)
        return copy.deepcopy(rec) if rec is not None else None

    def get_source(self, document_id: str) -> dict[str, Any] | None:
        rec = self._sources.get(document_id)
        return copy.deepcopy(rec) if rec is not None else None

    def chunk_texts(self) -> dict[str, str]:
        return {cid: rec.get("text", "") for cid, rec in self._chunks.items()}

    def all_chunks(self) -> list[dict[str, Any]]:
        return [copy.deepcopy(self._chunks[cid]) for cid in sorted(self._chunks.keys())]

    def count_chunks(self) -> int:
        return len(self._chunks)

    def has_chunk(self, chunk_id: str) -> bool:
        return chunk_id in self._chunks

    def remove_document_chunks(self, document_id: str) -> int:
        """Remove all chunks and embeddings associated with a document.

        Returns the number of chunks removed.
        """
        ids_to_remove = [
            cid for cid, rec in self._chunks.items()
            if rec.get("document_id") == document_id
        ]
        for cid in ids_to_remove:
            self._chunks.pop(cid, None)
            self._embeddings.pop(cid, None)
        if ids_to_remove:
            self.save()
        return len(ids_to_remove)

    def remove_document_metadata(self, document_id: str) -> bool:
        """Remove the document-level source record for a document.

        Returns True if a record was removed.
        """
        removed = document_id in self._sources
        if removed:
            self._sources.pop(document_id, None)
            self.save()
        return removed

    def snapshot_all(self) -> tuple[dict[str, dict[str, Any]], dict[str, list[float]], dict[str, dict[str, Any]]]:
        """Return detached copies of all chunks, embeddings, and source metadata.

        Caller must hold the process-wide transaction mutex and exclusive OS
        file lock before calling this method. Returns deep copies so the
        caller cannot mutate internal state.
        """
        return (
            {cid: copy.deepcopy(rec) for cid, rec in self._chunks.items()},
            {cid: list(vec) for cid, vec in self._embeddings.items()},
            {doc_id: copy.deepcopy(rec) for doc_id, rec in self._sources.items()},
        )

    def replace_document_state(
        self,
        document_id: str,
        previous_source_or_None: dict[str, Any] | None,
        previous_chunks: list[dict[str, Any]],
        previous_embeddings: dict[str, list[float]],
    ) -> None:
        """Replace the complete affected-document index state atomically.

        Removes all current chunks and embeddings for ``document_id`` and the
        current source metadata for the document, then restores the previous
        source metadata (if any), chunks, and embeddings. Unrelated documents
        are preserved. The operation is idempotent and safe to repeat after
        interruption.
        """
        # Validate input before mutating in-memory state.
        chunk_ids: set[str] = set()
        for rec in previous_chunks:
            if not isinstance(rec, dict):
                raise LocalVectorStoreError("previous chunk must be an object")
            cid = rec.get("id")
            if not isinstance(cid, str) or not cid:
                raise LocalVectorStoreError("previous chunk must have a non-empty string id")
            if rec.get("document_id") != document_id:
                raise LocalVectorStoreError(
                    f"previous chunk {cid} does not belong to document {document_id}"
                )
            if cid in chunk_ids:
                raise LocalVectorStoreError(f"duplicate previous chunk id: {cid}")
            chunk_ids.add(cid)
            text = rec.get("text")
            if not isinstance(text, str):
                raise LocalVectorStoreError(f"previous chunk {cid} text must be a string")
        for cid in previous_embeddings:
            if cid not in chunk_ids:
                raise LocalVectorStoreError(
                    f"previous embedding {cid} has no corresponding previous chunk"
                )
            vec = self._validate_vector(
                previous_embeddings[cid],
                expected_dimension=self.embedding_dimension,
                context=f"previous embedding[{cid}]",
            )
            previous_embeddings[cid] = vec

        # Remove all current target-document chunks, embeddings, and source metadata.
        ids_to_remove = [
            cid for cid, rec in self._chunks.items() if rec.get("document_id") == document_id
        ]
        for cid in ids_to_remove:
            self._chunks.pop(cid, None)
            self._embeddings.pop(cid, None)
        self._sources.pop(document_id, None)

        # Restore previous source metadata if it existed.
        if previous_source_or_None is not None:
            self._sources[document_id] = {
                "id": document_id,
                "metadata": copy.deepcopy(previous_source_or_None.get("metadata", {})),
                "provenance": copy.deepcopy(previous_source_or_None.get("provenance")),
                **(
                    {"content": previous_source_or_None["content"]}
                    if previous_source_or_None.get("content") is not None
                    else {}
                ),
            }

        # Restore previous chunks and embeddings.
        for rec in previous_chunks:
            cid = rec["id"]
            self._chunks[cid] = {
                "id": cid,
                "document_id": document_id,
                "text": rec["text"],
                "enriched_text": rec.get("enriched_text"),
                "metadata": copy.deepcopy(rec.get("metadata") or {}),
            }
        for cid, vec in previous_embeddings.items():
            self._embeddings[cid] = vec

        self.save()

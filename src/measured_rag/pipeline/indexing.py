"""CPU-local indexing workflow: ingest -> chunk -> embed -> persist to LocalVectorStore."""

from __future__ import annotations

import os
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from measured_rag.chunking.fixed import FixedSizeChunker
from measured_rag.domain.entities import Chunk, Document
from measured_rag.embeddings.base import Embedder
from measured_rag.embeddings.hashing import HashingEmbedder
from measured_rag.indexing.local_store import LocalVectorStore, sha256_hex_file, sha256_hex_text
from measured_rag.ingestion.loader import load_manifest_documents


def _utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _safe_resolve(path: Path) -> str:
    try:
        return str(path.resolve())
    except Exception:
        return str(path)


def _doc_content_fingerprint(document: Document) -> str | None:
    content = getattr(document, "content", None)
    if not isinstance(content, str):
        return None
    return sha256_hex_text(content)


def _manifest_metadata(manifest_path: Path) -> dict[str, Any]:
    info: dict[str, Any] = {
        "path": str(manifest_path),
        "resolved_path": _safe_resolve(manifest_path),
        "sha256": None,
    }
    try:
        if manifest_path.exists() and manifest_path.is_file():
            info["sha256"] = sha256_hex_file(manifest_path)
    except Exception:
        info["sha256"] = None
    return info


def _embedder_metadata(embedder: Embedder, explicit_model_id: str | None) -> dict[str, Any]:
    model_id = explicit_model_id or getattr(embedder, "model_id", None)
    etype = getattr(embedder, "embedding_type", None)
    if etype is None and isinstance(model_id, str) and model_id.startswith("hashing-"):
        etype = "hashing"
    # explicit boolean only when available; never guessed
    normalize = getattr(embedder, "normalize", None)
    if normalize is not None and not isinstance(normalize, bool):
        normalize = None
    dimension = getattr(embedder, "dimension", None)
    if not isinstance(dimension, int) or isinstance(dimension, bool) or dimension <= 0:
        dimension = None
    return {
        "embedding_type": etype,
        "embedding_model_id": model_id,
        "embedding_dimension": dimension,
        "embedding_normalize": normalize,
        "embedder_class": f"{embedder.__class__.__module__}.{embedder.__class__.__name__}",
    }


def _chunking_metadata(chunker: FixedSizeChunker) -> dict[str, Any]:
    return {
        "strategy": "fixed",
        "chunk_size": getattr(chunker, "chunk_size", None),
        "chunk_overlap": getattr(chunker, "chunk_overlap", None),
        "chunker_class": f"{chunker.__class__.__module__}.{chunker.__class__.__name__}",
    }


def _source_documents_metadata(documents: list[Document]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for d in documents:
        meta = dict(getattr(d, "metadata", None) or {})
        fp = _doc_content_fingerprint(d)
        entry: dict[str, Any] = {
            "id": d.id,
            "content_sha256": fp,
            "local_path": meta.get("local_path"),
            "source_id": meta.get("source_id", d.id),
        }
        title = d.provenance.title if getattr(d, "provenance", None) else meta.get("title")
        if title is not None:
            entry["title"] = title
        out.append(entry)
    return out


def build_local_index(
    manifest_path: str | Path,
    index_path: str | Path,
    *,
    base_dir: str | Path | None = None,
    chunker: FixedSizeChunker | None = None,
    embedder: Embedder | None = None,
    rebuild: bool = False,
    embedding_model_id: str | None = None,
    index_version: str | None = None,
    settings: Any | None = None,
) -> dict[str, Any]:
    """Build/rebuild a persistent LocalVectorStore index from a manifest.

    - Rejects existing target unless rebuild is explicitly requested.
    - Rebuild is failure-safe: builds and validates in a temporary file, then atomically
      replaces the existing index. On failure the previous valid index remains untouched.
    - Records actual embedding/chunking/manifest metadata when reliably known.
    """
    start = time.perf_counter()
    manifest_path = Path(manifest_path)
    index_path = Path(index_path)

    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    # Never silently replace an existing index
    if index_path.exists() and not rebuild:
        raise FileExistsError(
            f"Index already exists at {index_path}. "
            "Pass rebuild=True (or --rebuild) to explicitly rebuild; this is a destructive operation."
        )

    if chunker is None:
        if settings is not None and hasattr(FixedSizeChunker, "from_settings"):
            chunker = FixedSizeChunker.from_settings(settings)
        else:
            chunker = FixedSizeChunker()

    if embedder is None:
        embedder = HashingEmbedder()

    emb_meta = _embedder_metadata(embedder, embedding_model_id)
    model_id = emb_meta.get("embedding_model_id")
    chunk_meta = _chunking_metadata(chunker)
    manifest_meta = _manifest_metadata(manifest_path)

    # Ensure parent dirs exist safely for new/rebuilt index
    from measured_rag.deployment import ensure_writable

    ensure_writable("building an index")
    index_path.parent.mkdir(parents=True, exist_ok=True)

    # Rebuild strategy: build+validate in separate temp file, then atomic replace.
    # Never delete the existing valid index before replacement is ready.
    temp_target: Path | None = None
    if rebuild and index_path.exists():
        fd, tmp_name = tempfile.mkstemp(
            dir=str(index_path.parent), prefix=f".{index_path.name}.rebuild.", suffix=".tmp"
        )
        os.close(fd)
        temp_target = Path(tmp_name)
        # start from empty temp target
        try:
            if temp_target.exists():
                temp_target.unlink()
        except OSError:
            pass
    else:
        # new index target (or explicit rebuild to a missing path treated as build)
        temp_target = index_path if not index_path.exists() else index_path

    try:
        # For rebuild with existing file, write to temp_target (auto_load False). For fresh build, write to index_path.
        build_path = temp_target
        store = LocalVectorStore(
            build_path,
            embedding_model_id=model_id,
            index_version=index_version,
            auto_load=False,
        )

        documents = load_manifest_documents(manifest_path, base_dir=base_dir)
        src_docs_meta = _source_documents_metadata(documents)

        all_chunks: list[Chunk] = []
        for doc in documents:
            doc_chunks = chunker.chunk(doc)
            all_chunks.extend(doc_chunks)

        texts = [c.text for c in all_chunks]
        vectors = embedder.embed_texts(texts) if texts else []

        # Determine actual dimension from vectors/embedder when available
        actual_dim = emb_meta.get("embedding_dimension")
        if actual_dim is None and vectors:
            actual_dim = len(vectors[0])
        if isinstance(actual_dim, int) and actual_dim > 0:
            store.embedding_dimension = actual_dim

        # If embedder exposes a dimension after encoding, prefer it as actual
        post_dim = getattr(embedder, "dimension", None)
        if isinstance(post_dim, int) and post_dim > 0:
            store.embedding_dimension = post_dim
            actual_dim = post_dim

        doc_by_id = {d.id: d for d in documents}
        if all_chunks:
            store.upsert(
                all_chunks,
                vectors,
                documents=list(doc_by_id.values()),
                embedding_model_id=model_id,
            )
        else:
            for d in documents:
                store.upsert_document(d)
            store.save()

        # Set and persist additive build metadata (actual, known values; unknowns left explicit)
        store.set_build_metadata(
            embedding_type=emb_meta.get("embedding_type"),
            embedding_normalize=emb_meta.get("embedding_normalize"),
            chunking=chunk_meta,
            source_manifest=manifest_meta,
            source_documents=src_docs_meta,
            created_at_utc=_utc_now_iso(),
            index_version=index_version,
        )
        # ensure final state (incl. fingerprint) persisted
        store.save()

        # Validate the built index before replacing existing one
        validated = LocalVectorStore(build_path, auto_load=True)
        if validated.count_chunks() != len(all_chunks):
            raise RuntimeError(
                f"Built index validation failed: chunk count {validated.count_chunks()} != expected {len(all_chunks)}"
            )
        # basic embedding/chunking metadata presence check (recorded as known or explicit null)
        _ = validated.get_index_metadata()

        # Atomic replacement only after successful build+validation
        if rebuild and index_path.exists() and build_path != index_path:
            os.replace(build_path, index_path)
            final_store = LocalVectorStore(index_path, auto_load=True)
        else:
            final_store = validated

    except Exception:
        # Failure-safe: never destroy previous valid index; clean temp build artifact if any
        if rebuild and temp_target is not None and temp_target != index_path:
            try:
                if temp_target.exists():
                    temp_target.unlink()
            except OSError:
                pass
        raise

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    dim = final_store.embedding_dimension or emb_meta.get("embedding_dimension")
    result = {
        "manifest_path": str(manifest_path),
        "index_path": str(index_path),
        "rebuild": bool(rebuild),
        "document_count": len(documents),
        "chunk_count": len(all_chunks),
        "embedding_model_id": model_id,
        "embedding_dimension": dim,
        "embedding_type": final_store.embedding_type,
        "embedding_normalize": final_store.embedding_normalize,
        "index_version": final_store.index_version,
        "indexing_latency_ms": elapsed_ms,
        "chunk_size": chunk_meta.get("chunk_size"),
        "chunk_overlap": chunk_meta.get("chunk_overlap"),
        "chunking": chunk_meta,
        "source_manifest_sha256": manifest_meta.get("sha256"),
        "index_content_fingerprint": final_store.index_content_fingerprint,
        "documents": [
            {
                "id": d.id,
                "title": (d.provenance.title if d.provenance else d.metadata.get("title")),
                "source_url": (d.provenance.source_url if d.provenance else d.metadata.get("source_url")),
            }
            for d in documents
        ],
    }
    return result

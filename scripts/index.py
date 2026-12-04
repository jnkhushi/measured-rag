"""Build a local vector index from a source manifest (CPU-local, no services).

Reuses the existing local indexing pipeline and persists a LocalVectorStore JSON index.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build a local Measured RAG index from a source manifest."
    )
    parser.add_argument(
        "--manifest",
        default="data/raw/source_manifest.yaml",
        help="Path to source manifest YAML (default: data/raw/source_manifest.yaml)",
    )
    parser.add_argument(
        "--index",
        "--index-path",
        dest="index_path",
        required=True,
        help="Path to the output JSON index file (required)",
    )
    parser.add_argument(
        "--base-dir",
        default=None,
        help="Base directory for resolving manifest local_path entries (default: inferred by loader)",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Rebuild the index if the index file already exists",
    )
    parser.add_argument(
        "--embedding-model-id",
        default=None,
        help="Optional embedding model identifier to record in the index",
    )
    parser.add_argument(
        "--index-version",
        default=None,
        help="Optional index version label to record in the index",
    )
    args = parser.parse_args(argv)

    manifest_path = Path(args.manifest)
    if not manifest_path.exists():
        print(f"ERROR: manifest not found: {manifest_path}", file=sys.stderr)
        return 2
    if not manifest_path.is_file():
        print(f"ERROR: manifest is not a file: {manifest_path}", file=sys.stderr)
        return 2

    # Lazy import to keep CLI lightweight and avoid unnecessary runtime deps.
    try:
        from measured_rag.pipeline.indexing import build_local_index

        result = build_local_index(
            manifest_path=manifest_path,
            index_path=args.index_path,
            base_dir=args.base_dir,
            rebuild=args.rebuild,
            embedding_model_id=args.embedding_model_id,
            index_version=args.index_version,
        )
    except FileExistsError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 3
    except Exception as exc:
        print(f"ERROR: failed to build index: {exc}", file=sys.stderr)
        return 1

    print(f"manifest: {result.get('manifest_path')}")
    print(f"index: {result.get('index_path')}")
    print(f"rebuild: {result.get('rebuild')}")
    print(f"documents: {result.get('document_count')}")
    print(f"chunks: {result.get('chunk_count')}")
    print(f"embedding_model_id: {result.get('embedding_model_id')}")
    print(f"embedding_dimension: {result.get('embedding_dimension')}")
    print(f"indexing_latency_ms: {result.get('indexing_latency_ms')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

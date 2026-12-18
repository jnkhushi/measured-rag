"""Run a local RAG query over a persisted index (CPU-local, no services).

Reuses the existing local query pipeline (dense/BM25/hybrid retrieval + extractive generation).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _positive_int(value: str) -> int:
    try:
        ivalue = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if ivalue < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return ivalue


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run a local Measured RAG query against a persisted index."
    )
    parser.add_argument(
        "-q",
        "--question",
        required=True,
        help="Question to answer using retrieved evidence",
    )
    parser.add_argument(
        "--index",
        "--index-path",
        dest="index_path",
        required=True,
        help="Path to the persisted JSON index file (required)",
    )
    parser.add_argument(
        "--strategy",
        choices=["dense", "dense_vector", "vector", "bm25", "hybrid", "hybrid_rrf"],
        default="dense",
        help="Retrieval strategy to use (default: dense)",
    )
    parser.add_argument(
        "--top-k",
        type=_positive_int,
        default=5,
        help="Number of chunks to retrieve (default: 5, must be >= 1)",
    )
    parser.add_argument(
        "--persist-dir",
        default=None,
        help="Optional directory to persist run artifacts (JSON)",
    )
    parser.add_argument(
        "--bm25-k1",
        type=float,
        default=1.5,
        help="BM25 k1 parameter (default: 1.5)",
    )
    parser.add_argument(
        "--bm25-b",
        type=float,
        default=0.75,
        help="BM25 b parameter (default: 0.75)",
    )
    parser.add_argument(
        "--rrf-k",
        type=float,
        default=60,
        help="Reciprocal rank fusion k parameter for hybrid retrieval (default: 60)",
    )
    parser.add_argument(
        "--candidate-k",
        type=int,
        default=None,
        help="Optional per-retriever candidate count for hybrid retrieval (must be >= 1 if set)",
    )
    parser.add_argument(
        "--experiment-id",
        default=None,
        help="Optional experiment identifier to record in the run artifact",
    )
    args = parser.parse_args(argv)

    if args.candidate_k is not None and args.candidate_k < 1:
        print("ERROR: --candidate-k must be >= 1 when provided", file=sys.stderr)
        return 2

    index_path = Path(args.index_path)
    if not index_path.exists():
        print(f"ERROR: index not found: {index_path}", file=sys.stderr)
        return 2
    if not index_path.is_file():
        print(f"ERROR: index is not a file: {index_path}", file=sys.stderr)
        return 2

    # Lazy import to keep CLI lightweight and avoid unnecessary runtime deps.
    try:
        from measured_rag.pipeline.local import run_local_query

        result = run_local_query(
            args.question,
            strategy=args.strategy,
            index_path=index_path,
            top_k=args.top_k,
            bm25_k1=args.bm25_k1,
            bm25_b=args.bm25_b,
            rrf_k=args.rrf_k,
            candidate_k=args.candidate_k,
            persist_dir=args.persist_dir,
            experiment_id=args.experiment_id,
        )
    except Exception as exc:
        print(f"ERROR: query failed: {exc}", file=sys.stderr)
        return 1

    answer_metadata = {}
    artifact = result.get("artifact")
    if artifact is not None:
        answer_metadata = getattr(artifact, "answer_metadata", None) or {}

    print(f"strategy: {result.get('strategy')}")
    print(f"refused: {result.get('refused')}")
    print(f"refusal_reason: {answer_metadata.get('refusal_reason')}")
    citations = result.get("citations") or []
    print(f"citations: {citations}")
    print(f"artifact_path: {result.get('artifact_path')}")
    print("answer:")
    print(result.get("answer", ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

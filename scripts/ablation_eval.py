#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import yaml

from measured_rag.chunking.fixed import FixedSizeChunker
from measured_rag.chunking.paragraph import ParagraphChunker
from measured_rag.chunking.sentence import SentenceChunker
from measured_rag.embeddings.hashing import HashingEmbedder
from measured_rag.indexing.local_store import LocalVectorStore
from measured_rag.pipeline.indexing import build_local_index
from measured_rag.retrieval.bm25 import BM25Retriever
from measured_rag.retrieval.hybrid import HybridRetriever
from measured_rag.retrieval.vector import DenseVectorRetriever

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "data/raw/nist_only_source_manifest.yaml"
SOURCE = "data/raw/nist_csf_2_overview.md"
DATASET = "data/eval/datasets/retrieval_eval_nist_v1.yaml"

def metrics(retrieved_ids, relevant_ids, k):
    topk = retrieved_ids[:k]
    recall = len(set(topk) & set(relevant_ids)) / len(relevant_ids) if relevant_ids else None
    precision = sum(1 for rid in topk if rid in relevant_ids) / len(topk) if topk else 0.0
    mrr = 0.0
    for i, rid in enumerate(topk, 1):
        if rid in relevant_ids:
            mrr = 1.0 / i
            break
    hit = 1.0 if any(rid in relevant_ids for rid in topk) else 0.0
    return {"recall_at_k": recall, "precision_at_k": precision, "mrr": mrr, "hit_rate_at_k": hit}

def main():
    dataset = yaml.safe_load((REPO_ROOT / DATASET).read_text(encoding="utf-8"))
    out_dir = REPO_ROOT / "data/eval/runs/ablation"
    out_dir.mkdir(parents=True, exist_ok=True)
    all_results = []
    configs = []
    for chunk_size in [250, 500, 1000]:
        for overlap in [0, 50, 100]:
            if overlap >= chunk_size:
                continue
            for strategy_name, chunker_cls in [("fixed", FixedSizeChunker), ("sentence", SentenceChunker), ("paragraph", ParagraphChunker)]:
                for dim in [128, 384]:
                    configs.append((chunk_size, overlap, strategy_name, chunker_cls, dim))
    for chunk_size, overlap, strategy_name, chunker_cls, dim in configs:
        exp_id = f"chunk{chunk_size}_overlap{overlap}_{strategy_name}_dim{dim}"
        index_path = REPO_ROOT / "data/index/ablation" / f"{exp_id}.json"
        index_path.parent.mkdir(parents=True, exist_ok=True)
        if index_path.exists():
            index_path.unlink()
        chunker = chunker_cls(chunk_size=chunk_size, chunk_overlap=overlap)
        embedder = HashingEmbedder(dimension=dim, normalize=True)
        t0 = time.perf_counter()
        build_local_index(
            manifest_path=REPO_ROOT / MANIFEST,
            index_path=index_path,
            base_dir=REPO_ROOT,
            chunker=chunker,
            embedder=embedder,
            rebuild=True,
            embedding_model_id=f"hashing-{dim}",
        )
        indexing_time = (time.perf_counter() - t0) * 1000.0
        store = LocalVectorStore(index_path, auto_load=True)
        dense = DenseVectorRetriever(embedder=embedder, store=store)
        bm25 = BM25Retriever.from_store(store)
        hybrid = HybridRetriever(retrievers=[dense, bm25], rrf_k=60, candidate_k=10)
        strategy_map = {"dense": dense, "bm25": bm25, "hybrid": hybrid}
        for q in dataset["queries"]:
            relevant = q.get("relevant_chunk_ids", [])
            for sname, retriever in strategy_map.items():
                t1 = time.perf_counter()
                retrieved = retriever.retrieve(q["query"], top_k=5)
                latency = (time.perf_counter() - t1) * 1000.0
                ids = [r.chunk_id for r in retrieved]
                m = metrics(ids, relevant, 5)
                all_results.append({
                    "experiment_id": exp_id,
                    "chunk_size": chunk_size,
                    "overlap": overlap,
                    "chunker": strategy_name,
                    "embedding_dim": dim,
                    "query_id": q["id"],
                    "strategy": sname,
                    "retrieved_ids": ids,
                    "relevant_ids": relevant,
                    "latency_ms": latency,
                    "metrics": m,
                    "indexing_time_ms": indexing_time,
                    "index_size_bytes": index_path.stat().st_size,
                })
    out = out_dir / "ablation_results.json"
    out.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"wrote {out}")

if __name__ == "__main__":
    main()

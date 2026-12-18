#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import yaml

from measured_rag.embeddings.hashing import HashingEmbedder
from measured_rag.indexing.local_store import LocalVectorStore
from measured_rag.indexing.snapshot import load_readonly_snapshot, load_snapshot_sidecar
from measured_rag.pipeline.local import build_retriever, resolve_query_embedder

REPO_ROOT = Path(__file__).resolve().parents[1]

def metrics(retrieved_ids, relevant_ids, k):
    rr = relevant_ids
    topk = retrieved_ids[:k]
    hits = [1 if rid in rr else 0 for rid in topk]
    recall = len(set(topk) & set(rr)) / len(rr) if rr else None
    precision = sum(hits) / len(topk) if topk else 0.0
    mrr = 0.0
    for i, rid in enumerate(topk, 1):
        if rid in rr:
            mrr = 1.0 / i
            break
    hit = 1.0 if any(rid in rr for rid in topk) else 0.0
    return {"recall_at_k": recall, "precision_at_k": precision, "mrr": mrr, "hit_rate_at_k": hit}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/eval/datasets/retrieval_eval_nist_v1.yaml")
    parser.add_argument("--snapshot-index", default="data/index/snapshots/nist-only-reliability-v1/nist-only-index.json")
    parser.add_argument("--sidecar", default="data/index/snapshots/nist-only-reliability-v1/snapshot.json")
    parser.add_argument("--snapshot-id", default="nist-only-snapshot-v1")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output", default="data/eval/runs/retrieval_eval_nist_v1.json")
    args = parser.parse_args()

    dataset = yaml.safe_load(Path(args.dataset).read_text(encoding="utf-8"))
    sidecar = load_snapshot_sidecar(args.sidecar)
    assert sidecar["snapshot_id"] == args.snapshot_id
    snap = load_readonly_snapshot(args.snapshot_index, sidecar)
    # access underlying store via ReadOnlySnapshot? It has no store. Use LocalVectorStore read-only by loading without mutation? Use snapshot's metadata only. Need store for retrieval. load_readonly_snapshot returns ReadOnlySnapshot with search. Use that.
    embedder = resolve_query_embedder(None) if False else None
    # resolve embedder from snapshot metadata
    meta = snap.get_index_metadata()
    embedder = HashingEmbedder(dimension=meta["embedding_dimension"] or 384, normalize=meta.get("embedding_normalize", True))

    strategies = ["dense", "bm25", "hybrid"]
    results = []
    for q in dataset["queries"]:
        qid = q["id"]
        query = q["query"]
        relevant = q.get("relevant_chunk_ids", [])
        for strategy in strategies:
            retriever = None
            store = None
            # ReadOnlySnapshot doesn't expose store; but retriever needs store. We'll use a LocalVectorStore loaded read-only (auto_load) but no mutation.
            store = LocalVectorStore(args.snapshot_index, auto_load=True)
            retriever = build_retriever(strategy, embedder=embedder, store=store)
            t0 = time.perf_counter()
            retrieved = retriever.retrieve(query, top_k=args.top_k)
            latency = (time.perf_counter()-t0)*1000.0
            ids = [r.chunk_id for r in retrieved]
            m = metrics(ids, relevant, args.top_k)
            results.append({
                "query_id": qid,
                "query": query,
                "strategy": strategy,
                "retrieved_ids": ids,
                "relevant_ids": relevant,
                "latency_ms": latency,
                "metrics": m,
            })

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"snapshot_id": args.snapshot_id, "top_k": args.top_k, "results": results}, indent=2), encoding="utf-8")
    print(f"wrote {out}")

if __name__ == "__main__":
    main()

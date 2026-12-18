# Industry Transformation Roadmap

## Phase 0 (done): Assessment
## Phase 1 (P0): Security & deployment reproducibility
- AuthN/AuthZ, secrets management, path validation, lockfile, Docker/Compose, health checks.
- Acceptance: controlled deployment, no secret leakage, reproducible build.

## Phase 2 (P0/P1): Secure document management
- Upload validation, parsing, versioning, incremental ingestion, deletion, status tracking.

## Phase 3 (P1): Persistence & multi-user
- Metadata DB, user/tenant isolation, document permissions, audit trails.

## Phase 4 (P1): API layer
- FastAPI endpoints, schemas, auth, versioning, background tasks.

## Phase 5 (P2): Retrieval improvements
- Metadata filtering, reranking, query rewriting, dedup.

## Phase 6 (P2): Observability & performance
- Metrics, tracing, load testing, concurrency targets.

## Phase 7 (P2/P3): Continuous evaluation
- Regression detection, groundedness, citation correctness.

Dependencies: Phase 1 before multi-user; Phase 2 before retrieval improvements on new corpus.

## Non-goals
No enterprise microservices, no cloud-only features, no CISA-derived content.

## Preservation
F1-F8 artifacts and baselines remain frozen.
# Industry Architecture Proposal

## Option A — Hardened local-first platform
Retain Streamlit + local store; add auth, upload validation, persistence, observability, deployment packaging. Lower complexity, migration risk. Suitable for small team and controlled environment.

## Option B — API-first modular RAG platform
Add FastAPI layer, persistent DB, background jobs, independent deployable components. Higher complexity, higher scalability, higher migration cost.

## Recommendation
Option A (modular monolith) first. Introduce API layer only when multi-client or background processing needs justify it. Avoid premature microservices.

## Target architecture
Streamlit (or API) -> application services -> domain (retrieval, generation, citation) -> infrastructure (storage, providers, observability). Config validation at startup. Persistent metadata store. Secure ingestion pipeline. Monitoring.

## Mermaid
```mermaid
flowchart LR
  UI[Streamlit UI] --> App[Application Services]
  App --> Domain[Domain: Retrieval/Generation/Citation]
  Domain --> Infra[Infra: Storage/Providers/Observability]
```
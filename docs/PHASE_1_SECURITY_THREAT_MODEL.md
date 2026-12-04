# Phase 1 Security Threat Model

## Assets
Secrets, local data, indexes, evaluation datasets, source manifests.

## Trust boundaries
User -> Streamlit UI -> application services -> local files/vector store -> LLM providers.

## Threats
Path traversal, secret leakage, prompt injection via retrieved docs, sensitive logging, malicious uploads (future).

## Existing mitigations
F2 redaction/path containment, F1 validation, startup gating, .gitignore excludes .env.

## Remaining risks
No auth, no upload workflow yet, incomplete redaction, no lockfile.

## Controls
Secret redaction, path containment, safe errors, docs.
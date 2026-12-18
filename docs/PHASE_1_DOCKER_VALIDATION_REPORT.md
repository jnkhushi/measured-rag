# Phase 1 Docker Validation Report

## Status
**DOCKER VALIDATION DEFERRED — BUILD NOT SUCCESSFULLY VALIDATED (as of 2026-11-30)**

No successful image build has been demonstrated. No application runtime validation inside Docker has been demonstrated. The current evidence supports dependency-download timeouts, not an application-code failure. A future retry requires more reliable download conditions and separate authorization.

## 1. Purpose and validation scope

This report consolidates evidence from two Docker build attempts and a read-only Triton dependency investigation for the Measured RAG project. It establishes the current auditable validation status without modifying dependency configuration, Docker configuration, application code, or protected artifacts.

## 2. Docker environment readiness

- Docker CLI: 29.9.3, engine running.
- WSL 2: operational.
- Docker storage: `D:\docker\DockerDesktopWSL`.
- Base image `python:3.11-slim`: cached locally (sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34, 187 MB).
- No target validation image exists under any attempted tag.
- No containers exist from validation attempts.

## 3. Attempt 1 result

- Build tag: `measured-rag:phase1-validation`.
- Command: `docker build --progress=plain -t measured-rag:phase1-validation .`
- Result: FAILED, exit code 2.
- Stage: 8/8 `RUN pip install --no-cache-dir -e ".[ui]"`.
- Root cause: `ReadTimeoutError` downloading `torch-2.15.0-cp311-cp311-manylinux_2_28_x86_64.whl` at 484.4/539.1 MB.
- No target image created.

## 4. Attempt 2 result

- Build tag: `measured-rag:phase1-validation-20261130-retry1`.
- Command: `docker build --progress=plain -t measured-rag:phase1-validation-20261130-retry1 .`
- Result: FAILED, exit code 2.
- Stage: 8/8 `RUN pip install --no-cache-dir -e ".[ui]"`.
- PyTorch wheel (539.1 MB) downloaded successfully.
- Other large dependency wheels (nvidia_cudnn 519 MB, nvidia_cublas 405 MB, etc.) completed successfully.
- Root cause: `ReadTimeoutError` downloading `triton-3.9.0-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl` at 104.9/285.8 MB.
- No target image created. No cleanup required.

## 5. Triton dependency investigation summary

- `torch==2.15.0` introduces `triton==3.9.0` transitively.
- Lockfile marker: `python_full_version < '3.16' and sys_platform == 'linux'` (uv.lock line 2733).
- The Docker target (Linux, x86_64, Python 3.11) satisfies this marker.
- No direct Triton import exists in application source.
- `HuggingFaceEmbedder` imports `SentenceTransformer` lazily (src/measured_rag/embeddings/huggingface.py).
- Application defaults to CPU (`device="cpu"`).
- Startup validation treats torch as required (startup.py line 43).
- A CPU-only PyTorch alternative has not been verified.
- Dependency configuration and lockfile have not been changed.
- Confirmed (dependency-resolution fact): Triton is a legitimate transitive dependency of the locked PyTorch 2.15.0 distribution, selected under Linux + Python < 3.16 markers. This is correct lockfile behavior.

## 6. Confirmed root-cause classification

The Docker build is correctly resolving declared dependencies. The failure is solely due to unreliable large-file downloads over the network. The dependency configuration is valid; the lockfile resolution is valid for the Docker target platform.

## 7. Why the Docker build remains unvalidated

- No successful image build has been demonstrated.
- No application runtime validation inside Docker has been demonstrated.
- Two attempts failed at the dependency-download stage due to network timeouts.
- The large dependency footprint (torch 539 MB + CUDA wheels totaling ~2 GB) makes downloads fragile.

## 8. Deferred options and risks

- **Retry with stable network:** No changes needed. Risk: repeated timeouts.
- **CPU-only PyTorch:** Requires index change, lockfile regeneration, Dockerfile change. Triton exclusion unverified. Risk: lockfile integrity, runtime breakage.
- **Optional embedding dependencies:** Requires pyproject.toml, startup.py, and import-guard changes. Risk: HuggingFaceEmbedder and startup validation break without extra.
- **Separate UI from inference deps:** Similar to optional group. Risk: application functionality degradation.

None of these options has been implemented or verified.

## 9. Dependency and configuration change statement

No changes were made to `Dockerfile`, `.dockerignore`, `pyproject.toml`, `uv.lock`, `requirements.lock.txt`, application source code, application tests, security implementation, environment configuration, or existing `.venv`. No dependency versions, constraints, extras, or package indexes were modified. No lockfile was regenerated.

## 10. Preservation checks

- Protected artifacts (NIST-only index, manifest, approved content, F1–F8 reports/audits, historical evaluation records) were not modified.
- Existing security implementation approval and isolated reproducibility approval are preserved.
- Existing dependency lockfile findings are preserved.
- CISA licensing issue remains unresolved (UNVERIFIED).
- Protected artifact cryptographic integrity remains UNVERIFIED (no trusted baseline hashes).

## 11. Limitations

- Docker validation is deferred, not approved.
- No successful image build demonstrated.
- No runtime validation inside Docker demonstrated.
- Network instability prevented completion of dependency installation.
- Independent audit is still pending.

## 12. Final outcome

**STATUS: BLOCKED — awaiting Docker build results.** The build failures on torch/triton download timeouts prevent image creation and therefore cannot be validated. All analysis (root cause, lockfile correctness, dependency resolution) is complete and documented above. A retry requires more reliable download conditions and separate authorization (see §8). No container images exist from validation attempts.

(End of file - total 99 lines)

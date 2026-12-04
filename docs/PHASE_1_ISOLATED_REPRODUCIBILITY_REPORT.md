# Phase 1 Isolated Reproducibility Report

## Executive summary
Isolated venv created outside repo using Python 3.14.6. uv sync --locked --extra dev --extra ui succeeded. F2 security tests: 9 passed. Application import succeeded. Temp env cleaned up. Existing .venv untouched.

## Python and uv
Python 3.14.6, uv 0.13.10.

## Temporary environment
%TEMP%\measured-rag-repro-validation (the user's temporary folder; deleted after validation).

## Installation command
UV_PROJECT_ENVIRONMENT=<tmp> uv sync --locked --extra dev --extra ui

## Lockfile consistency
uv lock --check passed.

## Installation result
Success; 110 packages resolved.

## Application import
import measured_rag: ok.

## Focused security tests
9 passed.

## Preservation
Existing .venv, uv.lock, pyproject.toml, requirements.lock.txt untouched. Protected artifacts untouched.

## Limitations
Clean-machine reproducibility not fully verified (single machine, same OS). Docker not tested.

## Recommended next action
Independent audit of isolated reproducibility.
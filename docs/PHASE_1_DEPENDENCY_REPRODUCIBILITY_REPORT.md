# Phase 1 Dependency Reproducibility Report

## Executive summary
uv 0.13.10 installed and used. uv.lock generated with 110 packages. uv lock --check passed. Dry-run shows environment drift but lock is consistent. requirements.lock.txt preserved as historical snapshot.

## Tooling
uv 0.13.10 (pip install uv).

## Lockfile
uv.lock generated. 110 packages resolved.

## Validation
- uv lock --check: passed.
- uv sync --locked --dry-run: shows 22 installs/uninstalls vs current venv (environment drift), but lock consistent.

## Preservation
requirements.lock.txt unchanged. Protected artifacts untouched.

## Remaining limitations
Lockfile not tested via clean install. Docker not updated to use uv.lock. Python 3.14.6 vs requires-python >=3.11.
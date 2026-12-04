# Phase 1 Deployment Reproducibility

- Python 3.11+ required.
- Install: python -m venv .venv; .venv\Scripts\python.exe -m pip install -e ".[dev,ui]"
- No lockfile present; dependency resolution via pyproject.toml. Network required for install.
- Docker not added in Phase 1 (deferred: would require unrelated architectural changes).
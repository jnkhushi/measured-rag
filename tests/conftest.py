"""Pytest configuration and fixtures (M0)."""

from __future__ import annotations

import sys

import pytest


@pytest.fixture(autouse=True)
def _restore_main_module():
    """Undo Streamlit AppTest's replacement of ``sys.modules["__main__"]``.

    AppTest leaves the script it ran registered as ``__main__``. Child processes
    started later with the ``spawn`` method re-execute ``__main__`` before their
    target, so a later cross-process test would run that Streamlit script first.
    ``app/streamlit_public.py`` forces public read-only mode, which made those
    children fail their lock calls with ReadOnlyModeError.
    """
    main = sys.modules.get("__main__")
    yield
    if main is not None:
        sys.modules["__main__"] = main


@pytest.fixture
def sample_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("POSTGRES_PASSWORD", "test_password")
    monkeypatch.setenv("SEED", "123")
    monkeypatch.setenv("EMBEDDING_BATCH_SIZE", "8")

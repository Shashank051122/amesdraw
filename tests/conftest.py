"""Shared pytest fixtures for AmesDraw tests."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _reset_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure tests do not accidentally read developer-specific .env overrides."""
    monkeypatch.setenv("AMESDRAW_LOG_LEVEL", "WARNING")

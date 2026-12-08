"""Shared pytest fixtures to keep test runs deterministic regardless of developer .env."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolate_security_and_qdrant_env(monkeypatch):
    """Ensure local developer .env secrets do not break unrelated unit tests."""
    from src.config import settings

    monkeypatch.delenv("FASTAPI_API_KEY", raising=False)
    monkeypatch.delenv("FASTAPI_REQUIRE_AUTH", raising=False)
    monkeypatch.delenv("CORS_ALLOWED_ORIGINS", raising=False)
    monkeypatch.setattr(settings, "FASTAPI_API_KEY", None)
    monkeypatch.setattr(settings, "FASTAPI_REQUIRE_AUTH", False)
    monkeypatch.setattr(settings, "CORS_ALLOWED_ORIGINS", "")

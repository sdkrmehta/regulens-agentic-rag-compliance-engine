"""Tests for Phase 4: Explicit Qdrant server mode, retries, auth errors, and embedded lock safety."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

import src.retrieval.vector_store as vs
from src.config import Settings


@pytest.fixture(autouse=True)
def _reset_qdrant_singleton():
    vs.reset_qdrant_client()
    yield
    vs.reset_qdrant_client()


def test_qdrant_mode_defaults_to_server(monkeypatch):
    monkeypatch.delenv("QDRANT_MODE", raising=False)
    assert Settings().QDRANT_MODE == "server"
    assert vs.get_qdrant_mode() == "server"


def test_invalid_qdrant_mode_fails_closed(monkeypatch):
    monkeypatch.setenv("QDRANT_MODE", "invalid_mode")
    with pytest.raises(vs.QdrantConnectionError, match="Unsupported QDRANT_MODE"):
        vs.get_qdrant_client()


def test_server_mode_connects_with_url_api_key_and_timeout(monkeypatch):
    monkeypatch.setenv("QDRANT_MODE", "server")
    monkeypatch.setenv("QDRANT_URL", "https://qdrant.local:6333")
    monkeypatch.setenv("QDRANT_API_KEY", "qdrant-secret-token")
    monkeypatch.setenv("QDRANT_TIMEOUT_SECONDS", "15")

    captured = {}

    class _FakeQdrantClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def get_collections(self):
            return type("R", (), {"collections": []})()

        def close(self):
            pass

    monkeypatch.setattr(vs, "QdrantClient", _FakeQdrantClient)
    client = vs.get_qdrant_client()
    assert isinstance(client, _FakeQdrantClient)
    assert captured["url"] == "https://qdrant.local:6333"
    assert captured["api_key"] == "qdrant-secret-token"
    assert captured["timeout"] == 15.0
    assert "path" not in captured


def test_server_mode_failure_never_falls_back_to_embedded(monkeypatch):
    monkeypatch.setenv("QDRANT_MODE", "server")
    monkeypatch.setenv("QDRANT_URL", "http://127.0.0.1:6339")
    monkeypatch.setenv("QDRANT_CONNECT_RETRIES", "2")
    monkeypatch.setenv("QDRANT_CONNECT_RETRY_DELAY_SECONDS", "0")

    calls = []

    class _FakeQdrantClient:
        def __init__(self, **kwargs):
            calls.append(kwargs)
            if "path" in kwargs:
                raise AssertionError("Embedded path fallback must never be invoked in server mode!")

        def get_collections(self):
            raise ConnectionRefusedError("Connection refused")

        def close(self):
            pass

    monkeypatch.setattr(vs, "QdrantClient", _FakeQdrantClient)
    with pytest.raises(vs.QdrantConnectionError, match="Silent fallback to embedded ./qdrant_storage is disabled"):
        vs.get_qdrant_client()

    assert len(calls) == 2
    assert all("url" in c and "path" not in c for c in calls)


def test_server_mode_retries_temporary_startup_delay(monkeypatch):
    monkeypatch.setenv("QDRANT_MODE", "server")
    monkeypatch.setenv("QDRANT_URL", "http://127.0.0.1:6333")
    monkeypatch.setenv("QDRANT_CONNECT_RETRIES", "3")
    monkeypatch.setenv("QDRANT_CONNECT_RETRY_DELAY_SECONDS", "0.01")

    attempts = {"count": 0}

    class _StartupQdrantClient:
        def __init__(self, **kwargs):
            pass

        def get_collections(self):
            attempts["count"] += 1
            if attempts["count"] < 3:
                raise TimeoutError("Qdrant container still booting")
            return type("R", (), {"collections": []})()

        def close(self):
            pass

    monkeypatch.setattr(vs, "QdrantClient", _StartupQdrantClient)
    client = vs.get_qdrant_client()
    assert isinstance(client, _StartupQdrantClient)
    assert attempts["count"] == 3


def test_server_mode_invalid_credentials_raise_auth_error_without_secret_leak(monkeypatch):
    monkeypatch.setenv("QDRANT_MODE", "server")
    monkeypatch.setenv("QDRANT_URL", "https://qdrant.local:6333")
    monkeypatch.setenv("QDRANT_API_KEY", "bad-secret-value-xyz")
    monkeypatch.setenv("QDRANT_CONNECT_RETRIES", "3")

    attempts = {"count": 0}

    class _AuthFailClient:
        def __init__(self, **kwargs):
            pass

        def get_collections(self):
            attempts["count"] += 1
            err = RuntimeError("401 Unauthorized: invalid API key")
            err.status_code = 401
            raise err

        def close(self):
            pass

    monkeypatch.setattr(vs, "QdrantClient", _AuthFailClient)
    with pytest.raises(vs.QdrantAuthenticationError) as exc_info:
        vs.get_qdrant_client()

    # Auth failures fail immediately without retrying and do not leak the raw API key
    assert attempts["count"] == 1
    assert "bad-secret-value-xyz" not in str(exc_info.value)


def test_explicit_embedded_mode_works_and_prevents_concurrent_access(monkeypatch, tmp_path):
    monkeypatch.setenv("QDRANT_MODE", "embedded")
    monkeypatch.setenv("QDRANT_EMBEDDED_PATH", str(tmp_path))

    client = vs.get_qdrant_client()
    assert client is not None
    assert (tmp_path / ".embedded.lock").exists()

    # A second process attempting to acquire embedded storage on the same directory must fail cleanly
    repo_root = Path(__file__).resolve().parents[1]
    script = f"""
from pathlib import Path
import src.retrieval.vector_store as vs
try:
    vs._acquire_embedded_storage_lock(Path({str(tmp_path)!r}))
except vs.QdrantEmbeddedLockError:
    raise SystemExit(0)
raise SystemExit(1)
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(repo_root),
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, f"Concurrent embedded lock was not blocked!\nSTDERR:\n{proc.stderr}"


@pytest.mark.parametrize("script_module_name", ["scripts.index_corpus", "scripts.reindex_all"])
def test_indexing_scripts_respect_qdrant_server_mode_and_fail_loudly(monkeypatch, script_module_name):
    import importlib

    mod = importlib.import_module(script_module_name)
    monkeypatch.setenv("QDRANT_MODE", "server")
    monkeypatch.setenv("QDRANT_URL", "http://127.0.0.1:6399")
    monkeypatch.setenv("QDRANT_CONNECT_RETRIES", "1")
    monkeypatch.setattr(mod, "require_verified_regulatory_sources", lambda: {"all_valid": True})

    class _DownClient:
        def __init__(self, **kwargs):
            if "path" in kwargs:
                raise AssertionError("Indexing script must not fall back to embedded path!")

        def get_collections(self):
            raise ConnectionRefusedError("Server down")

        def close(self):
            pass

    monkeypatch.setattr(vs, "QdrantClient", _DownClient)
    with pytest.raises(vs.QdrantConnectionError, match="Failed to connect to Qdrant server"):
        mod.main()

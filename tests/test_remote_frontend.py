"""Tests for Phase 1: Remote-only frontend architecture, URL scoping, and lazy imports."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import requests
from streamlit.testing.v1 import AppTest

from frontend import remote_client

APP_PATH = str(Path(__file__).resolve().parents[1] / "frontend" / "app.py")


def test_candidate_backend_urls_respects_explicit_fastapi_url(monkeypatch):
    monkeypatch.setenv("FASTAPI_URL", "https://api.example.com/")
    monkeypatch.setenv("REMOTE_BACKEND_ONLY", "false")
    assert remote_client.get_candidate_backend_urls() == ["https://api.example.com"]

    monkeypatch.setenv("REMOTE_BACKEND_ONLY", "true")
    assert remote_client.get_candidate_backend_urls() == ["https://api.example.com"]


def test_candidate_backend_urls_remote_only_without_url_fails_closed(monkeypatch):
    monkeypatch.delenv("FASTAPI_URL", raising=False)
    monkeypatch.setenv("REMOTE_BACKEND_ONLY", "true")
    assert remote_client.get_candidate_backend_urls() == []


def test_candidate_backend_urls_local_dev_fallback_when_unset(monkeypatch):
    monkeypatch.delenv("FASTAPI_URL", raising=False)
    monkeypatch.setenv("REMOTE_BACKEND_ONLY", "false")
    assert remote_client.get_candidate_backend_urls() == [
        "http://fastapi-backend:8000",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ]


def test_remote_only_never_imports_heavy_ai_modules_in_fresh_process():
    repo_root = Path(__file__).resolve().parents[1]
    script = """
import sys
from unittest.mock import Mock
import requests
from streamlit.testing.v1 import AppTest

requests.get = Mock(side_effect=requests.ConnectionError("offline"))
at = AppTest.from_file("frontend/app.py", default_timeout=10)
at.run()

forbidden = [
    "src.agent.graph",
    "src.config",
    "src.retrieval.vector_store",
    "src.retrieval.semantic_cache",
    "src.agent.auditor",
    "src.ingestion.integrity",
    "fastembed",
    "flashrank",
    "qdrant_client",
    "langgraph",
]
loaded = [m for m in forbidden if m in sys.modules]
assert not loaded, f"Forbidden heavy modules imported in REMOTE_BACKEND_ONLY mode: {loaded}"
"""
    env = os.environ.copy()
    env["REMOTE_BACKEND_ONLY"] = "true"
    env["FASTAPI_URL"] = "https://tunnel.example.com"
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_remote_only_disconnected_shows_error_and_blocks_query_and_audit(monkeypatch):
    monkeypatch.setenv("REMOTE_BACKEND_ONLY", "true")
    monkeypatch.setenv("FASTAPI_URL", "https://tunnel.example.com")

    called_urls = []

    def fake_get(url, **kwargs):
        called_urls.append(url)
        raise requests.ConnectionError("tunnel offline")

    monkeypatch.setattr(requests, "get", fake_get)
    post_mock = Mock(side_effect=AssertionError("POST must not run when disconnected"))
    monkeypatch.setattr(requests, "post", post_mock)

    at = AppTest.from_file(APP_PATH, default_timeout=10)
    at.run()

    # Must only probe explicit FASTAPI_URL, never localhost/docker
    assert called_urls == ["https://tunnel.example.com/api/v1/metrics"]
    assert any("Remote Backend Disconnected" in e.value for e in at.sidebar.error)
    assert any("Retry / Reconnect" in b.label for b in at.sidebar.button)
    assert any("Remote FastAPI Backend Unavailable" in e.value for e in at.error)

    # Attempt Tab 1 query while disconnected -> error, no local fallback
    at.text_input[0].set_value("What is the cooling-off period?").run()
    query_btn = next(b for b in at.button if b.label == "Query RBI Compliance Engine")
    query_btn.click().run()
    assert any("remote FastAPI backend is disconnected" in e.value for e in at.error)

    # Attempt Tab 2 audit while disconnected -> error, no local fallback
    audit_btn = next(b for b in at.button if b.label == "Run RBI Statutory Audit")
    audit_btn.click().run()
    assert any("remote FastAPI backend is disconnected" in e.value for e in at.error)
    assert post_mock.call_count == 0


def test_remote_only_post_failures_never_fall_back_to_inprocess(monkeypatch):
    monkeypatch.setenv("REMOTE_BACKEND_ONLY", "true")
    monkeypatch.setenv("FASTAPI_URL", "https://tunnel.example.com")

    metrics_resp = Mock()
    metrics_resp.status_code = 200
    metrics_resp.json.return_value = {
        "indexed_chunks": 100,
        "indexed_chunks_available": True,
        "parent_clauses": 25,
        "active_circulars_count": 3,
        "repealed_circulars_count": 1,
        "corpus_version": "test-v1",
        "fast_llm_model": "fast-model",
        "synthesis_llm_model": "synth-model",
        "langfuse_configured": False,
        "regulatory_integrity_verified": True,
        "cache_telemetry": {"hit_ratio": 0.5, "hits": 1, "misses": 1},
    }

    monkeypatch.setattr(requests, "get", lambda *a, **kw: metrics_resp)
    monkeypatch.setattr(requests, "post", Mock(side_effect=requests.Timeout("tunnel timeout")))

    at = AppTest.from_file(APP_PATH, default_timeout=10)
    at.run()

    assert any("FastAPI Backend Connected" in s.value for s in at.sidebar.success)

    # Query fails over HTTP -> must report error, never trigger standalone RAG
    at.text_input[0].set_value("What is the cooling-off period?").run()
    next(b for b in at.button if b.label == "Query RBI Compliance Engine").click().run()
    assert any("Remote compliance query failed" in e.value for e in at.error)

    # Audit fails over HTTP -> must report error, never trigger standalone auditor
    next(b for b in at.button if b.label == "Run RBI Statutory Audit").click().run()
    assert any("Remote contract audit failed" in e.value for e in at.error)


def test_remote_only_successful_query_and_audit(monkeypatch):
    monkeypatch.setenv("REMOTE_BACKEND_ONLY", "true")
    monkeypatch.setenv("FASTAPI_URL", "https://tunnel.example.com")

    metrics_resp = Mock()
    metrics_resp.status_code = 200
    metrics_resp.json.return_value = {
        "indexed_chunks": 42,
        "indexed_chunks_available": True,
        "parent_clauses": 10,
        "active_circulars_count": 3,
        "repealed_circulars_count": 1,
        "corpus_version": "test-v1",
        "fast_llm_model": "fast-model",
        "synthesis_llm_model": "synth-model",
        "langfuse_configured": False,
        "regulatory_integrity_verified": True,
        "cache_telemetry": {"hit_ratio": 0.0, "hits": 0, "misses": 0},
    }

    def fake_post(url, **kwargs):
        resp = Mock()
        resp.status_code = 200
        if url.endswith("/api/v1/query"):
            resp.json.return_value = {
                "response": {
                    "answer": "Minimum cooling-off period is 1 day.",
                    "citations": [],
                    "risk_level": "LOW",
                    "evidence_sufficiency": "SUFFICIENT",
                    "applicable_status": "ACTIVE",
                },
                "cache_hit": False,
                "retry_count": 0,
                "latency_ms": 12.3,
            }
        elif url.endswith("/api/v1/audit"):
            resp.json.return_value = {
                "overall_verdict": "NON_COMPLIANT",
                "summary": "1 violation found.",
                "clause_findings": [
                    {
                        "contract_excerpt": "DLA may access phone contacts",
                        "compliance_status": "FAIL",
                        "risk_level": "CRITICAL",
                        "verification_status": "VERIFIED",
                        "remediation_advice": "Remove contacts permission.",
                    }
                ],
                "verified_obligations_count": 1,
                "flagged_violations_count": 1,
                "latency_ms": 15.0,
            }
        return resp

    monkeypatch.setattr(requests, "get", lambda *a, **kw: metrics_resp)
    monkeypatch.setattr(requests, "post", fake_post)

    at = AppTest.from_file(APP_PATH, default_timeout=10)
    at.run()

    at.text_input[0].set_value("What is the cooling-off period?").run()
    next(b for b in at.button if b.label == "Query RBI Compliance Engine").click().run()
    assert any("Minimum cooling-off period is 1 day." in info.value for info in at.info)

    next(b for b in at.button if b.label == "Run RBI Statutory Audit").click().run()
    assert any("OVERALL COMPLIANCE VERDICT: NON_COMPLIANT" in err.value for err in at.error)


def test_standalone_mode_works_when_remote_only_disabled(monkeypatch):
    monkeypatch.setenv("REMOTE_BACKEND_ONLY", "false")
    monkeypatch.delenv("FASTAPI_URL", raising=False)

    monkeypatch.setattr(requests, "get", Mock(side_effect=requests.ConnectionError("no server")))

    # Avoid loading real Qdrant/FastEmbed in unit test by stubbing lazy targets
    import src.retrieval.vector_store as vs
    import src.retrieval.semantic_cache as sc
    import src.agent.graph as ag
    import src.agent.auditor as au
    import src.ingestion.integrity as integ

    class _FakeStore:
        client = None
        docstore = {}

    class _FakeCache:
        def get_telemetry(self):
            return {"hit_ratio": 0.0, "hits": 0, "misses": 0}

    monkeypatch.setattr(vs, "RBIHybridVectorStore", lambda: _FakeStore())
    monkeypatch.setattr(vs, "get_parent_docstore", lambda: {"p1": {"text": "clause"}})
    monkeypatch.setattr(sc, "EntityScopedSemanticCache", lambda: _FakeCache())
    monkeypatch.setattr(ag, "is_langfuse_configured", lambda: False)
    monkeypatch.setattr(ag, "compliance_agent", object())
    monkeypatch.setattr(au, "audit_fintech_contract", lambda *a, **kw: None)
    monkeypatch.setattr(integ, "verify_regulatory_document_integrity", lambda: {"all_valid": True})

    at = AppTest.from_file(APP_PATH, default_timeout=10)
    at.run()

    assert any("Standalone Mode" in info.value for info in at.sidebar.info)

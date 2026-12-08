"""Tests for Phases 1–2: Remote-only frontend, lazy imports, liveness, metrics cache, and timeouts."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

from fastapi.testclient import TestClient
import requests
from streamlit.testing.v1 import AppTest

from frontend import remote_client

APP_PATH = str(Path(__file__).resolve().parents[1] / "frontend" / "app.py")


def _sample_metrics_payload():
    return {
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


def _make_get_dispatcher(live_payload=None, metrics_payload=None, call_log=None):
    live_data = live_payload if live_payload is not None else {"status": "alive"}
    metrics_data = metrics_payload if metrics_payload is not None else _sample_metrics_payload()

    def _fake_get(url, **kwargs):
        if call_log is not None:
            call_log.append((url, kwargs))
        resp = Mock()
        resp.status_code = 200
        if url.endswith("/api/v1/live"):
            resp.json.return_value = live_data
        elif url.endswith("/api/v1/metrics"):
            resp.json.return_value = metrics_data
        else:
            resp.status_code = 404
            resp.text = "Not Found"
        return resp

    return _fake_get


# ----------------- PHASE 1 TESTS -----------------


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

    # Must only probe explicit FASTAPI_URL /api/v1/live, never localhost/docker
    assert called_urls == ["https://tunnel.example.com/api/v1/live"]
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

    monkeypatch.setattr(requests, "get", _make_get_dispatcher())
    monkeypatch.setattr(requests, "post", Mock(side_effect=requests.Timeout("tunnel timeout")))

    at = AppTest.from_file(APP_PATH, default_timeout=10)
    at.run()

    assert any("FastAPI Backend Connected" in s.value for s in at.sidebar.success)

    # Query fails over HTTP -> must report timeout error, never trigger standalone RAG
    at.text_input[0].set_value("What is the cooling-off period?").run()
    next(b for b in at.button if b.label == "Query RBI Compliance Engine").click().run()
    assert any("timed out" in e.value for e in at.error)

    # Audit fails over HTTP -> must report timeout error, never trigger standalone auditor
    next(b for b in at.button if b.label == "Run RBI Statutory Audit").click().run()
    assert any("timed out" in e.value for e in at.error)


def test_remote_only_successful_query_and_audit(monkeypatch):
    monkeypatch.setenv("REMOTE_BACKEND_ONLY", "true")
    monkeypatch.setenv("FASTAPI_URL", "https://tunnel.example.com")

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

    monkeypatch.setattr(requests, "get", _make_get_dispatcher())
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


# ----------------- PHASE 2 TESTS -----------------


def test_api_live_endpoint_avoids_qdrant_models_and_external_rbi_calls(monkeypatch):
    import src.api.main as api

    def _fail(*args, **kwargs):
        raise AssertionError("Expensive or external operation should not run in /api/v1/live")

    monkeypatch.setattr(api, "verify_regulatory_document_integrity", _fail)
    monkeypatch.setattr(api, "get_parent_docstore", _fail)
    monkeypatch.setattr(api, "get_qdrant_client", _fail)
    monkeypatch.setattr(api, "get_dense_model", _fail)
    monkeypatch.setattr(api, "lifespan_state", {})

    client = TestClient(api.app)
    resp = client.get("/api/v1/live")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "alive"
    assert "timestamp" in data


def test_metrics_endpoint_caches_regulatory_integrity_verification(monkeypatch):
    import src.api.main as api

    calls = {"count": 0}

    def fake_integrity():
        calls["count"] += 1
        return {"all_valid": True, "verified_count": 3}

    class _FakeClient:
        def get_collection(self, _name):
            return type("C", (), {"points_count": 50})()

    class _FakeStore:
        def refresh_active_collection(self):
            return "col_active"

    class _FakeCache:
        def get_telemetry(self):
            return {"hits": 1, "misses": 0, "hit_ratio": 1.0}

    monkeypatch.setenv("INTEGRITY_CACHE_TTL_SECONDS", "300")
    monkeypatch.setattr(api, "verify_regulatory_document_integrity", fake_integrity)
    monkeypatch.setattr(api, "get_parent_docstore", lambda: {"p1": {}})
    monkeypatch.setattr(
        api,
        "lifespan_state",
        {"client": _FakeClient(), "vector_store": _FakeStore(), "cache": _FakeCache()},
    )
    api.invalidate_integrity_cache()

    client = TestClient(api.app)
    r1 = client.get("/api/v1/metrics")
    r2 = client.get("/api/v1/metrics")
    assert r1.status_code == 200 and r2.status_code == 200
    assert r1.json()["regulatory_integrity_verified"] is True
    assert calls["count"] == 1

    api.invalidate_integrity_cache()
    r3 = client.get("/api/v1/metrics")
    assert r3.status_code == 200
    assert calls["count"] == 2


def test_frontend_caches_metrics_and_manual_refresh_invalidates_cache(monkeypatch):
    monkeypatch.setenv("REMOTE_BACKEND_ONLY", "true")
    monkeypatch.setenv("FASTAPI_URL", "https://tunnel.example.com")
    monkeypatch.setenv("METRICS_CACHE_TTL_SECONDS", "30")
    monkeypatch.setenv("BACKEND_HEALTH_TIMEOUT_SECONDS", "9")
    monkeypatch.setenv("BACKEND_REQUEST_TIMEOUT_SECONDS", "150")

    get_calls = []
    post_calls = []

    def fake_post(url, **kwargs):
        post_calls.append((url, kwargs))
        resp = Mock()
        resp.status_code = 200
        resp.json.return_value = {
            "response": {
                "answer": "Answer",
                "citations": [],
                "risk_level": "LOW",
                "evidence_sufficiency": "SUFFICIENT",
                "applicable_status": "ACTIVE",
            },
            "cache_hit": False,
            "retry_count": 0,
            "latency_ms": 10.0,
        }
        return resp

    monkeypatch.setattr(requests, "get", _make_get_dispatcher(call_log=get_calls))
    monkeypatch.setattr(requests, "post", fake_post)

    # Initial load: 1 /api/v1/live + 1 /api/v1/metrics
    at = AppTest.from_file(APP_PATH, default_timeout=10)
    at.run()

    live_calls = [c for c in get_calls if c[0].endswith("/api/v1/live")]
    metrics_calls = [c for c in get_calls if c[0].endswith("/api/v1/metrics")]
    assert len(live_calls) == 1
    assert len(metrics_calls) == 1
    assert live_calls[0][1]["timeout"] == 9.0
    assert metrics_calls[0][1]["timeout"] == 9.0

    # Rerun via query submission: /api/v1/live runs again, /api/v1/metrics uses 30s cache!
    at.text_input[0].set_value("Cooling-off period?").run()
    next(b for b in at.button if b.label == "Query RBI Compliance Engine").click().run()

    metrics_calls_after_query = [c for c in get_calls if c[0].endswith("/api/v1/metrics")]
    assert len(metrics_calls_after_query) == 1
    assert len(post_calls) == 1
    assert post_calls[0][1]["timeout"] == 150.0

    # Manual refresh clears cache and fetches fresh metrics
    next(b for b in at.sidebar.button if "Refresh Metrics" in b.label).click().run()
    metrics_calls_after_refresh = [c for c in get_calls if c[0].endswith("/api/v1/metrics")]
    assert len(metrics_calls_after_refresh) == 2


def test_frontend_detects_backend_disconnection_on_subsequent_rerun(monkeypatch):
    monkeypatch.setenv("REMOTE_BACKEND_ONLY", "true")
    monkeypatch.setenv("FASTAPI_URL", "https://tunnel.example.com")

    state = {"online": True}
    base_get = _make_get_dispatcher()

    def toggling_get(url, **kwargs):
        if not state["online"]:
            raise requests.ConnectionError("laptop went to sleep")
        return base_get(url, **kwargs)

    monkeypatch.setattr(requests, "get", toggling_get)

    at = AppTest.from_file(APP_PATH, default_timeout=10)
    at.run()
    assert any("FastAPI Backend Connected" in s.value for s in at.sidebar.success)

    # Simulate laptop/tunnel going offline before next rerun
    state["online"] = False
    next(b for b in at.sidebar.button if "Refresh Metrics" in b.label).click().run()
    assert any("Remote Backend Disconnected" in e.value for e in at.sidebar.error)
    assert any("Remote FastAPI Backend Unavailable" in e.value for e in at.error)

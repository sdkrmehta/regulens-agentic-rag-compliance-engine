"""Tests for Phase 3: API authentication, fail-closed checks, CORS allowlist, and secret hygiene."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from unittest.mock import Mock

from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient
import pytest
import requests
from streamlit.testing.v1 import AppTest

import src.api.main as api
from frontend import remote_client
from src.schemas import CitationItem, CitedResponse, ClauseAuditItem, ContractAuditReport

APP_PATH = str(Path(__file__).resolve().parents[1] / "frontend" / "app.py")


def _stub_backend_state(monkeypatch):
    class _FakeCollection:
        points_count = 15

    class _FakeClient:
        def get_collection(self, _name):
            return _FakeCollection()

    class _FakeStore:
        def refresh_active_collection(self):
            return "col_active"

    class _FakeCache:
        def check_cache(self, **kwargs):
            return None

        def store_cache(self, **kwargs):
            return True

        def get_telemetry(self):
            return {"hits": 0, "misses": 0, "hit_ratio": 0.0}

    class _FakeAgent:
        def invoke(self, state, config=None):
            return {
                "final_response": CitedResponse(
                    answer="Cooling-off period is minimum 1 day.",
                    citations=[
                        CitationItem(
                            document_id="RBI_DL_2025",
                            circular_name="RBI Digital Lending Directions, 2025",
                            section_clause="Direction 10(i)",
                            verbatim_quote="subject to the period so determined not being less than one day",
                            verified=True,
                            verification_status="VERIFIED",
                        )
                    ],
                    risk_level="LOW",
                    evidence_sufficiency="SUFFICIENT",
                    applicable_status="ACTIVE",
                ),
                "retry_count": 0,
                "extracted_entities": ["cooling-off"],
            }

    def _stub_audit(contract_text, entity_type=None, as_of_date=None):
        return ContractAuditReport(
            overall_verdict="NON_COMPLIANT",
            summary="Flagged violation.",
            clause_findings=[
                ClauseAuditItem(
                    obligation_id="OBL_DL_001",
                    contract_excerpt=contract_text,
                    compliance_status="FAIL",
                    remediation_advice="Remove prohibited access.",
                    risk_level="CRITICAL",
                    verification_status="VERIFIED",
                )
            ],
            verified_obligations_count=1,
            flagged_violations_count=1,
            latency_ms=4.2,
        )

    monkeypatch.setattr(
        api,
        "lifespan_state",
        {
            "client": _FakeClient(),
            "vector_store": _FakeStore(),
            "cache": _FakeCache(),
            "docstore": {"p1": {"text": "clause"}},
        },
    )
    monkeypatch.setattr(api, "get_parent_docstore", lambda: {"p1": {"text": "clause"}})
    monkeypatch.setattr(api, "verify_regulatory_document_integrity", lambda: {"all_valid": True, "verified_count": 3})
    monkeypatch.setattr(api, "compliance_agent", _FakeAgent())
    monkeypatch.setattr(api, "audit_fintech_contract", _stub_audit)
    api.invalidate_integrity_cache()


@pytest.mark.parametrize(
    "method,path,body",
    [
        ("GET", "/api/v1/live", None),
        ("GET", "/health", None),
        ("GET", "/api/v1/health", None),
        ("GET", "/ready", None),
        ("GET", "/api/v1/ready", None),
        ("GET", "/api/v1/metrics", None),
        ("GET", "/api/v1/documents", None),
        ("GET", "/openapi.json", None),
        ("POST", "/api/v1/query", {"question": "What is cooling-off period?"}),
        ("POST", "/ask", {"question": "What is cooling-off period?"}),
        ("POST", "/api/v1/audit", {"contract_text": "DLA may access contacts."}),
        ("POST", "/audit-contract", {"contract_text": "DLA may access contacts."}),
    ],
)
def test_all_endpoints_reject_missing_or_wrong_api_key(monkeypatch, method, path, body):
    _stub_backend_state(monkeypatch)
    secret = "super-strong-random-test-secret-xyz"
    monkeypatch.setenv("FASTAPI_API_KEY", secret)
    monkeypatch.setenv("FASTAPI_REQUIRE_AUTH", "true")

    client = TestClient(api.app)

    # Missing header -> 401
    resp_missing = client.request(method, path, json=body)
    assert resp_missing.status_code == 401
    assert secret not in resp_missing.text

    # Wrong header -> 401
    resp_wrong = client.request(method, path, json=body, headers={"X-API-Key": "wrong-key"})
    assert resp_wrong.status_code == 401
    assert secret not in resp_wrong.text


@pytest.mark.parametrize(
    "bad_secret",
    ["", "   ", "your_fastapi_api_key_here", "replace_with_strong_random_secret", "<FASTAPI_API_KEY>"],
)
def test_auth_fails_closed_when_required_but_secret_missing_or_placeholder(monkeypatch, bad_secret):
    _stub_backend_state(monkeypatch)
    monkeypatch.setenv("FASTAPI_REQUIRE_AUTH", "true")
    monkeypatch.setenv("FASTAPI_API_KEY", bad_secret)

    client = TestClient(api.app)
    resp = client.get("/api/v1/live", headers={"X-API-Key": bad_secret or "anything"})
    assert resp.status_code == 503


def test_all_endpoints_succeed_with_valid_api_key(monkeypatch):
    _stub_backend_state(monkeypatch)
    secret = "valid-shared-secret-token-987654"
    monkeypatch.setenv("FASTAPI_API_KEY", secret)
    monkeypatch.setenv("FASTAPI_REQUIRE_AUTH", "true")

    client = TestClient(api.app)
    headers = {"X-API-Key": secret}

    assert client.get("/api/v1/live", headers=headers).status_code == 200
    assert client.get("/health", headers=headers).status_code == 200
    assert client.get("/api/v1/ready", headers=headers).status_code == 200
    assert client.get("/api/v1/metrics", headers=headers).status_code == 200
    assert client.get("/api/v1/documents", headers=headers).status_code == 200

    q_resp = client.post(
        "/api/v1/query",
        json={"question": "What is the cooling-off period?", "use_cache": False},
        headers=headers,
    )
    assert q_resp.status_code == 200
    assert "Minimum" in q_resp.json()["response"]["answer"] or "Cooling-off" in q_resp.json()["response"]["answer"]

    a_resp = client.post(
        "/api/v1/audit",
        json={"contract_text": "DLA may access phone contacts."},
        headers=headers,
    )
    assert a_resp.status_code == 200
    assert a_resp.json()["overall_verdict"] == "NON_COMPLIANT"


def test_frontend_sends_api_key_header_and_never_leaks_secret(monkeypatch, caplog):
    secret = "render-to-laptop-secret-abcdef123"
    monkeypatch.setenv("REMOTE_BACKEND_ONLY", "true")
    monkeypatch.setenv("FASTAPI_URL", "https://tunnel.example.com")
    monkeypatch.setenv("FASTAPI_API_KEY", secret)

    observed_headers = []

    def fake_get(url, **kwargs):
        observed_headers.append(("GET", url, kwargs.get("headers", {})))
        resp = Mock()
        resp.status_code = 200
        if url.endswith("/api/v1/live"):
            resp.json.return_value = {"status": "alive"}
        else:
            resp.json.return_value = {
                "indexed_chunks": 10,
                "indexed_chunks_available": True,
                "parent_clauses": 5,
                "active_circulars_count": 3,
                "repealed_circulars_count": 1,
                "corpus_version": "v3",
                "fast_llm_model": "fast",
                "synthesis_llm_model": "synth",
                "langfuse_configured": False,
                "regulatory_integrity_verified": True,
                "cache_telemetry": {"hit_ratio": 0.0, "hits": 0, "misses": 0},
            }
        return resp

    def fake_post(url, **kwargs):
        observed_headers.append(("POST", url, kwargs.get("headers", {})))
        resp = Mock()
        resp.status_code = 200
        if url.endswith("/api/v1/query"):
            resp.json.return_value = {
                "response": {
                    "answer": "Cooling-off is 1 day.",
                    "citations": [],
                    "risk_level": "LOW",
                    "evidence_sufficiency": "SUFFICIENT",
                    "applicable_status": "ACTIVE",
                },
                "cache_hit": False,
                "retry_count": 0,
                "latency_ms": 5.0,
            }
        else:
            resp.json.return_value = {
                "overall_verdict": "COMPLIANT",
                "summary": "OK",
                "clause_findings": [],
                "verified_obligations_count": 1,
                "flagged_violations_count": 0,
                "latency_ms": 4.0,
            }
        return resp

    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr(requests, "post", fake_post)

    with caplog.at_level(logging.DEBUG):
        at = AppTest.from_file(APP_PATH, default_timeout=10)
        at.run()
        at.text_input[0].set_value("Cooling-off period?").run()
        next(b for b in at.button if b.label == "Query RBI Compliance Engine").click().run()
        next(b for b in at.button if b.label == "Run RBI Statutory Audit").click().run()

    assert len(observed_headers) >= 4
    for _, _, hdrs in observed_headers:
        assert hdrs.get("X-API-Key") == secret

    # Secret must never appear in session state, logs, or rendered UI elements
    for key, val in at.session_state.items():
        assert secret not in repr(key) and secret not in repr(val)
    assert secret not in caplog.text

    # Also verify error scrubber strips secret if backend ever echoed it
    err = remote_client.format_backend_error(
        "https://tunnel.example.com",
        status_code=500,
        detail=f"echoed {secret}",
    )
    assert secret not in err
    assert "[REDACTED]" in err


def test_cors_uses_allowlist_and_rejects_wildcard():
    assert api.parse_cors_allowed_origins("") == []
    assert api.parse_cors_allowed_origins("*, https://app.example.com/") == ["https://app.example.com"]

    cors_entries = [m for m in api.app.user_middleware if m.cls is CORSMiddleware]
    assert len(cors_entries) == 1
    assert "*" not in (cors_entries[0].kwargs.get("allow_origins") or [])


def test_cloudflare_access_and_qdrant_isolation_configs():
    access_path = Path("deploy/cloudflare-access.example.json")
    assert access_path.is_file()
    data = json.loads(access_path.read_text(encoding="utf-8"))
    assert data["application"]["type"] == "self_hosted"
    assert any(p.get("decision") == "allow" for p in data.get("policies", []))

    compose_text = Path("docker-compose.yml").read_text(encoding="utf-8")
    assert '"127.0.0.1:6333:6333"' in compose_text
    assert '"127.0.0.1:6334:6334"' in compose_text
    assert '"127.0.0.1:8000:8000"' in compose_text

"""Phase 6 end-to-end integration and security audit tests for split deployment."""

from __future__ import annotations

import re
import socket
import subprocess
import threading
import time
from pathlib import Path

import pytest
import requests
from streamlit.testing.v1 import AppTest
import uvicorn

import src.api.main as api
import src.retrieval.vector_store as vs
from src.schemas import CitationItem, CitedResponse, ClauseAuditItem, ContractAuditReport

APP_PATH = str(Path(__file__).resolve().parents[1] / "frontend" / "app.py")


def _start_live_fastapi_server(port: int):
    config = uvicorn.Config(api.app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10.0
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.05)
    assert server.started, "Test FastAPI server failed to bind"
    return server, thread


def test_e2e_split_deployment_over_live_http_and_auth(monkeypatch):
    """Test real HTTP flow: Streamlit frontend -> Tunnel URL -> FastAPI auth -> Qdrant/RAG stubs."""
    secret = "e2e-split-deploy-secret-token-42"
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    monkeypatch.setenv("FASTAPI_REQUIRE_AUTH", "true")
    monkeypatch.setenv("FASTAPI_API_KEY", secret)
    monkeypatch.setenv("REMOTE_BACKEND_ONLY", "true")
    monkeypatch.setenv("QDRANT_MODE", "server")
    monkeypatch.setenv("BACKEND_HEALTH_TIMEOUT_SECONDS", "8")
    monkeypatch.setenv("BACKEND_REQUEST_TIMEOUT_SECONDS", "30")

    class _FakeQdrantClient:
        def get_collections(self):
            return type("R", (), {"collections": []})()

        def get_collection(self, _name):
            return type("C", (), {"points_count": 256})()

        def close(self):
            pass

    class _FakeStore:
        def refresh_active_collection(self):
            return "rbi_compliance_hybrid_active"

    class _FakeCache:
        def check_cache(self, **kwargs):
            return None

        def store_cache(self, **kwargs):
            return True

        def get_telemetry(self):
            return {"hits": 2, "misses": 1, "hit_ratio": 0.6667}

    class _FakeAgent:
        def invoke(self, state, config=None):
            return {
                "final_response": CitedResponse(
                    answer="Borrowers receive at least one cooling-off day under Direction 10(i).",
                    citations=[
                        CitationItem(
                            document_id="RBI_DL_2025",
                            circular_name="Reserve Bank of India (Digital Lending) Directions, 2025",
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
            summary="1 prohibited clause detected.",
            clause_findings=[
                ClauseAuditItem(
                    obligation_id="OBL_DL_001",
                    contract_excerpt=contract_text,
                    compliance_status="FAIL",
                    remediation_advice="Remove mobile contact access.",
                    risk_level="CRITICAL",
                    verification_status="VERIFIED",
                )
            ],
            verified_obligations_count=1,
            flagged_violations_count=1,
            latency_ms=6.1,
        )

    monkeypatch.setattr(vs, "QdrantClient", lambda **kwargs: _FakeQdrantClient())
    vs.reset_qdrant_client()
    q_client = vs.get_qdrant_client()
    monkeypatch.setattr(api, "get_qdrant_client", lambda: q_client)
    monkeypatch.setattr(api, "get_dense_model", lambda: object())
    monkeypatch.setattr(api, "get_sparse_model", lambda: object())
    monkeypatch.setattr(api, "get_ranker", lambda: object())
    monkeypatch.setattr(api, "EntityScopedSemanticCache", lambda: _FakeCache())
    monkeypatch.setattr(api, "RBIHybridVectorStore", lambda: _FakeStore())
    monkeypatch.setattr(api, "get_parent_docstore", lambda: {"p1": {"text": "clause"}})
    monkeypatch.setattr(api, "verify_regulatory_document_integrity", lambda: {"all_valid": True, "verified_count": 4})
    monkeypatch.setattr(api, "compliance_agent", _FakeAgent())
    monkeypatch.setattr(api, "audit_fintech_contract", _stub_audit)
    api.invalidate_integrity_cache()

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    monkeypatch.setenv("FASTAPI_URL", f"http://127.0.0.1:{port}")
    server, thread = _start_live_fastapi_server(port)
    try:
        # 1. Direct unauthenticated probe simulating external tunnel caller -> rejected 401
        unauth = requests.get(
            f"http://127.0.0.1:{port}/api/v1/live",
            timeout=5,
            proxies={"http": None, "https": None},
        )
        assert unauth.status_code == 401
        assert secret not in unauth.text

        # 2. Streamlit UI via AppTest communicating over live HTTP with X-API-Key
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()
        assert any("FastAPI Backend Connected" in s.value for s in at.sidebar.success)

        # Compliance Query over live authenticated HTTP
        at.text_input[0].set_value("What is the cooling-off period?").run()
        next(b for b in at.button if b.label == "Query RBI Compliance Engine").click().run()
        assert any("at least one cooling-off day" in info.value for info in at.info)

        # Contract Audit over live authenticated HTTP
        next(b for b in at.button if b.label == "Run RBI Statutory Audit").click().run()
        assert any("OVERALL COMPLIANCE VERDICT: NON_COMPLIANT" in err.value for err in at.error)
    finally:
        server.should_exit = True
        thread.join(timeout=5)
        vs.reset_qdrant_client()

    # 3. After backend stops (tunnel/laptop outage), next UI rerun must detect disconnect and refuse fallback
    next(b for b in at.sidebar.button if "Refresh Metrics" in b.label).click().run()
    assert any("Remote Backend Disconnected" in e.value for e in at.sidebar.error)
    assert any("Remote FastAPI Backend Unavailable" in e.value for e in at.error)


def test_no_hardcoded_secrets_and_env_not_tracked():
    tracked = subprocess.check_output(["git", "ls-files"], text=True).splitlines()
    assert ".env" not in tracked, ".env must never be tracked in Git!"

    secret_patterns = [
        re.compile(r"gsk_[A-Za-z0-9]{20,}"),
        re.compile(r"sk-lf-[A-Za-z0-9]{12,}"),
        re.compile(r"pk-lf-[A-Za-z0-9]{12,}"),
    ]
    for rel_path in tracked:
        p = Path(rel_path)
        if p.suffix in {".py", ".yml", ".yaml", ".json", ".md", ".txt", ".sh", ".example"}:
            text = p.read_text(encoding="utf-8", errors="ignore")
            for pat in secret_patterns:
                assert not pat.search(text), f"Potential hardcoded secret matched in {rel_path}"

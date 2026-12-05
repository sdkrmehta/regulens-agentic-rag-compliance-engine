"""Unit and API tests for Langfuse telemetry wiring, FastAPI contracts, and Streamlit controls."""

import ast
from pathlib import Path

from fastapi.testclient import TestClient

from src.config import settings
from src.schemas import CitationItem, CitedResponse, ClauseAuditItem, ContractAuditReport


def _sample_cited_response() -> CitedResponse:
    return CitedResponse(
        answer="A minimum one-day cooling-off period applies regardless of loan tenor.",
        citations=[
            CitationItem(
                document_id="RBI_DL_2025",
                circular_name="Reserve Bank of India (Digital Lending) Directions, 2025",
                section_clause="Direction 10(i)",
                page_number=None,
                verbatim_quote="subject to the period so determined not being less than one day",
                verified=True,
                verification_status="VERIFIED",
            )
        ],
        risk_level="LOW",
        evidence_sufficiency="SUFFICIENT",
        applicable_status="ACTIVE",
    )


def test_langfuse_callback_config_respects_keys_and_flushes_safely(monkeypatch):
    import src.agent.graph as graph_mod

    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    monkeypatch.setattr(settings, "LANGFUSE_PUBLIC_KEY", "pk-lf-placeholder")
    monkeypatch.setattr(settings, "LANGFUSE_SECRET_KEY", None)
    assert graph_mod.is_langfuse_configured() is False
    assert graph_mod.get_langfuse_callbacks() == []
    assert graph_mod.build_langfuse_run_config(tags=["test"]) == {}

    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test-unit")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test-unit")
    monkeypatch.setenv("LANGFUSE_HOST", "http://127.0.0.1:9")
    assert graph_mod.is_langfuse_configured() is True

    cfg = graph_mod.build_langfuse_run_config(tags=["fastapi"], metadata={"category_filter": "KYC", "empty": None})
    assert "callbacks" in cfg and len(cfg["callbacks"]) == 1
    assert cfg["tags"] == ["fastapi"]
    assert cfg["metadata"] == {"category_filter": "KYC"}

    graph_mod.flush_langfuse()
    for client in list(graph_mod._LANGFUSE_CLIENT_CACHE.values()):
        client.shutdown()
    graph_mod._LANGFUSE_CLIENT_CACHE.clear()


def test_fastapi_health_readiness_documents_and_metrics_contracts(monkeypatch):
    import src.api.main as api

    class _FakeCollection:
        points_count = 321

    class _FakeClient:
        def get_collection(self, name):
            return _FakeCollection()

    class _FakeVectorStore:
        def refresh_active_collection(self):
            return "rbi_compliance_hybrid_vtest"

    class _FakeCache:
        def get_telemetry(self):
            return {"hits": 3, "misses": 1, "writes": 1, "hit_ratio": 0.75}

    monkeypatch.setattr(
        api,
        "lifespan_state",
        {
            "client": _FakeClient(),
            "vector_store": _FakeVectorStore(),
            "cache": _FakeCache(),
            "docstore": {"p1": {"text": "clause"}},
        },
    )
    monkeypatch.setattr(
        api,
        "verify_regulatory_document_integrity",
        lambda: {"all_valid": True, "verified_count": 4},
    )

    client = TestClient(api.app)

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    health_data = health_resp.json()
    assert health_data["status"] == "healthy"
    assert health_data["version"] == "3.0.0"
    assert health_data["fast_llm_model"] == settings.FAST_LLM_MODEL
    assert health_data["synthesis_llm_model"] == settings.SYNTHESIS_LLM_MODEL
    assert health_data["parent_sections_count"] == 1
    assert health_data["qdrant_points_count"] == 321

    ready_resp = client.get("/api/v1/ready")
    assert ready_resp.status_code == 200
    assert ready_resp.json()["status"] == "ready"
    assert ready_resp.json()["qdrant_points_count"] == 321

    docs_resp = client.get("/api/v1/documents")
    assert docs_resp.status_code == 200
    assert len(docs_resp.json().get("documents", [])) >= 4

    metrics_resp = client.get("/api/v1/metrics")
    assert metrics_resp.status_code == 200
    metrics = metrics_resp.json()
    assert metrics["indexed_chunks"] == 321
    assert metrics["cache_telemetry"]["hit_ratio"] == 0.75
    assert metrics["fast_llm_model"] == settings.FAST_LLM_MODEL
    assert metrics["synthesis_llm_model"] == settings.SYNTHESIS_LLM_MODEL


def test_fastapi_ask_respects_use_cache_flag_and_wires_langfuse_callbacks(monkeypatch):
    import src.api.main as api

    observed = {"cache_checked": False, "cache_stored": False, "category": "unset", "callbacks_len": 0}

    class _SpyCache:
        def check_cache(self, **kwargs):
            observed["cache_checked"] = True
            return None

        def store_cache(self, **kwargs):
            observed["cache_stored"] = True
            return True

    class _SpyAgent:
        def invoke(self, state, config=None):
            observed["category"] = state.get("category_filter")
            if config and "callbacks" in config:
                observed["callbacks_len"] = len(config["callbacks"])
            return {
                "final_response": _sample_cited_response(),
                "retry_count": 0,
                "extracted_entities": ["cooling-off"],
            }

    monkeypatch.setattr(api, "lifespan_state", {"cache": _SpyCache()})
    monkeypatch.setattr(api, "compliance_agent", _SpyAgent())
    monkeypatch.setattr(api, "build_langfuse_run_config", lambda **kwargs: {"callbacks": [object()]})
    monkeypatch.setattr(api, "flush_langfuse", lambda: None)

    client = TestClient(api.app)
    resp = client.post(
        "/api/v1/query",
        json={
            "question": "What is the minimum cooling-off period?",
            "category_filter": "ALL",
            "use_cache": False,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["cache_hit"] is False
    assert observed["cache_checked"] is False
    assert observed["cache_stored"] is False
    assert observed["category"] is None
    assert observed["callbacks_len"] == 1


def test_fastapi_audit_forwards_entity_type_and_validates_date(monkeypatch):
    import src.api.main as api

    captured = {}

    def _stub_audit(contract_text, entity_type=None, as_of_date=None):
        captured["entity_type"] = entity_type
        captured["as_of_date"] = as_of_date
        return ContractAuditReport(
            overall_verdict="NON_COMPLIANT",
            summary="Flagged 1 violation.",
            clause_findings=[
                ClauseAuditItem(
                    obligation_id="OBL_DL_001",
                    contract_excerpt=contract_text,
                    compliance_status="FAIL",
                    remediation_advice="Remove contact access clause.",
                    risk_level="CRITICAL",
                    verification_status="VERIFIED",
                )
            ],
            verified_obligations_count=1,
            flagged_violations_count=1,
            latency_ms=5.0,
        )

    monkeypatch.setattr(api, "audit_fintech_contract", _stub_audit)
    client = TestClient(api.app)

    bad_date = client.post(
        "/audit-contract",
        json={"contract_text": "The DLA may access phone contacts.", "effective_date": "2025-02-31"},
    )
    assert bad_date.status_code == 422

    empty_text = client.post("/api/v1/audit", json={"contract_text": "   "})
    assert empty_text.status_code == 400

    ok_resp = client.post(
        "/api/v1/audit",
        json={
            "contract_text": "The DLA may access phone contacts.",
            "entity_type": "NBFC",
            "effective_date": "2025-11-15",
        },
    )
    assert ok_resp.status_code == 200
    assert captured == {"entity_type": "NBFC", "as_of_date": "2025-11-15"}


def test_streamlit_ui_uses_dynamic_models_and_forwards_cache_and_audit_controls():
    app_path = Path("frontend/app.py")
    source = app_path.read_text(encoding="utf-8-sig")
    ast.parse(source)

    assert "Llama-3.1-8B" not in source
    assert "Llama-3.3-70B" not in source
    assert "build_langfuse_run_config" in source
    assert '"use_cache": enable_cache' in source
    assert "entity_type=entity_type_filter_val" in source
    assert "as_of_date=effective_date_filter" in source

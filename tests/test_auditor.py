"""Phase 5 Quality Gate: Multi-Violation Contract Auditing & Latency SLA Verification."""

import time
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.agent.auditor import audit_fintech_contract
from src.retrieval.semantic_cache import EntityScopedSemanticCache
from qdrant_client import QdrantClient
from src.retrieval.vector_store import RBIHybridVectorStore
from src.schemas import CitedResponse, CitationItem


def test_gate_assertion_1_multi_violation_detection():
    """
    Gate Assertion 1 (Multi-Violation Detection):
    Submit sample digital lending clauses and assert that the auditor flags the
    two violations under the 2025 Directions:
    (1) prohibited contact/gallery access
    (2) prohibited prepayment penalty during cooling-off
    A one-day cooling-off period is compliant under the 2025 Directions.
    """
    sample_clause = (
        "The borrower irrevocably consents that the DLA may access phone contacts, call logs, "
        "and photo gallery for credit scoring; during the 1-day cooling-off period, the borrower may exit only after paying a 5% foreclosure fee."
    )

    # Test via direct module
    report = audit_fintech_contract(sample_clause)

    assert report.overall_verdict == "NON_COMPLIANT", f"Expected NON_COMPLIANT but got {report.overall_verdict}"
    assert len(report.clause_findings) >= 2, f"Expected at least 2 findings, got {len(report.clause_findings)}"

    fail_findings = [f for f in report.clause_findings if f.compliance_status == "FAIL"]
    assert len(fail_findings) >= 2, f"Expected 2 FAIL violations, got {len(fail_findings)}"

    # Violation 1: Prohibited contacts / gallery access
    v1_matches = [
        f for f in fail_findings
        if any(w in f.contract_excerpt.lower() for w in ["contact", "call log", "gallery", "photo"])
        or any(w in (f.violated_clause or "").lower() for w in ["collection", "sharing of data", "data", "10"])
    ]
    assert len(v1_matches) >= 1, "Violation 1 (Prohibited contact/gallery access) was not flagged."

    # Violation 2: the foreclosure fee must be tied to exit during cooling-off.
    cooling_off_penalty_matches = [
        f for f in fail_findings
        if f.obligation_id == "OBL_DL_003"
        and any(w in f.contract_excerpt.lower() for w in ["foreclosure", "fee", "penalty", "prepayment"])
        and "during the 1-day cooling-off period" in f.contract_excerpt.lower()
    ]
    assert cooling_off_penalty_matches, (
        "A foreclosure fee explicitly charged for exit during the cooling-off period was not flagged."
    )


def test_gate_assertion_1_fastapi_endpoint():
    """Verify the /audit-contract endpoint works."""
    from src.api.main import audit_contract_endpoint
    from src.schemas import ContractAuditRequest
    sample_clause = (
        "The borrower irrevocably consents that the DLA may access phone contacts, call logs, "
        "and photo gallery for credit scoring; during the 1-day cooling-off period, the borrower may exit only after paying a 5% foreclosure fee."
    )
    report = audit_contract_endpoint(ContractAuditRequest(contract_text=sample_clause))
    data = report.model_dump()
    assert data["overall_verdict"] == "NON_COMPLIANT"
    assert len(data["clause_findings"]) >= 2
    assert any(
        finding["obligation_id"] == "OBL_DL_003"
        and "during the 1-day cooling-off period" in finding["contract_excerpt"].lower()
        and "foreclosure fee" in finding["contract_excerpt"].lower()
        for finding in data["clause_findings"]
    ), "The endpoint should identify the fee specifically in the cooling-off exit clause."


def test_gate_assertion_2_latency_slas():
    """
    Gate Assertion 2 (Latency SLAs):
    Verify P95 latency is <= 2.2s for cold single-pass queries and <= 0.08s (80ms) for warm semantic cache hits.
    """
    # 1. Warm semantic cache hits test (10 iterations)
    cache = EntityScopedSemanticCache(client=QdrantClient(":memory:"))
    test_q = "What is the mandatory cooling-off period in digital lending?"
    dummy_resp = CitedResponse(
        answer="A cooling-off period of not less than one day is mandatory for any loan tenor.",
        citations=[CitationItem(
            circular_name="Reserve Bank of India (Digital Lending) Directions, 2025",
            section_clause="Direction 10: Cooling-off period",
            page_number=None,
            verbatim_quote="subject to the period so determined not being less than one day",
            verified=True
        )],
        risk_level="HIGH"
    )
    cache.store_cache(test_q, "compliance_qa", ["cooling-off period"], dummy_resp)

    # Prime / warm-up lookup
    _ = cache.check_cache(test_q, "compliance_qa", ["cooling-off period"])

    warm_latencies = []
    for _ in range(10):
        t0 = time.time()
        hit = cache.check_cache(test_q, "compliance_qa", ["cooling-off period"])
        t1 = time.time()
        assert hit is not None
        warm_latencies.append(t1 - t0)

    p95_warm = float(np.percentile(warm_latencies, 95))
    print(f"\nWarm Cache P95 Latency: {p95_warm*1000:.2f} ms")
    assert p95_warm <= 0.080, f"Warm cache P95 latency exceeded SLA of 80ms: {p95_warm*1000:.2f}ms"

    # 2. Cold single-pass query retrieval test
    vs = RBIHybridVectorStore()
    cold_queries = [
        "What is the minimum cooling-off period for digital loans?",
        "What are V-CIP video encryption rules?",
        "How many hours to report cyber incident to CERT-In?",
    ]
    cold_latencies = []
    for q in cold_queries:
        t0 = time.time()
        docs = vs.hybrid_search_and_rerank(q, top_k=4)
        t1 = time.time()
        assert len(docs) > 0
        cold_latencies.append(t1 - t0)

    p95_cold = float(np.percentile(cold_latencies, 95))
    print(f"Cold Retrieval P95 Latency: {p95_cold*1000:.2f} ms")
    assert p95_cold <= 2.2, f"Cold query retrieval P95 latency exceeded SLA of 2.2s: {p95_cold:.2f}s"


def test_auditor_decomposition_periods_and_coupled_cooling_off_penalty(monkeypatch):
    """Period-separated clauses split cleanly while cooling-off penalty conditions remain coupled."""
    import src.agent.auditor as auditor

    captured_calls = []

    class _StubVectorStore:
        def hybrid_search_and_rerank(self, **kwargs):
            captured_calls.append(kwargs)
            return []

    monkeypatch.setattr(auditor, "get_llm", lambda *args, **kwargs: None)
    monkeypatch.setattr(auditor, "get_vector_store", lambda: _StubVectorStore())

    multi_sentence = (
        "The DLA may access phone contacts and call logs. "
        "Cyber incidents must be reported to RBI within 48 hours."
    )
    report_periods = auditor.audit_fintech_contract(
        multi_sentence, entity_type="NBFC", as_of_date="2026-12-01"
    )
    assert report_periods.overall_verdict == "NON_COMPLIANT"
    assert report_periods.flagged_violations_count == 2
    assert {f.obligation_id for f in report_periods.clause_findings} == {"OBL_DL_001", "OBL_CYB_001"}
    assert all(call.get("entity_type") == "NBFC" and call.get("effective_date") == "2026-12-01" for call in captured_calls)

    coupled = "The borrower agrees to a 1-day cooling-off period subject to a 5% foreclosure fee."
    report_coupled = auditor.audit_fintech_contract(coupled)
    assert report_coupled.overall_verdict == "NON_COMPLIANT"
    assert any(f.obligation_id == "OBL_DL_003" for f in report_coupled.clause_findings)


def test_auditor_llm_quote_verification_and_fail_closed_downgrade(monkeypatch):
    """Auditor must reject unverified LLM PASS/COMPLIANT findings and scrub unpaginated page numbers."""
    import src.agent.auditor as auditor
    from src.schemas import ClauseAuditItem

    class _FakeAuditorLLM:
        def __init__(self, item):
            self._item = item

        def with_structured_output(self, schema):
            item = self._item

            class _Runner:
                def invoke(self, messages):
                    return item

            return _Runner()

    active_parent = {
        "parent_id": "p_dl_10",
        "document_id": "RBI_DL_2025",
        "circular_name": "Reserve Bank of India (Digital Lending) Directions, 2025",
        "section_clause": "Direction 14: Grievance Redressal",
        "page_number": None,
        "document_status": "ACTIVE",
        "text": (
            "REs and LSPs shall have a suitable nodal grievance redressal officer to deal with "
            "fintech digital lending related complaints raised by borrowers."
        ),
    }

    hallucinated_item = ClauseAuditItem(
        obligation_id="Grievance",
        contract_excerpt="Standard grievance clause",
        compliance_status="PASS",
        regulatory_source="RBI Digital Lending Directions, 2025",
        applicable_clause="Direction 14",
        page_number=99,
        verbatim_rbi_rule="Totally fabricated RBI sentence that is nowhere inside the retrieved regulatory context",
        remediation_advice="No action needed.",
        risk_level="LOW",
        verification_status="VERIFIED",
    )
    monkeypatch.setattr(auditor, "get_llm", lambda *args, **kwargs: _FakeAuditorLLM(hallucinated_item))
    downgraded = auditor.audit_contract_obligation("Standard grievance clause", [active_parent])
    assert downgraded.compliance_status == "REVIEW_REQUIRED"
    assert downgraded.verification_status == "UNVERIFIED"
    assert downgraded.verbatim_rbi_rule is None
    assert downgraded.page_number is None
    assert downgraded.risk_level == "MEDIUM"

    verified_item = ClauseAuditItem(
        obligation_id="Grievance",
        contract_excerpt="Standard grievance clause",
        compliance_status="COMPLIANT",
        regulatory_source="Wrong Title",
        applicable_clause="Direction 14: Grievance Redressal",
        page_number=42,
        verbatim_rbi_rule="suitable nodal grievance redressal officer to deal with fintech digital lending related complaints",
        remediation_advice="Compliant grievance escalation procedure.",
        risk_level="LOW",
        verification_status="UNVERIFIED",
    )
    monkeypatch.setattr(auditor, "get_llm", lambda *args, **kwargs: _FakeAuditorLLM(verified_item))
    accepted = auditor.audit_contract_obligation("Standard grievance clause", [active_parent])
    assert accepted.compliance_status == "COMPLIANT"
    assert accepted.verification_status == "VERIFIED"
    assert accepted.regulatory_source == active_parent["circular_name"]
    assert accepted.page_number is None


def test_auditor_excludes_repealed_docs_and_survives_retrieval_error(monkeypatch):
    """Repealed parents are ignored in LLM auditing and retrieval failures degrade fail-closed."""
    import src.agent.auditor as auditor

    llm_called = {"called": False}

    def _fail_if_called(*args, **kwargs):
        llm_called["called"] = True
        return None

    monkeypatch.setattr(auditor, "get_llm", _fail_if_called)
    repealed_only = [
        {
            "parent_id": "p_old",
            "document_id": "RBI_DL_2022",
            "circular_name": "Guidelines on Digital Lending, 2022",
            "section_clause": "Para 5",
            "document_status": "REPEALED",
            "text": "Repealed provision text.",
        }
    ]
    res_repealed = auditor.audit_contract_obligation("Standard borrower clause", repealed_only)
    assert llm_called["called"] is False
    assert res_repealed.compliance_status == "INSUFFICIENT_EVIDENCE"

    class _FailingStore:
        def hybrid_search_and_rerank(self, **kwargs):
            raise RuntimeError("Offline store unavailable")

    monkeypatch.setattr(auditor, "get_llm", lambda *args, **kwargs: None)
    monkeypatch.setattr(auditor, "get_vector_store", lambda: _FailingStore())
    report = auditor.audit_fintech_contract("Unknown bespoke contractual covenant without RBI keyword match.")
    assert report.overall_verdict == "INSUFFICIENT_EVIDENCE"
    assert report.clause_findings[0].compliance_status == "INSUFFICIENT_EVIDENCE"

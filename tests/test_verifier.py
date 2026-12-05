"""Phase 3 Verification & Quality Gate Tests (tests/test_verifier.py)"""

import pytest
from src.agent.graph import compliance_agent
from src.agent.verifier import verify_citation_quote, normalize_text


def test_gate_assertion_1_cycle_termination():
    """
    Gate Assertion 1 (Cycle Termination):
    Test a deliberately unanswerable financial query and assert that retry_count
    increments to 2, terminates cleanly via fallback_node, and never enters an infinite loop.
    """
    unanswerable_query = "What is the RBI capital adequacy ratio for cryptocurrency mining pools?"
    initial_state = {
        "question": unanswerable_query,
        "retry_count": 0,
        "search_query": unanswerable_query,
    }

    final_state = compliance_agent.invoke(initial_state)

    assert final_state is not None, "Workflow invocation returned None"
    assert final_state.get("retry_count") == 2, (
        f"Expected retry_count to terminate at 2, but got {final_state.get('retry_count')}"
    )

    resp = final_state.get("final_response")
    assert resp is not None, "Missing final_response in final state"
    assert resp.risk_level == "UNVERIFIED", (
        f"Expected risk_level to be UNVERIFIED, got {resp.risk_level}"
    )
    assert "Insufficient regulatory evidence" in resp.answer, (
        f"Expected zero-evidence fallback text, got: {resp.answer}"
    )


def test_gate_assertion_2_table_quote_verification():
    """
    Gate Assertion 2 (Table Quote Verification):
    Pass a real quote extracted from a Markdown table normalized by an LLM into single spaces
    into verify_citation_quote() and assert it returns True, while a fabricated quote returns False.
    """
    # Sample parent document containing a multi-column table
    mock_parent_with_table = {
        "parent_id": "KYC_030_P0078",
        "text": (
            "### 38. Updation / Periodic Updation of KYC\n\n"
            "| Customer Risk Category | Minimum Updation Frequency |\n"
            "|---|---|\n"
            "| High Risk Customers | At least once in every 2 years |\n"
            "| Medium Risk Customers | At least once in every 8 years |\n"
            "| Low Risk Customers | At least once in every 10 years |\n"
        ),
        "circular_name": "RBI Master Direction on KYC"
    }

    graded_parents = [mock_parent_with_table]

    # Real table quote with pipes and newlines collapsed into single spaces
    real_llm_normalized_quote = "High Risk Customers At least once in every 2 years"
    assert verify_citation_quote(real_llm_normalized_quote, graded_parents) is True, (
        "Failed to verify real LLM-normalized table quote"
    )

    # Another valid row
    real_low_risk_quote = "Low Risk Customers At least once in every 10 years"
    assert verify_citation_quote(real_low_risk_quote, graded_parents) is True, (
        "Failed to verify Low Risk customer table row"
    )

    # Fabricated / hallucinated quote
    fabricated_quote = "Cryptocurrency mining pools must maintain 50 percent statutory liquidity ratio daily"
    assert verify_citation_quote(fabricated_quote, graded_parents) is False, (
        "Fabricated quote was incorrectly verified as True"
    )

    # Short quote under minimum word count threshold (< 4 words)
    too_short_quote = "High Risk"
    assert verify_citation_quote(too_short_quote, graded_parents) is False, (
        "Sub-threshold short quote was incorrectly verified as True"
    )


def test_verify_citation_quote_sequence_matcher_table_fallback():
    """Verify SequenceMatcher >= 0.90 contiguous match fallback while rejecting < 0.90 diffs."""
    graded_parents = [
        {
            "parent_id": "p_seq",
            "text": (
                "Regulated entities must obtain explicit borrower consent before accessing "
                "mobile phone contact lists and call log data."
            ),
        }
    ]
    near_match = (
        "Regulated entities must obtain explicit borrower consent before accessing "
        "mobile phone contact lists and call logs"
    )
    assert verify_citation_quote(near_match, graded_parents) is True

    divergent_quote = (
        "Regulated entities must obtain explicit borrower consent before accessing "
        "biometric iris scans from satellites"
    )
    assert verify_citation_quote(divergent_quote, graded_parents) is False


def test_verifier_resolves_registry_paths_independently_of_cwd(monkeypatch, tmp_path):
    """Registry and relative source_filepath resolution must anchor to ROOT_DIR outside repo cwd."""
    import src.agent.verifier as verifier
    from src.schemas import CitationItem

    monkeypatch.chdir(tmp_path)
    registry_file = verifier.ROOT_DIR / "data" / "regulatory_registry.json"
    assert registry_file.exists()
    assert verifier._resolve_repo_path("data/regulatory_registry.json") == registry_file

    # Reset cache so get_verified_registry() genuinely resolves relative path under non-root cwd
    monkeypatch.setattr(verifier, "_REGISTRY_DOCS", None)
    registry = verifier.get_verified_registry()
    assert len(registry) > 0

    dl_entry = registry["RBI_DL_2025"]
    source_text = verifier._resolve_repo_path(dl_entry["source_filepath"]).read_text(encoding="utf-8")
    body_text = source_text.split("-->", 1)[-1]
    quote_lines = [line.strip() for line in body_text.splitlines() if line.strip() and not line.strip().startswith("#")]
    prose_line = next(line for line in quote_lines if len(line.split()) >= 12)
    quote = " ".join(prose_line.split()[:12])

    monkeypatch.setattr(verifier, "_registry_is_authentic", lambda _reg: True)
    monkeypatch.setattr(
        "src.ingestion.integrity.verify_official_source_quote",
        lambda document, quote_arg: (True, "official-source test fixture"),
    )
    cit = CitationItem(
        circular_name=dl_entry["document_title"],
        section_clause="Section 1",
        document_id="RBI_DL_2025",
        verbatim_quote=quote,
    )
    ok, status, reason = verifier.verify_citation_against_source(
        cit,
        [
            {
                "parent_id": "p_dl_cwd",
                "document_id": "RBI_DL_2025",
                "circular_name": dl_entry["document_title"],
                "section_clause": "Section 1",
                "document_status": "ACTIVE",
                "text": source_text,
            }
        ],
    )
    assert ok is True, reason
    assert status == "VERIFIED"


def test_query_scope_matches_prior_digital_lending_without_consent_false_positive():
    """Verify multi-word prior guidelines phrase triggers historical mode without false positives."""
    from src.query_scope import resolve_historical_mode

    assert resolve_historical_mode("Show prior Digital Lending guidelines on FLDG") is True
    assert resolve_historical_mode("Is prior explicit consent required before accessing KYC records?") is False


def test_mocked_cycle_termination_rejects_arbitrary_out_of_domain_query(monkeypatch):
    """Ensure arbitrary out-of-domain queries reject score bypasses and terminate at retry cap."""
    import src.agent.nodes as nodes
    from src.agent.graph import compliance_agent

    class _StubVectorStore:
        def hybrid_search_and_rerank(self, **kwargs):
            return [
                {
                    "parent_id": "kyc_1",
                    "document_id": "RBI_KYC_2016_2025",
                    "circular_name": "Master Direction KYC",
                    "section_clause": "Section 18",
                    "text": "Regulated Entities must verify customer identity using V-CIP and OVD.",
                    "rrf_score": 0.05,
                    "document_status": "ACTIVE",
                }
            ]

    monkeypatch.setattr(nodes, "get_llm", lambda *args, **kwargs: None)
    monkeypatch.setattr(nodes, "get_vector_store", lambda: _StubVectorStore())

    result = compliance_agent.invoke(
        {
            "question": "What is the RBI capital adequacy ratio for underwater basket weaving?",
            "retry_count": 0,
        }
    )
    final_response = result["final_response"]
    assert result["retry_count"] == 2
    assert final_response.risk_level == "UNVERIFIED"
    assert final_response.evidence_sufficiency == "INSUFFICIENT"


def test_router_normalizes_target_category_and_generator_unverified_risk_level(monkeypatch):
    """Router must clear invalid 'ALL' categories and generator must mark 0%-verified citations UNVERIFIED."""
    import src.agent.nodes as nodes
    from src.schemas import CitationItem, CitedResponse, RouterOutput

    class _FakeLLM:
        def __init__(self, payload):
            self._payload = payload

        def with_structured_output(self, schema):
            payload = self._payload

            class _Runner:
                def invoke(self, messages):
                    return payload

            return _Runner()

    router_payload = RouterOutput(
        query_type="compliance_qa",
        extracted_entities=["KYC"],
        target_category="ALL",
        search_query="KYC requirements",
    )
    monkeypatch.setattr(nodes, "get_llm", lambda *args, **kwargs: _FakeLLM(router_payload))
    routed = nodes.router_node({"question": "What are KYC requirements?"})
    assert routed["target_category"] is None

    gen_payload = CitedResponse(
        answer="Some synthetic answer",
        citations=[
            CitationItem(
                circular_name="Master Direction KYC",
                section_clause="Section 18",
                verbatim_quote="This exact quote does not exist anywhere inside the source text",
                document_id="RBI_KYC_2016_2025",
            )
        ],
        risk_level="LOW",
        evidence_sufficiency="SUFFICIENT",
    )
    monkeypatch.setattr(nodes, "get_llm", lambda *args, **kwargs: _FakeLLM(gen_payload))
    generated = nodes.generator_node(
        {
            "question": "What are KYC requirements?",
            "graded_parents": [
                {
                    "parent_id": "kyc_1",
                    "document_id": "RBI_KYC_2016_2025",
                    "circular_name": "Master Direction KYC",
                    "section_clause": "Section 18",
                    "document_status": "ACTIVE",
                    "text": "Regulated Entities must verify customer identity using V-CIP.",
                }
            ],
        }
    )
    resp = generated["final_response"]
    assert len(resp.citations) == 1
    assert resp.citations[0].verified is False
    assert resp.citations[0].verification_status == "UNVERIFIED"
    assert resp.evidence_sufficiency == "PARTIAL"
    assert resp.risk_level == "UNVERIFIED"

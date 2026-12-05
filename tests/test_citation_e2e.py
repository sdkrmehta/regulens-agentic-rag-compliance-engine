"""End-to-end citation regression tests through the compiled LangGraph workflow.

The LLM, vector store, and external RBI HTTP check are deterministic fixtures;
the graph routing, document grading, and source-specific citation verifier are
the real project implementations.
"""

import pytest

from src.agent import nodes
from src.agent.graph import build_compliance_graph
from src.schemas import (
    BatchGradeOutput,
    CitedResponse,
    CitationItem,
    DocumentGrade,
    RouterOutput,
)


OFFICIAL_TITLE = "Reserve Bank of India (Digital Lending) Directions, 2025"
OFFICIAL_QUOTE = "subject to the period so determined not being less than one day"


class _StructuredFixture:
    def __init__(self, output):
        self.output = output

    def invoke(self, _messages):
        return self.output


class _LLMFixture:
    def __init__(self, candidate_quote):
        self.candidate_quote = candidate_quote

    def with_structured_output(self, schema):
        if schema is RouterOutput:
            output = RouterOutput(
                query_type="compliance_qa",
                extracted_entities=["Digital Lending"],
                target_category="DIGITAL_LENDING",
                target_entity_type=None,
                historical_query=False,
                search_query="digital lending cooling-off period",
            )
        elif schema is BatchGradeOutput:
            output = BatchGradeOutput(grades=[DocumentGrade(
                parent_id="dl-2025-direction-10",
                is_relevant=True,
                is_authoritative=True,
                reason="Contains the current digital lending exit rule.",
            )])
        elif schema is CitedResponse:
            output = CitedResponse(
                answer="The borrower must have the stated exit option.",
                citations=[CitationItem(
                    circular_name=OFFICIAL_TITLE,
                    section_clause="Direction 10(i)",
                    page_number=None,
                    verbatim_quote=self.candidate_quote,
                    document_id="RBI_DL_2025",
                )],
                risk_level="LOW",
            )
        else:  # pragma: no cover - prevents silent fixture drift
            raise AssertionError(f"Unexpected structured-output schema: {schema}")
        return _StructuredFixture(output)


@pytest.mark.parametrize(
    ("candidate_quote", "registry_authentic", "citation_verified"),
    [
        (OFFICIAL_QUOTE, True, True),
        ("The RBI requires a ten-day cooling-off period for every borrower.", True, False),
        (OFFICIAL_QUOTE, False, False),
    ],
    ids=["authentic-source-quote", "hallucinated-quote", "unknown-registry-authenticity"],
)
def test_langgraph_end_to_end_citation_verification(
    monkeypatch, tmp_path, candidate_quote, registry_authentic, citation_verified
):
    source_path = tmp_path / "rbi-digital-lending-source.md"
    source_path.write_text(OFFICIAL_QUOTE, encoding="utf-8")
    registry = {
        "RBI_DL_2025": {
            "document_title": OFFICIAL_TITLE,
            "document_status": "ACTIVE",
            "source_filepath": str(source_path),
            "source_url": "https://www.rbi.org.in/Scripts/NotificationUser.aspx?Id=12848&Mode=0",
        }
    }
    parent = {
        "parent_id": "dl-2025-direction-10",
        "document_id": "RBI_DL_2025",
        "circular_name": OFFICIAL_TITLE,
        "section_clause": "Direction 10(i)",
        "text": OFFICIAL_QUOTE,
        "page_number": None,
        "document_status": "ACTIVE",
        "rrf_score": 1.0,
    }

    class _StoreFixture:
        def hybrid_search_and_rerank(self, **_kwargs):
            return [parent]

    monkeypatch.setattr(nodes, "get_vector_store", lambda: _StoreFixture())
    monkeypatch.setattr(nodes, "get_llm", lambda *args, **kwargs: _LLMFixture(candidate_quote))
    monkeypatch.setattr("src.agent.verifier.get_verified_registry", lambda: registry)
    monkeypatch.setattr(
        "src.agent.verifier._registry_is_authentic",
        lambda _registry: registry_authentic,
    )
    monkeypatch.setattr(
        "src.ingestion.integrity.verify_official_source_quote",
        lambda _document, quote: (quote == OFFICIAL_QUOTE, "deterministic official-source fixture"),
    )

    result = build_compliance_graph().invoke({
        "question": "What exit option must be available during the cooling-off period?",
        "retry_count": 0,
    })

    response = result["final_response"]
    assert len(response.citations) == 1
    citation = response.citations[0]
    assert citation.verified is citation_verified
    assert citation.verification_status == ("VERIFIED" if citation_verified else "UNVERIFIED")
    assert citation.page_number is None
    if not citation_verified:
        assert response.evidence_sufficiency == "PARTIAL"


"""Regressions for historical workflow, date filtering, cache isolation and provenance."""

from pathlib import Path

from src.agent import nodes
from src.agent.graph import build_compliance_graph
from src.agent.verifier import independent_page_verification, verify_citation_against_source
from src.retrieval.semantic_cache import EntityScopedSemanticCache, extract_regulatory_entities
from src.retrieval.vector_store import RBIHybridVectorStore, _effective_date_allows
from src.query_scope import parse_effective_date, resolve_historical_mode
from src.schemas import CitationItem
from qdrant_client import QdrantClient


def test_explicit_historical_mode_survives_graph_and_grading(monkeypatch):
    old_doc = {
        "parent_id": "old-guidance", "document_id": "RBI_DL_2022",
        "text": "Digital lending first loss default guarantee guidelines historical regulatory provision",
        "circular_name": "Guidelines on Digital Lending (2022)",
        "section_clause": "Clause 1", "page_number": 1,
        "document_status": "REPEALED", "rrf_score": 1.0,
    }

    class Store:
        def hybrid_search_and_rerank(self, **kwargs):
            assert kwargs["historical_mode"] is True
            return [old_doc]

    monkeypatch.setattr(nodes, "get_vector_store", lambda: Store())
    monkeypatch.setattr(nodes, "get_llm", lambda *args, **kwargs: None)
    result = build_compliance_graph().invoke({
        "question": "Show prior rules on first loss guarantee",
        "historical_query": True,
        "search_query": "first loss default guarantee historical",
        "retry_count": 0,
    })
    assert result["historical_query"] is True
    assert [d["document_id"] for d in result["graded_parents"]] == ["RBI_DL_2022"]
    assert result["final_response"].applicable_status == "REPEALED"


def test_router_llm_cannot_clear_an_explicit_historical_request(monkeypatch):
    from src.schemas import RouterOutput

    class StructuredRouter:
        def invoke(self, _messages):
            return RouterOutput(
                query_type="compliance_qa",
                extracted_entities=[],
                target_category=None,
                target_entity_type=None,
                historical_query=False,
                search_query="generic rule search",
            )

    class LLM:
        def with_structured_output(self, _schema):
            return StructuredRouter()

    monkeypatch.setattr(nodes, "get_llm", lambda *args, **kwargs: LLM())
    result = nodes.router_node({
        "question": "What rule applies to this product?",
        "historical_query": True,
    })
    assert result["historical_query"] is True


def test_inferred_historical_mode_survives_rewrite_and_empty_retrieval_fallback(monkeypatch):
    observed_modes = []

    class Store:
        def hybrid_search_and_rerank(self, **kwargs):
            observed_modes.append(kwargs["historical_mode"])
            return []

    monkeypatch.setattr(nodes, "get_vector_store", lambda: Store())
    monkeypatch.setattr(nodes, "get_llm", lambda *args, **kwargs: None)
    result = build_compliance_graph().invoke({
        "question": "What did the former RBI Digital Lending guidelines say about KFS?",
        "historical_query": False,
        "retry_count": 0,
    })
    assert observed_modes == [True, True, True]
    assert result["historical_query"] is True
    assert result["final_response"].risk_level == "UNVERIFIED"


def test_fastapi_query_uses_resolved_historical_scope_for_cache_and_graph(monkeypatch):
    from src.api import main as api
    from src.schemas import QueryRequest

    observed = {"cache_check": None, "cache_store": None, "graph": None}

    class Cache:
        def check_cache(self, **kwargs):
            observed["cache_check"] = kwargs["historical_mode"]
            return None

        def store_cache(self, **kwargs):
            observed["cache_store"] = kwargs["historical_mode"]
            return True

    class Agent:
        def invoke(self, state):
            observed["graph"] = state["historical_query"]
            return {
                "final_response": _verified_response(),
                "retry_count": 0,
                "extracted_entities": [],
                "query_type": "compliance_qa",
            }

    monkeypatch.setattr(api, "lifespan_state", {"cache": Cache()})
    monkeypatch.setattr(api, "compliance_agent", Agent())
    api.ask_compliance_question(QueryRequest(
        question="What did the prior Digital Lending guidelines say about KFS?",
        historical_mode=False,
    ))

    assert observed == {"cache_check": True, "cache_store": True, "graph": True}


def test_standalone_streamlit_uses_resolved_historical_scope_everywhere():
    import ast

    source_path = Path("frontend/app.py")
    source = source_path.read_text(encoding="utf-8-sig")
    tree = ast.parse(source)
    uses = {"cache_check": False, "agent_invoke": False, "cache_store": False}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Attribute) and node.func.attr == "check_cache":
            uses["cache_check"] = any(
                kw.arg == "historical_mode" and isinstance(kw.value, ast.Name)
                and kw.value.id == "effective_historical_mode" for kw in node.keywords
            )
        elif isinstance(node.func, ast.Attribute) and node.func.attr == "store_cache":
            uses["cache_store"] = any(
                kw.arg == "historical_mode" and isinstance(kw.value, ast.Name)
                and kw.value.id == "effective_historical_mode" for kw in node.keywords
            )
        elif isinstance(node.func, ast.Attribute) and node.func.attr == "invoke":
            candidate_nodes = list(node.args) + [
                kw.value for kw in node.keywords if kw.arg in (None, "input")
            ]
            for kw in node.keywords:
                if kw.arg == "historical_query" and isinstance(kw.value, ast.Name):
                    uses["agent_invoke"] = kw.value.id == "effective_historical_mode"
            for candidate in candidate_nodes:
                if isinstance(candidate, ast.Dict):
                    for key, value in zip(candidate.keys, candidate.values):
                        if isinstance(key, ast.Constant) and key.value == "historical_query":
                            uses["agent_invoke"] = (
                                isinstance(value, ast.Name) and value.id == "effective_historical_mode"
                            )
    assert all(uses.values()), uses


def test_repealed_documents_are_removed_in_active_mode():
    doc = {"parent_id": "old", "document_id": "RBI_DL_2022", "text": "digital lending first loss default guarantee",
           "document_status": "REPEALED", "rrf_score": 1.0}
    assert nodes.grader_node({"question": "digital lending first loss", "retrieved_parents": [doc],
                              "historical_query": False})["graded_parents"] == []


def test_historical_intent_resolution_preserves_explicit_mode_and_avoids_future_years():
    assert resolve_historical_mode("What rule applies?", explicit_mode=True)
    assert resolve_historical_mode("What applied under the 2022 Directions?")
    assert not resolve_historical_mode("What does the 2016 KYC Direction require?")
    assert not resolve_historical_mode("What will apply under the 2035 Directions?")


def test_effective_date_filter_rejects_missing_invalid_and_future_dates():
    assert _effective_date_allows("2024-01-01", "2024-01-01")
    assert not _effective_date_allows(None, "2024-01-01")
    assert not _effective_date_allows("not-a-date", "2024-01-01")
    assert not _effective_date_allows("2025-05-08", "2024-01-01")
    assert not _effective_date_allows("2024-01-01", "")
    assert not _effective_date_allows("2024-01-01", "20240101")
    assert not _effective_date_allows("2024-1-1", "2024-01-01")
    assert _effective_date_allows(None, None)


def test_effective_date_parser_accepts_only_valid_iso_calendar_dates():
    assert parse_effective_date("2024-02-29").isoformat() == "2024-02-29"
    assert parse_effective_date(None) is None
    for invalid in ("", "2024-02-30", "20240229", "2024-2-9", "2024-01-01T00:00:00Z"):
        try:
            parse_effective_date(invalid)
        except ValueError:
            continue
        raise AssertionError(f"accepted invalid effective date: {invalid!r}")


def test_docstore_point_in_time_filter_rejects_missing_invalid_and_future_dates():
    store = RBIHybridVectorStore.__new__(RBIHybridVectorStore)
    store.docstore = {
        "eligible": {"parent_id": "eligible", "document_id": "OLD", "text": "digital lending requirements",
                     "doc_category": "DIGITAL_LENDING", "document_status": "ACTIVE", "effective_date": "2023-12-31"},
        "future": {"parent_id": "future", "document_id": "FUTURE", "text": "digital lending requirements",
                   "doc_category": "DIGITAL_LENDING", "document_status": "ACTIVE", "effective_date": "2024-01-02"},
        "missing": {"parent_id": "missing", "document_id": "MISSING", "text": "digital lending requirements",
                    "doc_category": "DIGITAL_LENDING", "document_status": "ACTIVE"},
        "invalid": {"parent_id": "invalid", "document_id": "INVALID", "text": "digital lending requirements",
                    "doc_category": "DIGITAL_LENDING", "document_status": "ACTIVE", "effective_date": "2024-02-30"},
    }
    results = store._search_docstore(
        "digital lending requirements", effective_date="2024-01-01", top_k=10,
        reg_map={doc_id: {} for doc_id in ("OLD", "FUTURE", "MISSING", "INVALID")},
    )
    assert [item["document_id"] for item in results] == ["OLD"]


def test_unsupported_qdrant_date_index_uses_full_docstore_before_embedding(monkeypatch):
    import src.retrieval.vector_store as vector_store
    store = RBIHybridVectorStore.__new__(RBIHybridVectorStore)
    store.docstore = {}
    store.refresh_active_collection = lambda: "active"
    store.embed_texts = lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("must not query Qdrant"))
    store._search_docstore = lambda **kwargs: [{"effective_date": kwargs["effective_date"]}]
    monkeypatch.setattr(vector_store, "_QDRANT_DATETIME_INDEX_SUPPORTED", False)
    monkeypatch.setattr(vector_store, "get_parent_docstore", lambda: {})
    monkeypatch.setattr(vector_store, "get_regulatory_registry_map", lambda: {})

    results = store.hybrid_search("policy", effective_date="2024-01-01")
    assert results == [{"effective_date": "2024-01-01"}]


def test_indexing_writes_null_for_missing_effective_date():
    from qdrant_client import models
    store = RBIHybridVectorStore.__new__(RBIHybridVectorStore)

    class Client:
        points = []

        def upsert(self, *, points, **_kwargs):
            self.points.extend(points)

    store.client = Client()
    store.collection_name = "staging-test"
    store.init_collection = lambda **_kwargs: None
    store.embed_texts = lambda *_args, **_kwargs: (
        [[0.0] * 384], [models.SparseVector(indices=[1], values=[1.0])]
    )
    store.index_child_chunks([{
        "child_id": "child-no-date", "parent_id": "parent-no-date", "text": "regulatory text",
    }])
    assert store.client.points[0].payload["effective_date"] is None


def test_invalid_effective_date_is_rejected_before_retrieval_and_cache(monkeypatch):
    from fastapi import HTTPException
    from src.api import main as api
    from src.schemas import QueryRequest
    cache = EntityScopedSemanticCache(client=QdrantClient(":memory:"))
    cache._get_embedding = lambda *_args: (_ for _ in ()).throw(AssertionError("invalid date reached cache embedding"))
    assert cache.check_cache("policy", effective_date="") is None
    assert not cache.store_cache(
        "policy", "compliance_qa", [], _verified_response(), effective_date="2024-02-30"
    )

    monkeypatch.setattr(api, "lifespan_state", {"cache": cache})
    try:
        api.ask_compliance_question(QueryRequest(question="policy", effective_date="2024-02-30"))
    except HTTPException as exc:
        assert exc.status_code == 422
    else:
        raise AssertionError("API accepted an invalid effective_date")


def test_cache_uses_one_canonical_entity_dimension_in_all_modes():
    cache = EntityScopedSemanticCache(client=QdrantClient(":memory:"))
    entities = extract_regulatory_entities("What is the high-risk KYC update period?")
    assert cache.store_cache("What is the high-risk KYC update period?", "compliance_qa", ["router-output"],
                             _verified_response(), category_filter="KYC", historical_mode=True,
                             corpus_version="test")
    assert cache.check_cache("What is the high-risk KYC update period?", "compliance_qa", [],
                             category_filter="KYC", historical_mode=True, corpus_version="test")
    assert entities
    assert cache.check_cache("What is the high-risk KYC update period?", "compliance_qa", [],
                             category_filter="KYC", historical_mode=False, corpus_version="test") is None


def test_cache_rejects_mismatch_for_each_request_isolation_dimension():
    import numpy as np
    cache = EntityScopedSemanticCache(client=QdrantClient(":memory:"))
    cache._qdrant_disabled = True
    cache._get_embedding = lambda _question: ([1.0], np.array([1.0], dtype=np.float32))
    question = "What is the high-risk KYC update period?"
    args = {
        "question": question,
        "query_type": "compliance_qa",
        "extracted_entities": [],
        "category_filter": "KYC",
        "entity_type": "Commercial Banks",
        "effective_date": "2025-01-01",
        "historical_mode": True,
        "corpus_version": "test",
    }
    assert cache.store_cache(response=_verified_response(), **args)
    assert cache.check_cache(**args)
    mismatches = [
        {"query_type": "contract_audit"},
        {"question": "What is the low-risk KYC update period?"},
        {"category_filter": "DIGITAL_LENDING"},
        {"entity_type": "Payment System Operators"},
        {"effective_date": "2024-01-01"},
        {"historical_mode": False},
        {"corpus_version": "next"},
    ]
    for change in mismatches:
        request = dict(args)
        request.update(change)
        assert cache.check_cache(**request) is None, change


def test_cache_infers_historical_scope_identically_for_read_and_write():
    import numpy as np
    cache = EntityScopedSemanticCache(client=QdrantClient(":memory:"))
    cache._qdrant_disabled = True
    cache._get_embedding = lambda _question: ([1.0], np.array([1.0], dtype=np.float32))
    historical_question = "What did the former Digital Lending Directions say about KFS disclosure?"
    current_question = "What do the Digital Lending Directions say about KFS disclosure?"
    scope = {
        "query_type": "compliance_qa",
        "extracted_entities": [],
        "category_filter": "DIGITAL_LENDING",
        "entity_type": "NBFC",
        "effective_date": None,
        "corpus_version": "test",
    }

    assert cache.store_cache(
        question=historical_question,
        response=_verified_response(),
        historical_mode=False,
        **scope,
    )
    assert cache.check_cache(
        question=historical_question,
        historical_mode=True,
        **scope,
    ) is not None
    assert cache.check_cache(
        question=current_question,
        historical_mode=False,
        **scope,
    ) is None


def test_qdrant_cache_requires_complete_current_isolation_metadata():
    from types import SimpleNamespace
    import numpy as np
    from src.retrieval.semantic_cache import CACHE_ISOLATION_SCHEMA_VERSION

    question = "What does KFS require?"
    dimensions = {
        "question": question,
        "response": {"answer": "scoped"},
        "query_type": "compliance_qa",
        "extracted_entities": ["kfs"],
        "category_filter": "KYC",
        "entity_type": "commercial banks",
        "effective_date": "2025-01-01",
        "historical_mode": False,
        "corpus_version": "test",
        "cache_isolation_schema_version": CACHE_ISOLATION_SCHEMA_VERSION,
    }

    class Client:
        payload = dict(dimensions)

        def query_points(self, **_kwargs):
            return SimpleNamespace(points=[SimpleNamespace(payload=self.payload, score=0.99)])

    cache = EntityScopedSemanticCache(client=Client())
    cache._collection_initialized = True
    cache._qdrant_disabled = False
    cache._get_embedding = lambda _question: ([1.0], np.array([1.0], dtype=np.float32))
    args = {
        "question": question,
        "query_type": "compliance_qa",
        "category_filter": "KYC",
        "entity_type": "Commercial Banks",
        "effective_date": "2025-01-01",
        "historical_mode": False,
        "corpus_version": "test",
    }

    # A legacy row that is otherwise identical to an unrestricted request must miss.
    Client.payload = {key: value for key, value in dimensions.items() if key != "cache_isolation_schema_version"}
    assert cache.check_cache(**args) is None
    # Never coerce malformed persisted scope values: bool("false") would be True.
    Client.payload = dict(dimensions, historical_mode="false")
    assert cache.check_cache(**args) is None

    # Every current isolation field is exact-matched in the persistent Qdrant path.
    for field, mismatch in {
        "query_type": "contract_audit",
        "extracted_entities": ["kfs", "year:2022"],
        "category_filter": "DIGITAL_LENDING",
        "entity_type": "payment system operators",
        "effective_date": "2024-01-01",
        "historical_mode": True,
        "corpus_version": "next",
    }.items():
        Client.payload = dict(dimensions, **{field: mismatch})
        assert cache.check_cache(**args) is None, field

    Client.payload = dict(dimensions)
    assert cache.check_cache(**args)["response"] == {"answer": "scoped"}


def test_cache_entity_extraction_isolates_percentages_tenors_and_years():
    five_percent = set(extract_regulatory_entities("Is DLG capped at 5% for a seven-day loan in 2022?"))
    six_percent = set(extract_regulatory_entities("Is DLG capped at 6% for a seven-day loan in 2022?"))
    thirty_day = set(extract_regulatory_entities("Is DLG capped at 5% for a 30-day loan in 2022?"))
    assert "amount:5%" in five_percent and "amount:5%" not in six_percent
    assert "duration:7-day" in five_percent and "duration:30-day" in thirty_day
    assert "year:2022" in five_percent


def _verified_response():
    from src.schemas import CitedResponse
    citation = CitationItem(circular_name="RBI KYC", section_clause="Clause 38", page_number=None,
                            verbatim_quote="High risk customers update their KYC records once every two years",
                            document_id="RBI_KYC_2016", verified=True, verification_status="VERIFIED")
    return CitedResponse(answer="Verified", citations=[citation], risk_level="LOW")


def test_citation_verification_fails_closed_on_empty_registry(monkeypatch):
    monkeypatch.setattr("src.agent.verifier.get_verified_registry", lambda: {})
    citation = CitationItem(circular_name="Unknown RBI direction", section_clause="1", page_number=None,
                            verbatim_quote="This is a sufficiently long quotation for the verification test",
                            document_id="RBI_FAKE")
    ok, status, reason = verify_citation_against_source(citation, [])
    assert not ok and status == "UNVERIFIED"
    assert "registry" in reason.lower()


def test_citation_verification_fails_closed_when_official_source_identity_is_unverified(monkeypatch):
    monkeypatch.setattr(
        "src.agent.verifier.get_verified_registry",
        lambda: {"RBI_DL_2025": {"document_title": "Reserve Bank of India (Digital Lending) Directions, 2025"}},
    )
    monkeypatch.setattr("src.agent.verifier._registry_is_authentic", lambda registry: False)
    citation = CitationItem(
        circular_name="Reserve Bank of India Digital Lending Directions 2025",
        section_clause="Direction 10",
        page_number=None,
        verbatim_quote="The borrower shall be given an explicit option to exit a digital loan by paying the principal",
        document_id="RBI_DL_2025",
    )
    ok, status, reason = verify_citation_against_source(citation, [])
    assert not ok and status == "UNVERIFIED"
    assert "authenticity" in reason.lower()


def test_citation_rejects_unsafe_document_title_fallback(monkeypatch):
    registry = {
        "RBI_DL_2025": {
            "document_title": "Reserve Bank of India (Digital Lending) Directions, 2025",
            "source_filepath": "data/processed_md/rbi_digital_lending_directions_2025.md",
        }
    }
    monkeypatch.setattr("src.agent.verifier.get_verified_registry", lambda: registry)
    monkeypatch.setattr("src.agent.verifier._registry_is_authentic", lambda registry: True)
    citation = CitationItem(
        circular_name="A different RBI lending circular 2025",
        section_clause="Direction 10",
        page_number=None,
        verbatim_quote="The borrower shall be given an explicit option to exit a digital loan by paying the principal",
        document_id="RBI_DL_2025",
    )
    ok, status, reason = verify_citation_against_source(citation, [])
    assert not ok and status == "UNVERIFIED"
    assert "identity mismatch" in reason.lower()


def test_official_quote_check_requires_text_match(monkeypatch):
    from src.ingestion.integrity import verify_official_source_quote
    monkeypatch.setattr(
        "src.ingestion.integrity.verify_official_source_identity",
        lambda document, timeout=8.0: (True, "official identity fixture"),
    )
    from src.ingestion import integrity
    from time import monotonic
    url = "https://www.rbi.org.in/Scripts/NotificationUser.aspx?Id=12848&Mode=0"
    integrity._OFFICIAL_SOURCE_TEXT[url] = (monotonic(), "Official RBI publication has the true one-day rule.")
    document = {"source_url": url}
    assert verify_official_source_quote(document, "true one-day rule")[0]
    assert not verify_official_source_quote(document, "fabricated three-day rule")[0]


def test_integrity_report_fails_closed_when_live_rbi_identity_check_fails(monkeypatch):
    import src.ingestion.integrity as integrity
    monkeypatch.setattr(
        integrity,
        "verify_official_source_identity",
        lambda doc, *_args, **_kwargs: (False, "simulated official-source identity mismatch"),
    )
    report = integrity.verify_regulatory_document_integrity()
    assert not report["all_valid"]
    assert all(not item["source_authentic"] for item in report["details"].values())


def test_page_verification_requires_genuine_source_page_markers():
    # The HTML gazette has no authentic PDF page boundaries; its page remains null.
    ok, reason = independent_page_verification("not used", "RBI_DL_2025", 12)
    assert not ok
    assert "unavailable" in reason.lower() or "cannot be verified" in reason.lower()


def test_page_reference_is_cleared_when_original_pdf_page_mapping_is_unavailable(monkeypatch):
    registry = {
        "RBI_DL_2025": {
            "source_filepath": "data/processed_md/rbi_digital_lending_directions_2025.md",
            "source_url": "https://www.rbi.org.in/Scripts/NotificationUser.aspx?Id=12848&Mode=0",
            "document_title": "Reserve Bank of India (Digital Lending) Directions, 2025",
        }
    }
    monkeypatch.setattr("src.agent.verifier.get_verified_registry", lambda: registry)
    assert independent_page_verification(
        "a long quote", "RBI_DL_2025", 7
    )[0] is False


def test_page_verification_does_not_assign_last_page_to_unmapped_quote(monkeypatch, tmp_path):
    import src.agent.verifier as verifier
    source = tmp_path / "source.md"
    source.write_text("the quoted text appears after all mapped pages", encoding="utf-8")
    monkeypatch.setattr(verifier, "get_verified_registry", lambda: {"RBI_DL_2025": {"source_filepath": str(source)}})
    monkeypatch.setattr(verifier, "_build_page_index", lambda _doc_id: [(0, 8, 1)])
    ok, reason = independent_page_verification("quoted text appears after all mapped pages", "RBI_DL_2025", 1)
    assert not ok
    assert "outside verified PDF page spans" in reason


def test_chunker_does_not_trust_unverified_markdown_page_comments():
    from src.ingestion.chunker import TwoTierChunker
    text = "<!-- PAGE_NUMBER: 17 -->\n# Direction 10\nThe cooling off period is one day."
    parents, children = TwoTierChunker().process_document(
        text, "DIGITAL_LENDING", {"document_id": "RBI_DL_2025", "title": "RBI DL"}
    )
    assert parents and children
    assert all(item["page_number"] is None for item in parents.values())
    assert all(item["page_number"] is None for item in children)


def test_local_regulatory_snapshot_must_match_official_content_anchors(tmp_path, monkeypatch):
    from time import monotonic
    import src.ingestion.integrity as integrity
    source = tmp_path / "source.md"
    source.write_text("A fabricated cooling-off paragraph with a three-day rule.", encoding="utf-8")
    url = "https://www.rbi.org.in/Scripts/NotificationUser.aspx?Id=12848&Mode=0"
    integrity._OFFICIAL_SOURCE_TEXT[url] = (
        monotonic(), "The period so determined shall not be less than one day."
    )
    monkeypatch.setattr(integrity, "verify_official_source_identity", lambda document, timeout=8.0: (True, "verified"))
    ok, reason = integrity.verify_official_source_content({
        "source_url": url,
        "source_filepath": str(source),
        "official_content_anchors": ["The period so determined shall not be less than one day"],
    })
    assert not ok and "absent from local snapshot" in reason


def test_official_identity_cache_rechecks_each_registry_identity(monkeypatch):
    from time import monotonic
    import src.ingestion.integrity as integrity

    url = "https://www.rbi.org.in/Scripts/NotificationUser.aspx?Id=12848&Mode=0"
    body = (
        "RBI/2025-26/36 Reserve Bank of India (Digital Lending) Directions, 2025"
    )
    monkeypatch.setitem(integrity._OFFICIAL_SOURCE_TEXT, url, (monotonic(), body))
    valid = {
        "source_url": url,
        "circular_number": "RBI/2025-26/36",
        "document_title": "Reserve Bank of India (Digital Lending) Directions, 2025",
    }
    wrong_identity_same_url = {
        **valid,
        "circular_number": "RBI/2024-25/999",
        "document_title": "Different Digital Lending Directions, 2025",
    }

    assert integrity.verify_official_source_identity(valid)[0]
    assert not integrity.verify_official_source_identity(wrong_identity_same_url)[0]


def test_official_source_identity_rejects_redirect_outside_rbi(monkeypatch):
    import src.ingestion.integrity as integrity

    class Response:
        status = 200

        def geturl(self):
            return "https://example.com/fake-rbi-page"

        def read(self, _limit):
            return b"RBI/2025-26/36 Reserve Bank of India Digital Lending Directions 2025"

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(integrity, "urlopen", lambda *_args, **_kwargs: Response())
    document = {
        "source_url": "https://www.rbi.org.in/Scripts/NotificationUser.aspx?Id=12848&Mode=0",
        "circular_number": "RBI/2025-26/36",
        "document_title": "Reserve Bank of India Digital Lending Directions 2025",
    }
    assert not integrity.verify_official_source_identity(document)[0]


def test_pdf_page_provenance_rejects_self_hashed_non_official_pdf(tmp_path, monkeypatch):
    import json
    import hashlib
    import src.ingestion.integrity as integrity

    pdf = tmp_path / "source.pdf"
    pdf.write_bytes(b"%PDF-1.7\nfabricated local source")
    markdown = tmp_path / "source.md"
    markdown.write_text("A quote on an alleged page", encoding="utf-8")
    page_map = tmp_path / "page-map.json"
    pdf_hash = hashlib.sha256(pdf.read_bytes()).hexdigest()
    markdown_hash = hashlib.sha256(markdown.read_bytes()).hexdigest()
    page_map.write_text(json.dumps({
        "source_pdf_sha256": pdf_hash,
        "source_markdown_sha256": markdown_hash,
        "page_spans": [{"start": 0, "end": len(markdown.read_text()), "page": 1}],
    }), encoding="utf-8")
    document = {
        "page_provenance_verified": True,
        "source_pdf_filepath": str(pdf),
        "source_pdf_url": "https://www.rbi.org.in/official.pdf",
        "source_pdf_sha256": pdf_hash,
        "verified_page_map_filepath": str(page_map),
        "verified_page_map_sha256": integrity.compute_file_sha256(str(page_map)),
        "source_filepath": str(markdown),
        "source_hash": markdown_hash,
    }
    monkeypatch.setattr(
        integrity,
        "_fetch_official_resource",
        lambda *_args, **_kwargs: (True, b"%PDF-1.7\ngenuine RBI source", ""),
    )

    assert integrity.verify_pdf_page_provenance(document) == (False, {})


def test_citation_page_is_cleared_when_original_pdf_provenance_is_missing(monkeypatch, tmp_path):
    import src.agent.verifier as verifier
    from src.schemas import CitationItem

    text = "The borrower shall receive an explicit exit option without any penalty during the initial period."
    source_path = tmp_path / "source.md"
    source_path.write_text(text, encoding="utf-8")
    registry = {
        "RBI_DL_2025": {
            "document_title": "Reserve Bank of India (Digital Lending) Directions, 2025",
            "document_status": "ACTIVE",
            "source_filepath": str(source_path),
        }
    }
    monkeypatch.setattr(verifier, "get_verified_registry", lambda: registry)
    monkeypatch.setattr(verifier, "_registry_is_authentic", lambda _registry: True)
    monkeypatch.setattr(
        "src.ingestion.integrity.verify_official_source_quote",
        lambda *_args, **_kwargs: (True, "official quote fixture"),
    )
    citation = CitationItem(
        circular_name=registry["RBI_DL_2025"]["document_title"],
        section_clause="Direction 10",
        page_number=12,
        verbatim_quote=text,
        document_id="RBI_DL_2025",
    )
    source = {
        "document_id": "RBI_DL_2025",
        "text": text,
        "page_number": None,
        "document_status": "ACTIVE",
    }

    ok, status, _reason = verifier.verify_citation_against_source(citation, [source])
    assert not ok
    assert status == "PARTIALLY_VERIFIED"
    assert citation.page_number is None


def test_citation_page_is_null_when_registry_authenticity_fails(monkeypatch):
    from src.agent.verifier import verify_citation_against_source
    from src.schemas import CitationItem

    citation = CitationItem(
        circular_name="Reserve Bank of India (Digital Lending) Directions, 2025",
        section_clause="Direction 10",
        page_number=7,
        verbatim_quote="The borrower shall be given an explicit option to exit a digital loan by paying the principal",
        document_id="RBI_DL_2025",
    )
    monkeypatch.setattr(
        "src.agent.verifier.get_verified_registry",
        lambda: {"RBI_DL_2025": {"document_title": citation.circular_name}},
    )
    monkeypatch.setattr("src.agent.verifier._registry_is_authentic", lambda _registry: False)

    ok, status, _reason = verify_citation_against_source(citation, [])
    assert not ok
    assert status == "UNVERIFIED"
    assert citation.page_number is None


def test_rbi_metadata_matches_official_publication_references():
    import json
    registry = json.loads(Path("data/regulatory_registry.json").read_text(encoding="utf-8"))
    docs = {doc["document_id"]: doc for doc in registry["documents"]}
    assert "Id=12848" in docs["RBI_DL_2025"]["source_url"]
    assert "DOR.STR.REC.19/21.07.001/2025-26" in docs["RBI_DL_2025"]["circular_number"]
    assert "August 14, 2025" in docs["RBI_KYC_2016"]["version"]
    assert docs["RBI_CYBER_2024"]["circular_number"].startswith("RBI/DPSS/2024-25/123")


def test_official_metadata_verifies_dates_and_repealed_circular_against_rbi_text(monkeypatch):
    from time import monotonic
    import src.ingestion.integrity as integrity
    old_url = "https://www.rbi.org.in/Scripts/NotificationUser.aspx?Id=12382&Mode=0"
    new_url = "https://www.rbi.org.in/Scripts/NotificationUser.aspx?Id=12848&Mode=0"
    old = {
        "document_id": "RBI_DL_2022", "source_url": old_url,
        "publication_date": "2022-09-02", "effective_date": "2022-09-02",
        "superseded_date": "2025-05-08", "superseded_by_document_id": "RBI_DL_2025",
        "circular_number": "RBI/2022-23/111 (DOR.CRE.REC.66/21.07.001/2022-23)",
    }
    new = {
        "document_id": "RBI_DL_2025", "source_url": new_url,
        "publication_date": "2025-05-08", "effective_date": "2025-05-08",
    }
    monkeypatch.setattr(integrity, "verify_official_source_identity", lambda *_args, **_kwargs: (True, "verified"))
    monkeypatch.setitem(integrity._OFFICIAL_SOURCE_TEXT, old_url, (monotonic(), "RBI/2022-23/111 dated September 2, 2022"))
    monkeypatch.setitem(integrity._OFFICIAL_SOURCE_TEXT, new_url, (
        monotonic(), "May 8, 2025 Reserve Bank of India Digital Lending Directions. Annex III: RBI/2022-23/111"
    ))
    ok, _ = integrity.verify_official_metadata(old, {"RBI_DL_2025": new})
    assert ok
    old["superseded_date"] = "2025-05-07"
    ok, _ = integrity.verify_official_metadata(old, {"RBI_DL_2025": new})
    assert not ok

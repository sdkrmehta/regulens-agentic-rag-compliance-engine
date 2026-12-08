"""Streamlit Dual-Tab RBI Regulatory Compliance Workstation."""

import sys
from pathlib import Path

# Unconditionally add project root and /app to sys.path at the very top of execution
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if "/app" not in sys.path:
    sys.path.insert(0, "/app")

import time
from typing import Dict, Any, Optional

import requests
import streamlit as st
from frontend.remote_client import (
    build_backend_headers,
    format_backend_error,
    get_backend_health_timeout,
    get_backend_request_timeout,
    get_candidate_backend_urls,
    get_configured_fastapi_url,
    get_metrics_cache_ttl,
    is_remote_backend_only,
    sanitize_url_for_display,
)
from src.query_scope import resolve_historical_mode

st.set_page_config(
    page_title="ReguLens - RBI Compliance & Contract Auditor",
    page_icon="⚖️",
    layout="wide",
)

REMOTE_BACKEND_ONLY = is_remote_backend_only()
FASTAPI_URL = get_configured_fastapi_url() or ("" if REMOTE_BACKEND_ONLY else "http://fastapi-backend:8000")
_LAST_BACKEND_ERROR: Optional[str] = None
_LAST_METRICS_ERROR: Optional[str] = None
_METRICS_SESSION_KEY = "_backend_metrics_cache"


def invalidate_metrics_cache() -> None:
    """Clear cached dashboard metrics so the next rerun fetches fresh telemetry."""
    st.session_state.pop(_METRICS_SESSION_KEY, None)


def check_backend_health() -> Optional[Dict[str, Any]]:
    """Probe lightweight FastAPI backend liveness (/api/v1/live) across allowed URLs."""
    global FASTAPI_URL, _LAST_BACKEND_ERROR
    candidate_urls = get_candidate_backend_urls()
    if not candidate_urls:
        _LAST_BACKEND_ERROR = (
            "FASTAPI_URL is not configured while REMOTE_BACKEND_ONLY=true. "
            "Set FASTAPI_URL to your remote FastAPI backend URL."
        )
        return None

    last_error: Optional[str] = None
    headers = build_backend_headers()
    health_timeout = get_backend_health_timeout()
    for base_url in candidate_urls:
        try:
            resp = requests.get(f"{base_url}/api/v1/live", headers=headers, timeout=health_timeout)
            if resp.status_code == 200:
                FASTAPI_URL = base_url
                _LAST_BACKEND_ERROR = None
                return resp.json()
            last_error = format_backend_error(base_url, status_code=resp.status_code, detail=resp.text)
        except Exception as exc:
            last_error = format_backend_error(base_url, exc=exc, timeout_seconds=health_timeout)

    _LAST_BACKEND_ERROR = last_error or "FastAPI backend is unreachable."
    return None


def fetch_backend_metrics(base_url: str, force_refresh: bool = False) -> Optional[Dict[str, Any]]:
    """Fetch dashboard metrics from /api/v1/metrics with session-level TTL caching."""
    global _LAST_METRICS_ERROR
    if not base_url:
        return None

    ttl = get_metrics_cache_ttl()
    now = time.monotonic()
    cached = st.session_state.get(_METRICS_SESSION_KEY)
    if (
        not force_refresh
        and isinstance(cached, dict)
        and cached.get("url") == base_url
        and (now - cached.get("fetched_at", 0.0)) < ttl
    ):
        _LAST_METRICS_ERROR = None
        return cached.get("data")

    headers = build_backend_headers()
    health_timeout = get_backend_health_timeout()
    try:
        resp = requests.get(f"{base_url}/api/v1/metrics", headers=headers, timeout=health_timeout)
        if resp.status_code == 200:
            data = resp.json()
            st.session_state[_METRICS_SESSION_KEY] = {
                "url": base_url,
                "fetched_at": time.monotonic(),
                "data": data,
            }
            _LAST_METRICS_ERROR = None
            return data
        _LAST_METRICS_ERROR = format_backend_error(base_url, status_code=resp.status_code, detail=resp.text)
    except Exception as exc:
        _LAST_METRICS_ERROR = format_backend_error(base_url, exc=exc, timeout_seconds=health_timeout)
    return None


def _get_standalone_settings():
    """Lazily load backend settings only when standalone local execution is permitted."""
    if is_remote_backend_only():
        raise RuntimeError("Local settings import is disabled when REMOTE_BACKEND_ONLY=true.")
    from src.config import settings as _settings
    return _settings


def _is_standalone_langfuse_configured() -> bool:
    """Lazily check Langfuse configuration only in standalone local mode."""
    if is_remote_backend_only():
        return False
    from src.agent.graph import is_langfuse_configured
    return is_langfuse_configured()


live_status = check_backend_health()
backend_connected = live_status is not None
backend_metrics: Optional[Dict[str, Any]] = None
if backend_connected:
    backend_metrics = fetch_backend_metrics(FASTAPI_URL)
else:
    invalidate_metrics_cache()

# Fallback in-process resource loader (strictly disabled in remote-only mode)
_inprocess_resources = None


def get_inprocess_resources():
    global _inprocess_resources
    if is_remote_backend_only():
        return {}
    if _inprocess_resources is None:
        try:
            from src.retrieval.vector_store import RBIHybridVectorStore, get_parent_docstore
            from src.retrieval.semantic_cache import EntityScopedSemanticCache
            from src.agent.graph import compliance_agent
            from src.agent.auditor import audit_fintech_contract

            _inprocess_resources = {
                "vector_store": RBIHybridVectorStore(),
                "cache": EntityScopedSemanticCache(),
                "docstore": get_parent_docstore(),
                "agent": compliance_agent,
                "auditor": audit_fintech_contract,
            }
        except Exception:
            _inprocess_resources = {}
    return _inprocess_resources


# Sidebar: Telemetry & Connection Status
st.sidebar.title("⚖️ ReguLens Engine Telemetry")
st.sidebar.markdown("**Target Track:** GenAI & Agentic Systems Flagship")
st.sidebar.markdown("**Corpus:** Official RBI Master Directions (2025/2024 Active)")
st.sidebar.divider()

if backend_connected:
    display_url = sanitize_url_for_display(FASTAPI_URL)
    st.sidebar.success(f"🟢 **FastAPI Backend Connected** (`{display_url}`)")
    if st.sidebar.button("🔄 Refresh Metrics & Reconnect"):
        invalidate_metrics_cache()
        st.rerun()
    metrics_data = backend_metrics or {}
    if backend_metrics is None:
        st.sidebar.warning(_LAST_METRICS_ERROR or "Dashboard metrics are temporarily unavailable.")
    indexed_chunks = metrics_data.get("indexed_chunks", "Unavailable" if backend_metrics is None else 0)
    if metrics_data.get("indexed_chunks_available") is False:
        indexed_chunks = "Unavailable"
    parent_clauses = metrics_data.get("parent_clauses", "Unavailable" if backend_metrics is None else 0)
    active_circulars = metrics_data.get("active_circulars_count", "N/A" if backend_metrics is None else 0)
    repealed_circulars = metrics_data.get("repealed_circulars_count", 0)
    corpus_version = metrics_data.get("corpus_version", "unknown")
    telemetry = metrics_data.get("cache_telemetry", {})
    hit_ratio = telemetry.get("hit_ratio", 0.0)
    cache_hits = telemetry.get("hits", 0)
    cache_misses = telemetry.get("misses", 0)
    regulatory_integrity_verified = bool(metrics_data.get("regulatory_integrity_verified", False))
    langfuse_active = bool(metrics_data.get("langfuse_configured", False))
    fast_model_label = metrics_data.get("fast_llm_model", "Configured on backend")
    synth_model_label = metrics_data.get("synthesis_llm_model", "Configured on backend")
elif REMOTE_BACKEND_ONLY:
    st.sidebar.error("🔴 **Remote Backend Disconnected** (Remote-Only Mode)")
    st.sidebar.caption(_LAST_BACKEND_ERROR or "Remote FastAPI backend is unavailable.")
    if st.sidebar.button("🔄 Retry / Reconnect to Backend"):
        invalidate_metrics_cache()
        st.rerun()
    indexed_chunks = "Unavailable"
    parent_clauses = "Unavailable"
    active_circulars = "N/A"
    repealed_circulars = 0
    corpus_version = "Unavailable"
    hit_ratio = 0.0
    cache_hits = 0
    cache_misses = 0
    regulatory_integrity_verified = False
    langfuse_active = False
    fast_model_label = "Remote backend unavailable"
    synth_model_label = "Remote backend unavailable"
else:
    st.sidebar.info("🟡 **Standalone Mode** (Direct In-Process Engine)")
    if st.sidebar.button("🔄 Connect to FastAPI Backend"):
        st.rerun()
    in_res = get_inprocess_resources()
    from src.retrieval.vector_store import get_parent_docstore
    # Re-read on each Streamlit rerun so a promoted corpus cannot leave the
    # cached standalone dashboard showing the previous parent-docstore counts.
    docstore = get_parent_docstore()
    in_res["docstore"] = docstore
    vstore = in_res.get("vector_store")
    cache_obj = in_res.get("cache")

    try:
        if vstore and vstore.client:
            vstore.docstore = docstore
            # The vector store resolves this alias to the currently promoted
            # collection; physical staging names are not dashboard metrics.
            col_info = vstore.client.get_collection(vstore.refresh_active_collection())
            indexed_chunks = col_info.points_count
        else:
            indexed_chunks = "Unavailable"
    except Exception:
        indexed_chunks = "Unavailable"

    parent_clauses = len(docstore)
    telemetry = cache_obj.get_telemetry() if cache_obj else {}
    hit_ratio = telemetry.get("hit_ratio", 0.0)
    cache_hits = telemetry.get("hits", 0)
    cache_misses = telemetry.get("misses", 0)

    _standalone_settings = _get_standalone_settings()

    # Derive active/repealed counts and corpus version from the authoritative registry —
    # never hardcode these values so they stay accurate as documents are added or deprecated.
    _active_circulars = 0
    _repealed_circulars = 0
    _corpus_version = getattr(_standalone_settings, "CORPUS_VERSION", "unknown")
    integrity_status = False
    try:
        import json as _json
        _reg_path = ROOT_DIR / "data" / "regulatory_registry.json"
        if _reg_path.exists():
            _reg_data = _json.loads(_reg_path.read_text(encoding="utf-8-sig"))
            _docs = _reg_data.get("documents", [])
            _active_circulars = sum(1 for d in _docs if d.get("document_status") == "ACTIVE")
            _repealed_circulars = sum(1 for d in _docs if d.get("document_status") in ["REPEALED", "SUPERSEDED"])
        from src.ingestion.integrity import verify_regulatory_document_integrity
        integrity_status = verify_regulatory_document_integrity().get("all_valid", False)
    except Exception:
        _active_circulars = 0
        _repealed_circulars = 0
    active_circulars = _active_circulars
    repealed_circulars = _repealed_circulars
    corpus_version = _corpus_version
    regulatory_integrity_verified = integrity_status
    langfuse_active = _is_standalone_langfuse_configured()
    fast_model_label = _standalone_settings.FAST_LLM_MODEL
    synth_model_label = _standalone_settings.SYNTHESIS_LLM_MODEL

col_s1, col_s2 = st.sidebar.columns(2)
col_s1.metric("Indexed Chunks", f"{indexed_chunks:,}" if isinstance(indexed_chunks, int) else str(indexed_chunks))
col_s2.metric("Parent Clauses", f"{parent_clauses:,}" if isinstance(parent_clauses, int) else str(parent_clauses))

col_s3, col_s4 = st.sidebar.columns(2)
col_s3.metric("Cache Hit Ratio", f"{hit_ratio * 100.0:.1f}%")
col_s4.metric("Active Circulars", f"{active_circulars}")

st.sidebar.caption(f"Live Cache Telemetry: **{cache_hits}** hits | **{cache_misses}** misses | Corpus V{corpus_version}")
st.sidebar.caption("Regulatory source integrity: " + ("VERIFIED" if regulatory_integrity_verified else "UNVERIFIED"))

enable_cache = st.sidebar.toggle("Entity-Safe Semantic Cache", value=True)
category_filter = st.sidebar.selectbox(
    "Corpus Filter Scope",
    options=["All Master Directions", "KYC", "DIGITAL_LENDING", "CYBER_RESILIENCE"],
    index=0
)
cat_filter_val = None if category_filter == "All Master Directions" else category_filter
entity_type_filter = st.sidebar.selectbox(
    "Regulated Entity", options=["All entities", "Commercial Banks", "Non-Banking Financial Companies", "Payment System Operators", "Lending Service Providers"],
)
entity_type_filter_val = None if entity_type_filter == "All entities" else entity_type_filter
use_effective_date = st.sidebar.checkbox("Apply point-in-time date filter", value=False)
effective_date_value = st.sidebar.date_input("Evaluate regulation as of") if use_effective_date else None
effective_date_filter = effective_date_value.isoformat() if effective_date_value else None

historical_mode = st.sidebar.toggle("Historical Regulatory Mode", value=False, help="Include repealed 2022 guidelines for point-in-time comparison")

st.sidebar.divider()
st.sidebar.markdown("**Dual-Model Routing & Telemetry:**")
st.sidebar.code(
    f"Router / Grader: {fast_model_label}\n"
    f"Synthesizer / Audit: {synth_model_label}\n"
    f"Langfuse Tracing: {'Active' if langfuse_active else 'Disabled'}",
    language="text",
)

st.title("🛡️ ReguLens: Agentic RAG & Financial Compliance Engine")
st.caption("Reserve Bank of India Master Directions (KYC, Digital Lending & Cyber Resilience) | 100% Free-Tier CPU Stack")

if REMOTE_BACKEND_ONLY and not backend_connected:
    st.error(
        f"**Remote FastAPI Backend Unavailable:** {_LAST_BACKEND_ERROR or 'Connection failed.'} "
        "In-process fallback is disabled (`REMOTE_BACKEND_ONLY=true`). "
        "Please ensure your local FastAPI server, Qdrant container, and Cloudflare Tunnel are active, then retry."
    )
    if st.button("🔄 Retry Connection", key="main_retry_backend"):
        invalidate_metrics_cache()
        st.rerun()

tab1, tab2 = st.tabs(["📋 Tab 1: Regulatory Compliance Assistant (Cited Q&A)", "🔍 Tab 2: Fintech Contract Clause Auditor"])

# ----------------- TAB 1: CITED Q&A -----------------
with tab1:
    st.subheader("Authoritative Statutory Inquiries")
    st.markdown("Ask precise regulatory questions regarding timelines, cooling-off periods, KFS disclosures, V-CIP technical rules, or cyber incident reporting.")

    sample_questions = [
        "What is the mandatory cooling-off period in a KFS under Digital Lending Directions?",
        "What are the V-CIP video encryption and geo-tagging requirements under KYC?",
        "Within how many hours must a cybersecurity incident be reported to CERT-In and RBI?",
        "What is the periodic KYC update schedule for High-Risk vs Low-Risk customers?",
        "Are Digital Lending Apps (DLAs) allowed to access mobile phone contacts and photo gallery?"
    ]

    selected_sample = st.selectbox("Quick-Load Benchmark Question:", options=["-- Select Question --"] + sample_questions)
    query_input = st.text_input("Enter Compliance Question:", value="" if selected_sample == "-- Select Question --" else selected_sample)

    if st.button("Query RBI Compliance Engine", type="primary", use_container_width=True):
        if not query_input.strip():
            st.warning("Please enter a question.")
        elif REMOTE_BACKEND_ONLY and not backend_connected:
            st.error(
                f"Cannot execute query because the remote FastAPI backend is disconnected: "
                f"{_LAST_BACKEND_ERROR or 'Backend unavailable.'}"
            )
        else:
            effective_historical_mode = resolve_historical_mode(query_input, historical_mode)
            start_t = time.time()
            final_resp = None
            cache_hit = False
            retries = 0
            remote_error_msg: Optional[str] = None

            with st.status("Executing Agentic Compliance Pipeline...", expanded=True) as status_box:
                if backend_connected:
                    st.write("1. 📡 Querying FastAPI Agentic Compliance Service...")
                    try:
                        payload = {
                            "question": query_input,
                            "category_filter": cat_filter_val,
                            "entity_type_filter": entity_type_filter_val,
                            "effective_date": effective_date_filter,
                            "historical_mode": effective_historical_mode,
                            "use_cache": enable_cache,
                        }
                        request_timeout = get_backend_request_timeout()
                        resp = requests.post(
                            f"{FASTAPI_URL}/api/v1/query",
                            json=payload,
                            headers=build_backend_headers(),
                            timeout=request_timeout,
                        )
                        if resp.status_code == 200:
                            data = resp.json()
                            final_resp = data.get("response", {})
                            cache_hit = data.get("cache_hit", False)
                            retries = data.get("retry_count", 0)
                            st.write(f"✓ Response received ({data.get('latency_ms', 0):.1f}ms).")
                        else:
                            remote_error_msg = format_backend_error(
                                FASTAPI_URL, status_code=resp.status_code, detail=resp.text
                            )
                            st.error(remote_error_msg)
                    except Exception as e:
                        remote_error_msg = format_backend_error(
                            FASTAPI_URL, exc=e, timeout_seconds=get_backend_request_timeout()
                        )
                        if REMOTE_BACKEND_ONLY:
                            st.error(remote_error_msg)
                        else:
                            st.warning(f"Backend HTTP call failed: {e}. Falling back to in-process execution.")

                # Fallback to in-process execution ONLY when remote-only mode is disabled
                if final_resp is None and not REMOTE_BACKEND_ONLY:
                    in_res = get_inprocess_resources()
                    cache = in_res.get("cache")
                    agent = in_res.get("agent")
                    _settings = _get_standalone_settings()

                    if enable_cache and cache:
                        st.write("1. ⚡ Checking Entity-Scoped Semantic Cache (Cosine Threshold ≥ 0.93)...")
                        cached_data = cache.check_cache(
                            question=query_input,
                            query_type="compliance_qa",
                            extracted_entities=[],
                            category_filter=cat_filter_val,
                            entity_type=entity_type_filter_val,
                            effective_date=effective_date_filter,
                            historical_mode=effective_historical_mode,
                            corpus_version=corpus_version,
                        )
                        if cached_data:
                            cache_hit = True
                            final_resp = cached_data["response"]
                            st.write("✓ Semantic Cache Hit! Intercepted repeat query with Entity Guard.")
                    if not cache_hit and agent:
                        from src.agent.graph import build_langfuse_run_config, flush_langfuse

                        st.write(f"2. 🧭 Routing Intent via {_settings.FAST_LLM_MODEL}...")
                        st.write("3. 🔎 Executing Hybrid Dense + Sparse BM25 RRF Search & FlashRank Reranking...")
                        st.write("4. ⚖️ Multi-Criteria Authoritative Batch Grading...")
                        st.write(f"5. 📜 Synthesizing Cited Response via {_settings.SYNTHESIS_LLM_MODEL} & Substring Verification...")

                        run_config = build_langfuse_run_config(
                            tags=["streamlit", "compliance_qa"],
                            metadata={
                                "category_filter": cat_filter_val,
                                "entity_type": entity_type_filter_val,
                                "effective_date": effective_date_filter,
                                "historical_mode": effective_historical_mode,
                            },
                        )
                        invoke_kwargs = {"config": run_config} if run_config.get("callbacks") else {}
                        try:
                            final_state = agent.invoke(
                                {
                                    "question": query_input,
                                    "category_filter": cat_filter_val,
                                    "entity_type_filter": entity_type_filter_val,
                                    "effective_date": effective_date_filter,
                                    "historical_query": effective_historical_mode,
                                    "retry_count": 0,
                                    "search_query": query_input,
                                },
                                **invoke_kwargs,
                            )
                        except Exception as exc:
                            final_state = {}
                            st.error(f"Compliance pipeline execution failed: {exc}")
                        finally:
                            if run_config.get("callbacks"):
                                flush_langfuse()

                        resp_obj = final_state.get("final_response")
                        if resp_obj:
                            final_resp = resp_obj.model_dump()
                            retries = final_state.get("retry_count", 0)
                            if enable_cache and cache:
                                cache.store_cache(
                                    question=query_input,
                                    query_type="compliance_qa",
                                    extracted_entities=final_state.get("extracted_entities", []),
                                    response=resp_obj,
                                    category_filter=cat_filter_val,
                                    entity_type=entity_type_filter_val,
                                    effective_date=effective_date_filter,
                                    historical_mode=effective_historical_mode,
                                    corpus_version=corpus_version,
                                )

                if final_resp:
                    status_box.update(label="✓ Compliance Evaluation Complete", state="complete", expanded=False)
                else:
                    status_box.update(label="✗ Compliance Evaluation Failed", state="error", expanded=True)

            elapsed_ms = (time.time() - start_t) * 1000.0

            if final_resp:
                # Render Badges
                c1, c2, c3, c4 = st.columns(4)
                risk = final_resp.get("risk_level", "INFO")
                risk_color = "🔴" if risk in ["HIGH", "CRITICAL", "UNVERIFIED"] else "🟡" if risk == "MEDIUM" else "🟢"
                c1.markdown(f"**Regulatory Risk Tier:** {risk_color} `{risk}`")
                c2.markdown(f"**Evidence / Status:** `{final_resp.get('evidence_sufficiency', 'SUFFICIENT')}` | `{final_resp.get('applicable_status', 'ACTIVE')}`")
                c3.markdown(f"**Execution Latency:** `{elapsed_ms:.1f}ms`")
                c4.markdown(f"**Cache Telemetry:** `{'⚡ Cache Hit (0 Tokens)' if cache_hit else f'Fresh RAG Pass ({retries} retries)'}`")

                st.markdown("### Compliance Synthesis")
                st.info(final_resp.get("answer", ""))

                # Render Citations
                citations = final_resp.get("citations", [])
                if citations:
                    st.markdown("### Verifiable Statutory Citations")
                    for idx, cit in enumerate(citations, 1):
                        is_verified = cit.get("verified", False)
                        v_status = cit.get("verification_status", "UNVERIFIED")
                        badge = f"✅ **✓ Verified** (`{v_status}`)" if is_verified else f"⚠️ **Unverified** (`{v_status}`)"
                        page_str = f"Page {cit.get('page_number')}" if cit.get('page_number') else (cit.get('source_location') or 'N/A')
                        with st.expander(f"Citation {idx}: {cit.get('circular_name')} — {cit.get('section_clause')} ({page_str})"):
                            st.markdown(f"**Verification Status:** {badge}")
                            if cit.get("document_id"):
                                st.markdown(f"**Document ID:** `{cit['document_id']}`")
                            if cit.get("source_url"):
                                st.markdown(f"**Official Source URL:** {cit['source_url']}")
                            st.markdown("**Verbatim Quote from Authoritative Regulatory Text:**")
                            _vq = cit.get("verbatim_quote", "")
                            st.code('"' + _vq + '"', language="text")
            elif remote_error_msg:
                st.error(f"Remote compliance query failed: {remote_error_msg}")
            else:
                st.error("No compliance response could be generated. Please verify service logs.")

# ----------------- TAB 2: FINTECH CLAUSE AUDITOR -----------------
with tab2:
    st.subheader("Fintech Contract Clause Compliance Auditor")
    st.markdown("Paste drafted fintech loan agreements, partner contracts, or user consent clauses to automatically audit against active RBI Master Directions.")

    samples_contracts = {
        "Sample 1: Prohibited Data Scraping & Cooling-Off Violation": (
            "The borrower irrevocably consents that the DLA may access phone contacts, call logs, "
            "and photo gallery for credit scoring, and agrees to a 1-day cooling-off period subject to a 5% foreclosure fee."
        ),
        "Sample 2: Third-Party Escrow Pool Account Violation": (
            "Disbursals of all digital credit lines shall be routed into the Lending Service Provider's "
            "centralized collection escrow pool account prior to final transfer to borrower."
        ),
        "Sample 3: Permanent Biometric Storage Violation": (
            "Borrower biometric authentication credentials and raw fingerprint templates shall be "
            "stored permanently on the DLA server for seamless subsequent login and transaction approvals."
        )
    }

    selected_sample_clause = st.selectbox("Pre-load Non-Compliant Fintech Clause:", options=list(samples_contracts.keys()))
    contract_text_area = st.text_area(
        "Fintech Contract Language:",
        value=samples_contracts[selected_sample_clause],
        height=140
    )

    if st.button("Run RBI Statutory Audit", type="primary", use_container_width=True):
        if not contract_text_area.strip():
            st.warning("Please provide contract text.")
        elif REMOTE_BACKEND_ONLY and not backend_connected:
            st.error(
                f"Cannot execute contract audit because the remote FastAPI backend is disconnected: "
                f"{_LAST_BACKEND_ERROR or 'Backend unavailable.'}"
            )
        else:
            report_data = None
            remote_audit_error: Optional[str] = None
            with st.spinner("Decomposing atomic stipulations and auditing against RBI Master Directions..."):
                if backend_connected:
                    try:
                        audit_payload: Dict[str, Any] = {"contract_text": contract_text_area}
                        if entity_type_filter_val:
                            audit_payload["entity_type"] = entity_type_filter_val
                        if effective_date_filter:
                            audit_payload["effective_date"] = effective_date_filter
                        request_timeout = get_backend_request_timeout()
                        resp = requests.post(
                            f"{FASTAPI_URL}/api/v1/audit",
                            json=audit_payload,
                            headers=build_backend_headers(),
                            timeout=request_timeout,
                        )
                        if resp.status_code == 200:
                            report_data = resp.json()
                        else:
                            remote_audit_error = format_backend_error(
                                FASTAPI_URL, status_code=resp.status_code, detail=resp.text
                            )
                            if REMOTE_BACKEND_ONLY:
                                st.error(remote_audit_error)
                            else:
                                st.warning(f"Backend audit returned status {resp.status_code}. Using in-process fallback.")
                    except Exception as e:
                        remote_audit_error = format_backend_error(
                            FASTAPI_URL, exc=e, timeout_seconds=get_backend_request_timeout()
                        )
                        if REMOTE_BACKEND_ONLY:
                            st.error(remote_audit_error)
                        else:
                            st.warning(f"Backend audit request failed: {e}. Using in-process fallback.")

                if report_data is None and not REMOTE_BACKEND_ONLY:
                    in_res = get_inprocess_resources()
                    auditor = in_res.get("auditor")
                    if auditor:
                        try:
                            rep = auditor(
                                contract_text_area,
                                entity_type=entity_type_filter_val,
                                as_of_date=effective_date_filter,
                            )
                            report_data = rep.model_dump()
                        except Exception as exc:
                            st.error(f"In-process contract audit failed: {exc}")

            if report_data:
                overall_verdict = report_data.get("overall_verdict", "REVIEW_REQUIRED")
                summary = report_data.get("summary", "")
                findings = report_data.get("clause_findings", [])
                latency_ms = report_data.get("latency_ms", 0.0)

                # Render Overall Verdict Banner
                if overall_verdict in ["NON_COMPLIANT", "FAIL"]:
                    st.error(f"🚨 **OVERALL COMPLIANCE VERDICT: NON_COMPLIANT** — {summary}")
                elif overall_verdict == "REVIEW_REQUIRED":
                    st.warning(f"⚠️ **OVERALL COMPLIANCE VERDICT: REVIEW_REQUIRED** — {summary}")
                elif overall_verdict == "COMPLIANT":
                    st.success(f"✅ **OVERALL COMPLIANCE VERDICT: COMPLIANT** — {summary}")
                else:
                    st.info(f"ℹ️ **OVERALL COMPLIANCE VERDICT: {overall_verdict}** — {summary}")

                m1, m2, m3 = st.columns(3)
                m1.metric("Audit Latency", f"{latency_ms:.1f}ms")
                m2.metric("Verified Findings", f"{report_data.get('verified_obligations_count', 0)}")
                m3.metric("Flagged Violations", f"{report_data.get('flagged_violations_count', 0)}")
                st.markdown("### Clause-by-Clause Statutory Findings")

                for i, finding in enumerate(findings, 1):
                    f_status = finding.get("compliance_status", "REVIEW_REQUIRED")
                    if f_status in ["FAIL", "NON_COMPLIANT"]:
                        status_icon = "❌ FAIL"
                    elif f_status in ["REVIEW_REQUIRED", "INSUFFICIENT_EVIDENCE", "PARTIALLY_COMPLIANT"]:
                        status_icon = "⚠️ REVIEW REQUIRED"
                    else:
                        status_icon = "✅ PASS"

                    excerpt = finding.get("contract_excerpt", "")
                    with st.expander(f"Finding {i}: [{status_icon}] {excerpt[:80]}..."):
                        st.markdown(f"**Contractual Excerpt:** `{excerpt}`")
                        st.markdown(
                            f"**Compliance Status:** `{f_status}` | "
                            f"**Risk Tier:** `{finding.get('risk_level', 'MEDIUM')}` | "
                            f"**Verification:** `{finding.get('verification_status', 'UNVERIFIED')}`"
                        )
                        if finding.get("obligation_id"):
                            st.markdown(f"**Obligation ID:** `{finding['obligation_id']}`")
                        source = finding.get("regulatory_source") or finding.get("circular_name")
                        clause = finding.get("applicable_clause") or finding.get("violated_clause")
                        page = finding.get("page_number")
                        if source or clause:
                            loc_detail = f"Page {page}" if page else (finding.get("source_location") or "Unpaginated / Electronic Source")
                            st.markdown(f"**Governing Regulation:** `{source or 'RBI Master Direction'}` ({clause}, {loc_detail})")
                        if finding.get("verbatim_rbi_rule"):
                            st.markdown(f"**Verbatim Statutory Rule:** *\"{finding['verbatim_rbi_rule']}\"*")
                        st.markdown("**Mandatory Legal Remediation Rewrite:**")
                        st.success(finding.get("remediation_advice", "Review clause with legal counsel."))
            elif remote_audit_error:
                st.error(f"Remote contract audit failed: {remote_audit_error}")
            else:
                st.error("Audit failed to execute. Please verify engine connectivity.")

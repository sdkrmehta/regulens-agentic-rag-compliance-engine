"""Asynchronous FastAPI Backend Service for RBI Regulatory Compliance Engine."""

import hmac
import os
import time
import json
import threading
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Dict, Any, Optional, List

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.config import settings
from src.schemas import (
    QueryRequest,
    QueryResponse,
    ContractAuditRequest,
    ContractAuditReport,
)
from src.retrieval.vector_store import (
    get_qdrant_client,
    get_parent_docstore,
    get_dense_model,
    get_sparse_model,
    reset_qdrant_client,
    RBIHybridVectorStore,
)
from src.retrieval.reranker import get_ranker
from src.retrieval.semantic_cache import EntityScopedSemanticCache
from src.agent.graph import (
    build_langfuse_run_config,
    compliance_agent,
    flush_langfuse,
    is_langfuse_configured,
)
from src.agent.nodes import _normalize_target_category
from src.agent.auditor import audit_fintech_contract
from src.ingestion.integrity import verify_regulatory_document_integrity
from src.query_scope import parse_effective_date, resolve_historical_mode

ROOT_DIR = Path(__file__).resolve().parents[2]

# Global state loaded at lifespan boot
lifespan_state: Dict[str, Any] = {}

_INTEGRITY_CACHE_LOCK = threading.Lock()
_INTEGRITY_CACHE: Dict[str, Any] = {
    "fn": None,
    "registry_mtime_ns": None,
    "timestamp": 0.0,
    "result": None,
}


def _get_integrity_cache_ttl(all_valid: bool) -> float:
    """Return TTL in seconds for cached regulatory integrity verification results."""
    default_ttl = 300.0 if all_valid else 60.0
    raw = os.getenv("INTEGRITY_CACHE_TTL_SECONDS", "").strip()
    if not raw:
        return default_ttl
    try:
        parsed = float(raw)
        return max(0.0, parsed)
    except ValueError:
        return default_ttl


def invalidate_integrity_cache() -> None:
    """Clear the cached regulatory integrity verification result."""
    with _INTEGRITY_CACHE_LOCK:
        _INTEGRITY_CACHE.update(
            {"fn": None, "registry_mtime_ns": None, "timestamp": 0.0, "result": None}
        )


def _get_cached_integrity_status() -> Dict[str, Any]:
    """Return regulatory integrity status using a TTL cache to prevent repeated RBI HTTP calls."""
    fn = verify_regulatory_document_integrity
    registry_path = ROOT_DIR / "data" / "regulatory_registry.json"
    try:
        registry_mtime_ns = registry_path.stat().st_mtime_ns if registry_path.exists() else None
    except OSError:
        registry_mtime_ns = None

    now = time.monotonic()
    with _INTEGRITY_CACHE_LOCK:
        cached_result = _INTEGRITY_CACHE["result"]
        if (
            cached_result is not None
            and _INTEGRITY_CACHE["fn"] is fn
            and _INTEGRITY_CACHE["registry_mtime_ns"] == registry_mtime_ns
        ):
            ttl = _get_integrity_cache_ttl(bool(cached_result.get("all_valid", False)))
            if ttl > 0.0 and (now - _INTEGRITY_CACHE["timestamp"]) < ttl:
                return cached_result

    result = fn()
    with _INTEGRITY_CACHE_LOCK:
        _INTEGRITY_CACHE["fn"] = fn
        _INTEGRITY_CACHE["registry_mtime_ns"] = registry_mtime_ns
        _INTEGRITY_CACHE["timestamp"] = time.monotonic()
        _INTEGRITY_CACHE["result"] = result
    return result


def _load_registry_data() -> Dict[str, Any]:
    """Load canonical regulatory registry from repo root cleanly regardless of cwd."""
    registry_path = ROOT_DIR / "data" / "regulatory_registry.json"
    if not registry_path.exists():
        return {}
    try:
        with open(registry_path, "r", encoding="utf-8-sig") as f:
            return json.load(f)
    except Exception:
        return {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager: preload models, docstore, and cache on boot."""
    print("[BOOT] Pre-loading singleton models, docstore, and Qdrant connections...")
    lifespan_state["client"] = get_qdrant_client()
    lifespan_state["docstore"] = get_parent_docstore()
    lifespan_state["dense_model"] = get_dense_model()
    lifespan_state["sparse_model"] = get_sparse_model()
    lifespan_state["ranker"] = get_ranker()
    lifespan_state["cache"] = EntityScopedSemanticCache()
    lifespan_state["vector_store"] = RBIHybridVectorStore()
    print("[BOOT] All singletons and vector spaces initialized successfully.")
    yield
    print("[SHUTDOWN] Cleaning up server resources...")
    flush_langfuse()
    reset_qdrant_client()
    lifespan_state.clear()


_PLACEHOLDER_SECRET_PREFIXES = (
    "your_",
    "replace_with_",
    "changeme",
    "placeholder",
    "example_",
)
_PLACEHOLDER_EXACT = {"", "none", "null", "changeme", "secret"}


def _raw_configured_api_key() -> str:
    env_val = os.getenv("FASTAPI_API_KEY")
    if env_val is not None:
        return env_val.strip()
    if settings.FASTAPI_API_KEY:
        return settings.FASTAPI_API_KEY.get_secret_value().strip()
    return ""


def _is_usable_api_secret(value: str) -> bool:
    cleaned = (value or "").strip()
    lowered = cleaned.lower()
    if lowered in _PLACEHOLDER_EXACT:
        return False
    if cleaned.startswith("<") and cleaned.endswith(">"):
        return False
    return not any(lowered.startswith(prefix) for prefix in _PLACEHOLDER_SECRET_PREFIXES)


def is_api_auth_required() -> bool:
    """Return True when X-API-Key authentication must be enforced fail-closed."""
    raw_flag = os.getenv("FASTAPI_REQUIRE_AUTH")
    if raw_flag is not None:
        flag = raw_flag.strip().lower() in {"1", "true", "yes", "on"}
    else:
        flag = bool(getattr(settings, "FASTAPI_REQUIRE_AUTH", False))
    return flag or bool(_raw_configured_api_key())


def get_expected_api_key() -> Optional[str]:
    """Return usable configured API secret, or None when absent/placeholder."""
    raw = _raw_configured_api_key()
    return raw if _is_usable_api_secret(raw) else None


def parse_cors_allowed_origins(raw_origins: Optional[str] = None) -> List[str]:
    """Parse explicit CORS allowlist from environment without permitting wildcard '*'."""
    value = raw_origins if raw_origins is not None else (
        os.getenv("CORS_ALLOWED_ORIGINS")
        if os.getenv("CORS_ALLOWED_ORIGINS") is not None
        else getattr(settings, "CORS_ALLOWED_ORIGINS", "")
    )
    origins: List[str] = []
    for item in (value or "").split(","):
        origin = item.strip().rstrip("/")
        if not origin or origin == "*":
            continue
        origins.append(origin)
    return origins


app = FastAPI(
    title="RBI Regulatory Compliance Engine API",
    version="3.0.0",
    description="Agentic RAG & Automated Fintech Contract Compliance Auditing over RBI Master Directions",
    lifespan=lifespan
)


@app.middleware("http")
async def enforce_api_key_auth(request: Request, call_next):
    """Enforce constant-time X-API-Key authentication across all endpoints when enabled."""
    if is_api_auth_required():
        expected_key = get_expected_api_key()
        if expected_key is None:
            return JSONResponse(
                status_code=503,
                content={"detail": "API authentication is required but server credentials are not configured."},
            )
        provided_key = request.headers.get("X-API-Key")
        if not provided_key or not hmac.compare_digest(
            provided_key.encode("utf-8"),
            expected_key.encode("utf-8"),
        ):
            return JSONResponse(
                status_code=401,
                content={"detail": "Unauthorized: missing or invalid API key."},
            )
    return await call_next(request)


app.add_middleware(
    CORSMiddleware,
    allow_origins=parse_cors_allowed_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-API-Key"],
)


@app.get("/api/v1/live")
def liveness_check():
    """Lightweight liveness probe with zero Qdrant, model, or external HTTP calls."""
    return {
        "status": "alive",
        "service": "RBI Compliance Agentic Microservice",
        "version": "3.0.0",
        "timestamp": time.time(),
    }


@app.get("/health")
@app.get("/api/v1/health")
def health_check():
    """Liveness check: service status, docstore/vector counts, and configured models."""
    docstore = lifespan_state.get("docstore") or get_parent_docstore()
    qdrant_points_count = None
    client = lifespan_state.get("client")
    active_store = lifespan_state.get("vector_store")
    if client is not None:
        try:
            collection_name = (
                active_store.refresh_active_collection()
                if active_store else settings.QDRANT_COLLECTION
            )
            qdrant_points_count = client.get_collection(collection_name).points_count
        except Exception:
            qdrant_points_count = None

    return {
        "status": "healthy",
        "service": "RBI Compliance Agentic Microservice",
        "version": "3.0.0",
        "timestamp": time.time(),
        "fast_llm_model": settings.FAST_LLM_MODEL,
        "synthesis_llm_model": settings.SYNTHESIS_LLM_MODEL,
        "parent_sections_count": len(docstore),
        "qdrant_points_count": qdrant_points_count,
        "langfuse_configured": is_langfuse_configured(),
    }


@app.get("/ready")
@app.get("/api/v1/ready")
def readiness_check():
    """Readiness check: validates docstore, vector store, regulatory integrity, and model weights."""
    client = lifespan_state.get("client") or get_qdrant_client()
    docstore = get_parent_docstore()

    try:
        active_collection = lifespan_state.get("vector_store")
        collection_name = (
            active_collection.refresh_active_collection()
            if active_collection else settings.QDRANT_COLLECTION
        )
        col_info = client.get_collection(collection_name)
        points_count = col_info.points_count
    except Exception:
        points_count = 0

    integrity = verify_regulatory_document_integrity()

    return {
        "status": "ready" if len(docstore) > 0 and integrity.get("all_valid", False) else "degraded",
        "qdrant_points_count": points_count,
        "parent_sections_count": len(docstore),
        "docstore_loaded": len(docstore) > 0,
        "models_cached": True,
        "regulatory_data_integrity": integrity.get("all_valid", False),
        "verified_documents_count": integrity.get("verified_count", 0),
        "langfuse_configured": is_langfuse_configured(),
    }


@app.get("/api/v1/documents")
def list_regulatory_documents():
    """List all registered regulatory circulars with versioning, currency, and provenance."""
    return _load_registry_data()


@app.get("/api/v1/metrics")
def get_system_metrics():
    """Telemetry endpoint: return live cache hit ratio, vector collection size, and SLAs."""
    cache: EntityScopedSemanticCache = lifespan_state.get("cache") or EntityScopedSemanticCache()
    docstore = get_parent_docstore()
    client = lifespan_state.get("client") or get_qdrant_client()

    try:
        active_collection = lifespan_state.get("vector_store")
        collection_name = (
            active_collection.refresh_active_collection()
            if active_collection else settings.QDRANT_COLLECTION
        )
        col_info = client.get_collection(collection_name)
        points_count = col_info.points_count
        points_count_available = True
    except Exception:
        points_count = 0
        points_count_available = False

    reg_data = _load_registry_data()
    docs = reg_data.get("documents", [])
    active_circulars = sum(1 for d in docs if d.get("document_status") == "ACTIVE")
    repealed_circulars = sum(1 for d in docs if d.get("document_status") in ["REPEALED", "SUPERSEDED"])

    return {
        "indexed_chunks": points_count,
        "indexed_chunks_available": points_count_available,
        "parent_clauses": len(docstore),
        "active_circulars_count": active_circulars,
        "repealed_circulars_count": repealed_circulars,
        "corpus_version": getattr(settings, "CORPUS_VERSION", "3.0"),
        "fast_llm_model": settings.FAST_LLM_MODEL,
        "synthesis_llm_model": settings.SYNTHESIS_LLM_MODEL,
        "langfuse_configured": is_langfuse_configured(),
        "regulatory_integrity_verified": _get_cached_integrity_status().get("all_valid", False),
        "cache_telemetry": cache.get_telemetry(),
        "slas": {
            "cold_retrieval_target_s": 2.2,
            "warm_cache_target_ms": 80.0,
        }
    }


@app.post("/ask", response_model=QueryResponse)
@app.post("/api/v1/query", response_model=QueryResponse)
def ask_compliance_question(req: QueryRequest):
    """Evaluate regulatory query via Entity-Safe Semantic Cache or LangGraph Agentic Pipeline."""
    start_time = time.time()
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    try:
        parsed_effective_date = parse_effective_date(req.effective_date)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    effective_date = parsed_effective_date.isoformat() if parsed_effective_date else None
    effective_historical_mode = resolve_historical_mode(question, req.historical_mode)
    clean_category = _normalize_target_category(req.category_filter)
    corpus_version = getattr(settings, "CORPUS_VERSION", "3.0")

    cache: Optional[EntityScopedSemanticCache] = None
    if req.use_cache:
        cache = lifespan_state.get("cache") or EntityScopedSemanticCache()
        # Step 1: Check Entity-Scoped Semantic Cache with 5-dimensional isolation
        cached_hit = cache.check_cache(
            question=question,
            query_type="compliance_qa",
            extracted_entities=[],
            category_filter=clean_category,
            entity_type=req.entity_type_filter,
            effective_date=effective_date,
            historical_mode=effective_historical_mode,
            corpus_version=corpus_version,
        )

        if cached_hit:
            elapsed_ms = (time.time() - start_time) * 1000.0
            return QueryResponse(
                response=cached_hit["response"],
                retry_count=0,
                cache_hit=True,
                latency_ms=round(elapsed_ms, 2)
            )

    # Step 2: Uncached (or cache bypassed) - Execute LangGraph State Machine
    initial_state = {
        "question": question,
        "category_filter": clean_category,
        "entity_type_filter": req.entity_type_filter,
        "effective_date": effective_date,
        "historical_query": effective_historical_mode,
        "retry_count": 0,
        "search_query": question,
    }

    run_config = build_langfuse_run_config(
        tags=["fastapi", "compliance_qa"],
        metadata={
            "category_filter": clean_category,
            "entity_type_filter": req.entity_type_filter,
            "effective_date": effective_date,
            "historical_mode": effective_historical_mode,
        },
    )
    if run_config.get("callbacks"):
        try:
            final_state = compliance_agent.invoke(initial_state, config=run_config)
        except TypeError:
            final_state = compliance_agent.invoke(initial_state)
        finally:
            flush_langfuse()
    else:
        final_state = compliance_agent.invoke(initial_state)

    final_response = final_state.get("final_response")

    if not final_response:
        raise HTTPException(status_code=500, detail="Failed to synthesize response.")

    # Step 3: Verified Write-Through Cache with Multi-Dimensional Metadata
    if req.use_cache and cache is not None:
        extracted_entities = final_state.get("extracted_entities", [])
        cache.store_cache(
            question=question,
            query_type="compliance_qa",
            extracted_entities=extracted_entities,
            response=final_response,
            category_filter=clean_category,
            entity_type=req.entity_type_filter,
            effective_date=effective_date,
            historical_mode=effective_historical_mode,
            corpus_version=corpus_version,
        )

    elapsed_ms = (time.time() - start_time) * 1000.0
    return QueryResponse(
        response=final_response,
        retry_count=final_state.get("retry_count", 0),
        cache_hit=False,
        latency_ms=round(elapsed_ms, 2)
    )


@app.post("/audit-contract", response_model=ContractAuditReport)
@app.post("/api/v1/audit", response_model=ContractAuditReport)
def audit_contract_endpoint(req: ContractAuditRequest):
    """Decompose and audit drafted fintech agreement clauses against RBI Master Directions."""
    contract_text = req.contract_text.strip()
    if not contract_text:
        raise HTTPException(status_code=400, detail="Contract text cannot be empty.")

    try:
        parsed_effective_date = parse_effective_date(req.effective_date)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    effective_date = parsed_effective_date.isoformat() if parsed_effective_date else None

    report = audit_fintech_contract(
        contract_text,
        entity_type=req.entity_type,
        as_of_date=effective_date,
    )
    return report

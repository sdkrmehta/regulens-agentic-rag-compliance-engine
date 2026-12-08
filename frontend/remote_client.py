"""Lightweight HTTP client and configuration helpers for the ReguLens Streamlit frontend.

This module intentionally depends only on Python's standard library and ``requests``
so the Render frontend can run without installing heavy backend AI/ML packages.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional
from urllib.parse import urlparse

import requests


_TRUE_VALUES = {"1", "true", "yes", "on"}


def parse_bool_env(name: str, default: bool = False) -> bool:
    """Parse a boolean environment flag cleanly."""
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in _TRUE_VALUES


def get_positive_float_env(name: str, default: float) -> float:
    """Read a positive float environment variable with safe fallback."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
        return value if value > 0.0 else default
    except ValueError:
        return default


def is_remote_backend_only() -> bool:
    """Return True when the frontend must only talk to a remote FastAPI backend."""
    return parse_bool_env("REMOTE_BACKEND_ONLY", default=False)


def get_backend_health_timeout() -> float:
    """Return timeout in seconds for health/liveness and metrics HTTP checks."""
    return get_positive_float_env("BACKEND_HEALTH_TIMEOUT_SECONDS", 8.0)


def get_backend_request_timeout() -> float:
    """Return timeout in seconds for compliance query and contract audit requests."""
    return get_positive_float_env("BACKEND_REQUEST_TIMEOUT_SECONDS", 120.0)


def get_metrics_cache_ttl() -> float:
    """Return TTL in seconds for caching backend dashboard metrics in session state."""
    return get_positive_float_env("METRICS_CACHE_TTL_SECONDS", 30.0)


def get_configured_fastapi_url() -> Optional[str]:
    """Return explicitly configured FASTAPI_URL without trailing slash, or None."""
    raw = os.getenv("FASTAPI_URL", "").strip().rstrip("/")
    return raw or None


def get_candidate_backend_urls() -> List[str]:
    """Return backend base URLs to probe without silently falling back to localhost/Docker.

    When ``FASTAPI_URL`` is explicitly configured, only that exact URL is returned.
    When ``REMOTE_BACKEND_ONLY=true`` and ``FASTAPI_URL`` is missing, returns ``[]``
    so the UI fails closed rather than probing local or Docker-internal hosts.
    """
    configured = get_configured_fastapi_url()
    if configured:
        return [configured]
    if is_remote_backend_only():
        return []
    return [
        "http://fastapi-backend:8000",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ]


def sanitize_url_for_display(url: str) -> str:
    """Format a backend URL for UI display without leaking userinfo or query strings."""
    if not url:
        return "unconfigured"
    parsed = urlparse(url)
    if parsed.scheme and parsed.hostname:
        port_part = f":{parsed.port}" if parsed.port else ""
        return f"{parsed.scheme}://{parsed.hostname}{port_part}"
    return url.split("?", 1)[0].split("#", 1)[0]


def _scrub_secret(text: str) -> str:
    """Remove any configured backend API key from strings before display or logging."""
    cleaned = text or ""
    secret = os.getenv("FASTAPI_API_KEY", "").strip()
    if secret:
        cleaned = cleaned.replace(secret, "[REDACTED]")
    return cleaned


def get_configured_api_key() -> Optional[str]:
    """Return configured FASTAPI_API_KEY from environment without caching in session state."""
    raw = os.getenv("FASTAPI_API_KEY", "").strip()
    return raw or None


def format_backend_error(
    url: str,
    exc: Optional[Exception] = None,
    status_code: Optional[int] = None,
    detail: str = "",
    timeout_seconds: Optional[float] = None,
) -> str:
    """Build a concise, secret-free diagnostic message for backend connectivity failures."""
    safe_url = sanitize_url_for_display(url)
    if status_code in (401, 403):
        return (
            f"Authentication failed against FastAPI backend at {safe_url} (HTTP {status_code}). "
            "Ensure FASTAPI_API_KEY is configured consistently in Render and your local .env file."
        )
    if status_code == 503:
        clean_detail = _scrub_secret((detail or "").strip())
        if len(clean_detail) > 200:
            clean_detail = clean_detail[:200] + "..."
        suffix = f": {clean_detail}" if clean_detail else ""
        return f"Backend at {safe_url} returned HTTP 503{suffix}."
    if status_code is not None:
        clean_detail = _scrub_secret((detail or "").strip())
        if len(clean_detail) > 200:
            clean_detail = clean_detail[:200] + "..."
        suffix = f": {clean_detail}" if clean_detail else ""
        return f"Backend at {safe_url} returned HTTP {status_code}{suffix}."
    if isinstance(exc, requests.Timeout):
        limit = f" after {timeout_seconds:.0f}s" if timeout_seconds else ""
        return (
            f"Request to FastAPI backend at {safe_url} timed out{limit}. "
            "Check tunnel latency, local laptop load, or increase the configured timeout."
        )
    if exc is not None:
        return (
            f"Unable to reach FastAPI backend at {safe_url} ({type(exc).__name__}). "
            "Verify that your local FastAPI server, Qdrant container, and Cloudflare Tunnel are running."
        )
    return f"FastAPI backend at {safe_url} is unavailable."


def build_backend_headers() -> Dict[str, str]:
    """Return HTTP headers for backend requests including X-API-Key when configured."""
    api_key = get_configured_api_key()
    if api_key:
        return {"X-API-Key": api_key}
    return {}

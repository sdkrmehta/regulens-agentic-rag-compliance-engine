"""Lightweight HTTP client and configuration helpers for the ReguLens Streamlit frontend.

This module intentionally depends only on Python's standard library and ``requests``
so the Render frontend can run without installing heavy backend AI/ML packages.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional
from urllib.parse import urlparse


_TRUE_VALUES = {"1", "true", "yes", "on"}


def parse_bool_env(name: str, default: bool = False) -> bool:
    """Parse a boolean environment flag cleanly."""
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in _TRUE_VALUES


def is_remote_backend_only() -> bool:
    """Return True when the frontend must only talk to a remote FastAPI backend."""
    return parse_bool_env("REMOTE_BACKEND_ONLY", default=False)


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


def format_backend_error(
    url: str,
    exc: Optional[Exception] = None,
    status_code: Optional[int] = None,
    detail: str = "",
) -> str:
    """Build a concise, secret-free diagnostic message for backend connectivity failures."""
    safe_url = sanitize_url_for_display(url)
    if status_code is not None:
        clean_detail = (detail or "").strip()
        if len(clean_detail) > 200:
            clean_detail = clean_detail[:200] + "..."
        suffix = f": {clean_detail}" if clean_detail else ""
        return f"Backend at {safe_url} returned HTTP {status_code}{suffix}."
    if exc is not None:
        return (
            f"Unable to reach FastAPI backend at {safe_url} ({type(exc).__name__}). "
            "Verify that your local FastAPI server, Qdrant container, and Cloudflare Tunnel are running."
        )
    return f"FastAPI backend at {safe_url} is unavailable."


def build_backend_headers() -> Dict[str, str]:
    """Return HTTP headers for backend requests (extended with auth in Phase 3)."""
    return {}

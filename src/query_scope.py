"""Shared request-scope normalization for routing, retrieval, and cache lookup."""

import re
import json
from functools import lru_cache
from pathlib import Path
from datetime import date


_HISTORICAL_QUERY_PATTERNS = tuple(re.compile(pattern, re.IGNORECASE) for pattern in (
    r"\b(?:historical|repealed|superseded|former|previous|earlier|legacy)\b",
    r"\b(?:old|prior|previous|earlier)\s+(?:[a-z0-9-]+\s+){0,3}(?:guidelines?|directions?|circulars?|rules?|provisions?|framework)\b",
    r"\b(?:prior\s+to|before|as\s+of|up\s+to)\s+(?:19|20)\d{2}\b",
))


def parse_effective_date(value: str | None) -> date | None:
    """Parse the public point-in-time date format (strict YYYY-MM-DD).

    ``None`` means the caller did not request point-in-time filtering. Empty,
    malformed, and non-calendar dates are invalid and raise ``ValueError`` so
    they cannot silently turn a filtered query into an unfiltered one.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("effective_date must use YYYY-MM-DD format")
    normalized = value.strip()
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", normalized):
        raise ValueError("effective_date must use YYYY-MM-DD format")
    try:
        return date.fromisoformat(normalized)
    except ValueError as exc:
        raise ValueError("effective_date must be a valid calendar date") from exc


def resolve_historical_mode(question: str, explicit_mode: bool = False) -> bool:
    """Combine the explicit request toggle with one shared historical-intent rule."""
    if bool(explicit_mode):
        return True
    normalized = question or ""
    if any(pattern.search(normalized) for pattern in _HISTORICAL_QUERY_PATTERNS):
        return True
    historical_years = _repealed_publication_years()
    return any(year in historical_years for year in re.findall(r"\b(?:19|20)\d{2}\b", normalized))


@lru_cache(maxsize=1)
def _repealed_publication_years() -> frozenset[str]:
    """Get historical years from the registry, avoiding year-only false positives."""
    registry_path = Path(__file__).resolve().parent.parent / "data" / "regulatory_registry.json"
    try:
        documents = json.loads(registry_path.read_text(encoding="utf-8-sig")).get("documents", [])
    except (OSError, ValueError, TypeError):
        return frozenset()
    years = set()
    for document in documents:
        if document.get("document_status") not in {"REPEALED", "SUPERSEDED"}:
            continue
        publication_date = str(document.get("publication_date") or "")
        match = re.match(r"^(?:19|20)\d{2}", publication_date)
        if match:
            years.add(match.group(0))
    return frozenset(years)


def resolve_cache_query_type(question: str) -> str:
    """Deterministic cache intent scope used before the LLM router runs."""
    normalized = (question or "").lower()
    out_of_scope = (
        "weather", "cricket", "movie", "recipe", "stock market tips", "personal tax advice",
    )
    if any(term in normalized for term in out_of_scope):
        return "out_of_scope"
    audit_terms = (
        "borrower agrees", "cooling-off period subject to", "loan agreement",
        "hereby consents", "foreclosure fee",
    )
    if any(term in normalized for term in audit_terms) and len(normalized.split()) > 15:
        return "contract_audit"
    return "compliance_qa"

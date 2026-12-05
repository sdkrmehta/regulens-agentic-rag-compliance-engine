"""Deterministic Source-Specific Citation & Quotation Verification Engine.

Enforces strict document identity, circular provenance, quotation accuracy,
and independent page provenance verification against authoritative RBI Master Directions.

Page Verification Strategy
---------------------------
Page numbers are accepted only when the registry identifies a verified original PDF
page map. Processed Markdown markers and estimated page counts are not independent
evidence. If that provenance is missing, citations with page numbers are rejected and
the page number is cleared; citations with no page number may still be checked by quote.
"""

import json
import logging
import re
from copy import deepcopy
from difflib import SequenceMatcher
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Set
from urllib.parse import urlparse
from src.schemas import CitationItem, CitationVerificationStatus

logger = logging.getLogger(__name__)
ROOT_DIR = Path(__file__).resolve().parents[2]


def _resolve_repo_path(value: str | Path) -> Path:
    """Resolve repository-relative file paths deterministically regardless of cwd."""
    path = Path(value)
    return path if path.is_absolute() else ROOT_DIR / path

# Cached registry of valid RBI circulars
_REGISTRY_DOCS: Optional[Dict[str, Dict[str, Any]]] = None

# Page indexes are bound to the source and map hashes; stale mappings cannot
# survive a changed registry entry. Extracted authentic PDF pages share the key.
_PAGE_INDEX_CACHE: Dict[Tuple[str, str, str, str], List[Tuple[int, int, int]]] = {}
_PAGE_TEXT_CACHE: Dict[Tuple[str, str, str, str], List[str]] = {}



def _build_page_index(document_id: str) -> List[Tuple[int, int, int]]:
    """
    Build a character-offset page index for a source markdown file.

    Returns a list of (start_char, end_char, page_number) tuples covering
    the entire document.  Lookup: iterate until start_char <= quote_offset < end_char.

    Only explicit PDF page markers are accepted as provenance. A word-count
    estimate is not a source page reference.
    """
    registry = get_verified_registry()
    reg_entry = registry.get(document_id, {})
    cache_key = (
        document_id,
        str(reg_entry.get("source_hash") or ""),
        str(reg_entry.get("source_pdf_sha256") or ""),
        str(reg_entry.get("verified_page_map_sha256") or ""),
    )
    if cache_key in _PAGE_INDEX_CACHE:
        return _PAGE_INDEX_CACHE[cache_key]

    from src.ingestion.integrity import verify_pdf_page_provenance
    provenance_ok, page_map = verify_pdf_page_provenance(reg_entry)
    if not provenance_ok:
        return []
    source_filepath = reg_entry.get("source_filepath", "")
    if not source_filepath:
        return []

    md_path = _resolve_repo_path(source_filepath)
    if not md_path.exists():
        return []

    try:
        full_text = md_path.read_text(encoding="utf-8")
    except Exception as e:
        logger.warning(f"Could not read markdown source for page index ({document_id}): {e}")
        return []

    spans = [
        (int(span["start"]), int(span["end"]), int(span["page"]))
        for span in page_map["page_spans"]
        if int(span["end"]) <= len(full_text)
    ]
    _PAGE_INDEX_CACHE[cache_key] = spans
    _PAGE_TEXT_CACHE[cache_key] = page_map.get("_verified_pdf_page_texts", [])
    return spans


def independent_page_verification(
    verbatim_quote: str,
    document_id: str,
    cited_page: Optional[int],
) -> Tuple[bool, str]:
    """
    Independently verify that *cited_page* is consistent with where the verbatim
    quote actually appears in the original source markdown file for *document_id*.

    Returns:
        (is_consistent: bool, reason: str)

    A page claim succeeds only when an explicitly verified source page map locates the
    quote on that exact page. Missing provenance is a verification failure.
    """
    if cited_page is None:
        # No page claimed — nothing to independently verify
        return True, "No page number cited; independent verification skipped."

    page_index = _build_page_index(document_id)
    if not page_index:
        return False, f"Source page provenance unavailable for '{document_id}'; cited page cannot be verified."

    # Locate the verbatim quote inside the source text
    registry = get_verified_registry()
    source_filepath = registry.get(document_id, {}).get("source_filepath", "")
    md_path = _resolve_repo_path(source_filepath)
    if not md_path.exists():
        return False, "Source page provenance unavailable; cited page cannot be verified."

    try:
        full_text = md_path.read_text(encoding="utf-8")
    except Exception:
        return False, "Source page provenance unreadable; cited page cannot be verified."

    norm_full = normalize_statutory_text(full_text)
    norm_quote = normalize_statutory_text(verbatim_quote)
    quote_offset = norm_full.find(norm_quote)

    if quote_offset == -1:
        # Quote not found in source — cannot do page check (quote verification will catch this)
        return False, "Quote not located in the registered source; page provenance cannot be verified."

    # Resolve the raw source offset exactly by normalizing prefixes. This avoids
    # proportional offset guesses drifting across long documents.
    offset_map = _normalized_offset_map(full_text)
    normalized_quote_end = quote_offset + len(norm_quote) - 1
    if quote_offset >= len(offset_map) or normalized_quote_end >= len(offset_map):
        return False, "Could not map quotation to source page provenance."
    raw_offset = offset_map[quote_offset]
    raw_quote_end = offset_map[normalized_quote_end]

    # Find the page span that contains this offset
    actual_page = None
    for start, end, pnum in page_index:
        if start <= raw_offset < end and start <= raw_quote_end < end:
            actual_page = pnum
            break
    if actual_page is None:
        return False, "Quote falls outside verified PDF page spans; cited page cannot be verified."

    reg_entry = registry.get(document_id, {})
    cache_key = (
        document_id,
        str(reg_entry.get("source_hash") or ""),
        str(reg_entry.get("source_pdf_sha256") or ""),
        str(reg_entry.get("verified_page_map_sha256") or ""),
    )
    pdf_pages = _PAGE_TEXT_CACHE.get(cache_key, [])
    if actual_page < 1 or actual_page > len(pdf_pages):
        return False, "Original PDF page text is unavailable; cited page cannot be verified."
    if norm_quote not in normalize_statutory_text(pdf_pages[actual_page - 1]):
        return False, "Quote is not present on the mapped page of the authentic original PDF."

    if actual_page == cited_page:
        return True, f"Cited page {cited_page} independently confirmed in source."
    else:
        return False, (
            f"Page number mismatch: citation claims page {cited_page} but independent "
            f"verified PDF page mapping places quote on page {actual_page} in '{document_id}'."
        )


def verified_page_for_source_text(
    document_id: Optional[str], source_text: str, page_number: Any
) -> Optional[int]:
    """Return a page only when the source chunk itself occurs on that authentic PDF page."""
    if not document_id or isinstance(page_number, bool) or not isinstance(page_number, int) or page_number <= 0:
        return None
    page_index = _build_page_index(document_id)
    if not page_index:
        return None
    registry = get_verified_registry()
    entry = registry.get(document_id, {})
    source_path = _resolve_repo_path(str(entry.get("source_filepath") or ""))
    try:
        full_text = source_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return None
    candidate = re.sub(r"<!--.*?-->", " ", source_text or "", flags=re.S)
    candidate = re.sub(r"(?m)^\s*#{1,6}\s*", "", candidate)
    normalized_candidate = normalize_statutory_text(candidate)
    normalized_full = normalize_statutory_text(full_text)
    if not normalized_candidate or normalized_candidate not in normalized_full:
        return None
    offset_map = _normalized_offset_map(full_text)
    start = normalized_full.find(normalized_candidate)
    end = start + len(normalized_candidate) - 1
    if start < 0 or start >= len(offset_map) or end >= len(offset_map):
        return None
    raw_start, raw_end = offset_map[start], offset_map[end]
    mapped_page = next((page for begin, finish, page in page_index
                        if begin <= raw_start < finish and begin <= raw_end < finish), None)
    if mapped_page != page_number:
        return None
    cache_key = (
        document_id,
        str(entry.get("source_hash") or ""),
        str(entry.get("source_pdf_sha256") or ""),
        str(entry.get("verified_page_map_sha256") or ""),
    )
    pdf_pages = _PAGE_TEXT_CACHE.get(cache_key, [])
    if page_number > len(pdf_pages):
        return None
    if normalized_candidate not in normalize_statutory_text(pdf_pages[page_number - 1]):
        return None
    return page_number


def get_verified_registry() -> Dict[str, Dict[str, Any]]:
    """Load canonical document registry from data/regulatory_registry.json."""
    global _REGISTRY_DOCS
    if _REGISTRY_DOCS is None:
        reg_path = _resolve_repo_path("data/regulatory_registry.json")
        if reg_path.exists():
            try:
                data = json.loads(reg_path.read_text(encoding="utf-8-sig"))
                documents = data.get("documents", [])
                document_ids = [d.get("document_id") for d in documents]
                if (not documents or any(not item for item in document_ids)
                        or len(set(document_ids)) != len(document_ids)):
                    raise ValueError("Regulatory registry document IDs must be present and unique.")
                _REGISTRY_DOCS = {d["document_id"]: d for d in documents}
            except Exception as e:
                logger.error(f"Failed to load regulatory registry: {e}")
                _REGISTRY_DOCS = {}
        else:
            _REGISTRY_DOCS = {}
    return deepcopy(_REGISTRY_DOCS)


def _registry_is_authentic(registry: Dict[str, Dict[str, Any]]) -> bool:
    """Fail closed unless the registry and every registered source hash verify."""
    if not registry:
        return False
    try:
        # Callers receive a mutable cached mapping. Re-read the canonical file so
        # in-memory edits cannot borrow authenticity from a valid registry report.
        canonical_path = _resolve_repo_path("data/regulatory_registry.json")
        canonical_data = json.loads(canonical_path.read_text(encoding="utf-8-sig"))
        canonical_documents = canonical_data.get("documents", [])
        canonical_ids = [document.get("document_id") for document in canonical_documents]
        if (not canonical_ids or any(not item for item in canonical_ids)
                or len(set(canonical_ids)) != len(canonical_ids)):
            return False
        canonical = {document["document_id"]: document for document in canonical_documents}
        if registry != canonical:
            return False
        from src.ingestion.integrity import verify_regulatory_document_integrity
        report = verify_regulatory_document_integrity()
        urls_are_official = all(
            urlparse(str(entry.get("source_url", ""))).scheme == "https"
            and urlparse(str(entry.get("source_url", ""))).hostname in {"www.rbi.org.in", "rbi.org.in"}
            and entry.get("source_hash_algorithm") == "SHA-256"
            and entry.get("source_hash_scope") == "processed_markdown_snapshot"
            for entry in registry.values()
        )
        return urls_are_official and bool(report.get("all_valid")) and all(
            doc_id in report.get("details", {})
            and report["details"][doc_id].get("hash_valid")
            and report["details"][doc_id].get("metadata_valid")
            and report["details"][doc_id].get("source_authentic") is True
            for doc_id in registry
        )
    except Exception:
        logger.exception("Regulatory registry authenticity check failed")
        return False


def normalize_statutory_text(text: str) -> str:
    """Normalize whitespace, Markdown table pipes, and punctuation for robust comparison."""
    if not text:
        return ""
    # Replace markdown table pipes, dashes, asterisks with spaces
    cleaned = re.sub(r"[\|\*\_\#\:\-]+", " ", text)
    # Collapse multiple whitespaces and lowercase
    cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
    return cleaned


def _normalized_offset_map(text: str) -> List[int]:
    """Map normalized characters to raw offsets using the same cleanup rules."""
    offsets: List[int] = []
    previous_space = False
    for idx, char in enumerate(text):
        if char in "|*_#:-":
            continue
        if char.isspace():
            if offsets and not previous_space:
                offsets.append(idx)
            previous_space = True
            continue
        offsets.append(idx)
        previous_space = False
    return offsets


# Alias for backwards compatibility with tests and callers
normalize_text = normalize_statutory_text


# Hard limits for verbatim statutory quotations.
# Lower bound: too short to anchor a clause uniquely (< 10 words is a fragment).
# Upper bound: RBI circulars use compact normative sentences; > 25 words suggests
#              paraphrasing or stitching, not verbatim extraction.
_QUOTE_MIN_WORDS: int = 10
_QUOTE_MAX_WORDS: int = 25


def verify_citation_against_source(
    citation: CitationItem,
    source_documents: List[Dict[str, Any]],
    allow_historical: bool = False,
) -> Tuple[bool, CitationVerificationStatus, str]:
    """
    Strong, source-specific citation verification:

    1. Requires a non-empty document_id — citations without document identity are rejected.
    2. Enforces verbatim quote length: 10 – 25 words (fragments and paraphrases rejected).
    3. Validates document_id against the authoritative regulatory registry (must exist).
    4. Cross-checks circular_name against the registry title for year-based mismatches.
    5. Enforces document_id-matched source lookup; falls through to misattribution check.
    6. Verifies verbatim_quote is a continuous normalised substring in the cited document.
    7. Validates page provenance (rejects synthetic pages on unpaginated circulars).
    8. Independently verifies page number against source markdown (layer 2).
    9. Rejects repealed/superseded sources unless allow_historical=True.
    10. If the quote exists in no retrieved document, returns UNVERIFIED with an explicit
        "unverifiable source" message so callers can surface it to the user.
    """
    quote = citation.verbatim_quote.strip() if citation.verbatim_quote else ""
    words = quote.split()
    # A page claim remains null unless every source-identity and original-PDF
    # provenance check succeeds. Preserve the claim temporarily for verification.
    claimed_page = citation.page_number
    citation.page_number = None

    # Rule 1: document_id is mandatory — without it we cannot verify source identity.
    cited_doc_id = citation.document_id
    if not cited_doc_id or not cited_doc_id.strip():
        return (
            False,
            "UNVERIFIED",
            "Citation rejected: document_id is mandatory for source verification. "
            "Every citation must identify its source regulatory document.",
        )

    # Rule 2: Quote length guard.
    if len(words) < _QUOTE_MIN_WORDS:
        return (
            False,
            "UNVERIFIED",
            f"Quotation too short ({len(words)} words). "
            f"Minimum {_QUOTE_MIN_WORDS} words required to anchor a statutory clause.",
        )
    if len(words) > _QUOTE_MAX_WORDS:
        return (
            False,
            "UNVERIFIED",
            f"Quotation too long ({len(words)} words). "
            f"Maximum {_QUOTE_MAX_WORDS} words permitted; longer extracts suggest "
            "paraphrasing rather than verbatim reproduction.",
        )

    norm_quote = normalize_statutory_text(quote)
    registry = get_verified_registry()

    # Rule 3: document_id must exist in the official registry.
    if not _registry_is_authentic(registry):
        return False, "UNVERIFIED", "Regulatory registry or registered source authenticity could not be verified."
    if cited_doc_id not in registry:
        return (
            False,
            "UNVERIFIED",
            f"Unverifiable source: document_id '{cited_doc_id}' is not registered in "
            "the authoritative regulatory registry. Citation cannot be verified.",
        )

    # Rule 4: Circular title is mandatory and must exactly identify this
    # registry entry after punctuation/whitespace normalization.
    reg_entry = registry[cited_doc_id]
    expected_title = normalize_statutory_text(reg_entry.get("document_title", ""))
    cited_title = normalize_statutory_text(citation.circular_name or "")
    if not expected_title or not cited_title or cited_title != expected_title:
        return (
            False,
            "UNVERIFIED",
            f"Document identity mismatch: cited '{citation.circular_name}' but "
            f"document_id '{cited_doc_id}' is '{reg_entry.get('document_title')}'.",
        )

    # Rule 5: Classify source documents (strict document_id match required since it is mandatory).
    target_docs = []
    other_docs = []

    for doc in source_documents:
        doc_id_raw = (doc.get("document_id") or "").lower()
        # A missing document ID is never repaired by a title or clause-name guess.
        is_target = bool(doc_id_raw) and cited_doc_id.lower() == doc_id_raw

        if is_target:
            target_docs.append(doc)
        else:
            other_docs.append(doc)

    # Rule 6: Verify quote inside target documents.
    for doc in target_docs:
        registry_status = reg_entry.get("document_status")
        retrieved_status = doc.get("document_status")
        if registry_status not in {"ACTIVE", "AMENDED", "REPEALED", "SUPERSEDED"}:
            return False, "UNVERIFIED", f"Registered source status is missing or invalid for '{cited_doc_id}'."
        if retrieved_status != registry_status:
            return False, "UNVERIFIED", (
                f"Retrieved source status '{retrieved_status}' does not match the authoritative registry "
                f"status '{registry_status}' for '{cited_doc_id}'."
            )
        norm_source = normalize_statutory_text(doc.get("text", ""))
        if norm_quote in norm_source:
            doc_id = doc.get("document_id")
            raw_source_path = str(registry[doc_id].get("source_filepath") or "")
            registry_source = _resolve_repo_path(raw_source_path) if raw_source_path else Path()
            if not registry_source.is_file():
                return False, "SOURCE_UNAVAILABLE", f"Registered official source is unavailable for '{doc_id}'."
            try:
                if norm_quote not in normalize_statutory_text(registry_source.read_text(encoding="utf-8")):
                    return False, "UNVERIFIED", "Quotation is absent from the registered source document."
            except OSError as exc:
                return False, "SOURCE_UNAVAILABLE", f"Registered source cannot be read: {exc}"
            try:
                from src.ingestion.integrity import verify_official_source_quote
                official_quote_ok, official_quote_reason = verify_official_source_quote(registry[doc_id], quote)
            except Exception as exc:
                logger.exception("Official source quotation verification failed")
                return False, "UNVERIFIED", f"Official-source quotation verification failed: {exc}"
            if not official_quote_ok:
                return False, "UNVERIFIED", official_quote_reason
            doc_page = doc.get("page_number")
            cited_page = claimed_page

            # Rule 7: Page provenance — layer 1 (vector-store metadata)
            if cited_page is not None:
                if doc_page is None:
                    citation.page_number = None
                    return (
                        False,
                        "PARTIALLY_VERIFIED",
                        f"Quote found in {doc.get('section_clause')}, but source is an "
                        f"unpaginated official gazette (synthetic page {cited_page} invalid).",
                    )
                elif cited_page != doc_page:
                    citation.page_number = None
                    return (
                        False,
                        "PARTIALLY_VERIFIED",
                        f"Quote found in {doc.get('section_clause')}, but cited page "
                        f"{cited_page} differs from authentic source page {doc_page}.",
                    )

            # Rule 8: Independent page verification against original regulatory PDF/markdown.
            if cited_page is not None and doc_id:
                page_ok, page_reason = independent_page_verification(
                    verbatim_quote=quote,
                    document_id=doc_id,
                    cited_page=cited_page,
                )
                if not page_ok:
                    return False, "PARTIALLY_VERIFIED", page_reason
                citation.page_number = cited_page

            # Rule 9: Reject repealed/superseded sources.
            if registry_status in ["SUPERSEDED", "REPEALED"]:
                if allow_historical:
                    return (
                        True,
                        "VERIFIED",
                        f"Verbatim quote verified in historical regulation {doc_id} "
                        f"({doc.get('section_clause')}).",
                    )
                return (
                    False,
                    "OUTDATED_SOURCE",
                    f"Quote verified but originates from a repealed/superseded regulation ({doc_id}).",
                )

            return (
                True,
                "VERIFIED",
                f"Verbatim continuous quote verified in {doc.get('section_clause')} "
                f"of {doc.get('circular_name')}.",
            )

    # Misattribution check: quote exists in a document other than the one cited.
    for doc in other_docs:
        norm_source = normalize_statutory_text(doc.get("text", ""))
        if norm_quote in norm_source:
            return (
                False,
                "UNVERIFIED",
                f"Misattributed citation: Quote appears in '{doc.get('circular_name')}' "
                f"({doc.get('section_clause')}, ID: {doc.get('document_id')}), "
                f"not in cited '{citation.circular_name}' (ID: {cited_doc_id}).",
            )

    # Rule 10: Quote found nowhere in retrieved corpus — source is unverifiable.
    if not source_documents:
        return (
            False,
            "UNVERIFIED",
            f"Unverifiable source: no regulatory documents were retrieved for document_id "
            f"'{cited_doc_id}'. The cited source cannot be confirmed.",
        )
    return (
        False,
        "UNVERIFIED",
        f"Unverifiable source: quotation not found in any retrieved authoritative text for "
        f"document_id '{cited_doc_id}'. The cited passage may be fabricated or paraphrased.",
    )


def verify_citation_quote(verbatim_quote: str, graded_parents: List[Dict[str, Any]]) -> bool:
    """Legacy helper: verify continuous normalized substring in graded parent documents."""
    if not verbatim_quote or not graded_parents:
        return False

    words = verbatim_quote.split()
    if len(words) < 4:
        return False

    norm_quote = normalize_statutory_text(verbatim_quote)
    if not norm_quote:
        return False

    for parent in graded_parents:
        norm_parent = normalize_statutory_text(parent.get("text", ""))
        if not norm_parent:
            continue
        if norm_quote in norm_parent:
            return True
        match = SequenceMatcher(None, norm_quote, norm_parent).find_longest_match(
            0, len(norm_quote), 0, len(norm_parent)
        )
        if match.size / len(norm_quote) >= 0.90:
            return True

    return False

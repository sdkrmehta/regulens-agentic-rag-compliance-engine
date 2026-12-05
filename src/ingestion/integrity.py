"""Cryptographic Hash and Regulatory Document Metadata Authenticity Verifier.

Verifies SHA-256 source hashes, publication/effective dates, regulatory currency,
and metadata consistency across all registered RBI Master Directions.
"""

import hashlib
import html
from io import BytesIO
import json
import logging
import re
from datetime import date
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Any, List, Optional
from time import monotonic
from urllib.error import URLError
from urllib.request import Request, urlopen
from urllib.parse import urlparse

logger = logging.getLogger(__name__)
_OFFICIAL_SOURCE_TEXT: Dict[str, tuple[float, str]] = {}


def _project_path(value: str | Path) -> Path:
    """Resolve registry-relative paths from the repository, not process cwd."""
    path = Path(value)
    return path if path.is_absolute() else Path(__file__).resolve().parents[2] / path


def _is_official_rbi_url(url: str) -> bool:
    parsed = urlparse(url)
    return parsed.scheme == "https" and parsed.hostname in {"www.rbi.org.in", "rbi.org.in"}


def _fetch_official_resource(url: str, timeout: float, max_bytes: int) -> tuple[bool, bytes | str, str]:
    """Fetch an RBI resource over HTTPS and reject redirects away from RBI."""
    if not _is_official_rbi_url(url):
        return False, b"", "Source URL is not an HTTPS RBI publication."
    try:
        request = Request(url, headers={"User-Agent": "ReguLens regulatory-source-verifier/1.0"})
        with urlopen(request, timeout=timeout) as response:
            final_url = response.geturl()
            if not _is_official_rbi_url(final_url):
                return False, b"", "Official RBI resource redirected outside the RBI HTTPS domain."
            if response.status != 200:
                return False, b"", f"Official RBI source returned HTTP {response.status}."
            body = response.read(max_bytes + 1)
            if len(body) > max_bytes:
                return False, b"", "Official RBI source exceeded the verification size limit."
            return True, body, ""
    except (OSError, URLError, TimeoutError, ValueError) as exc:
        return False, b"", f"Official RBI source could not be verified online: {exc}"
    except Exception as exc:
        logger.exception("Unexpected failure fetching official RBI resource")
        return False, b"", f"Official RBI source verification failed: {exc}"


def _identity_matches_body(document: Dict[str, Any], body: str) -> tuple[bool, str]:
    """Recheck each document identity against the fetched page (never cache a pass by URL)."""
    normalized_body = re.sub(r"[^a-z0-9]+", "", body.lower())
    circular_number = str(document.get("circular_number") or "")
    identifier = re.search(r"RBI/(?:[A-Z]+/)?[0-9]{4}-[0-9]{2}/[0-9]+", circular_number, re.I)
    if not identifier:
        identifier = re.search(r"RBI/[A-Z]+/[0-9]{4}-[0-9]{2}/[0-9]+", circular_number, re.I)
    expected_id = re.sub(r"[^a-z0-9]+", "", identifier.group(0).lower()) if identifier else ""
    expected_title = re.sub(r"[^a-z0-9]+", "", str(document.get("document_title") or "").lower())
    if not expected_id or expected_id not in normalized_body:
        return False, "Official RBI page does not confirm the registered circular identifier."
    if not expected_title or expected_title not in normalized_body:
        return False, "Official RBI page does not confirm the registered document title."
    return True, "Official RBI publication identity and title confirmed online."


def verify_official_source_identity(document: Dict[str, Any], timeout: float = 8.0) -> tuple[bool, str]:
    """Fetch the canonical RBI publication and confirm its identifier/title.

    A processed-file hash protects a local snapshot against accidental changes;
    it does not prove that the snapshot came from RBI.  This independent online
    check requires the official RBI page itself to identify the registered
    circular and document title. If RBI cannot be reached, authenticity is
    unknown and callers must fail closed.
    """
    url = str(document.get("source_url") or "")
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname not in {"www.rbi.org.in", "rbi.org.in"}:
        return False, "Source URL is not an HTTPS RBI publication."

    cached_text = _OFFICIAL_SOURCE_TEXT.get(url)
    if cached_text and monotonic() - cached_text[0] < 900:
        return _identity_matches_body(document, cached_text[1])

    ok, raw, reason = _fetch_official_resource(url, timeout, 2 * 1024 * 1024)
    if not ok:
        return False, reason
    body = html.unescape(re.sub(r"(?is)<[^>]+>", " ", raw.decode("utf-8", errors="replace")))
    _OFFICIAL_SOURCE_TEXT[url] = (monotonic(), body)
    return _identity_matches_body(document, body)


def verify_official_source_quote(document: Dict[str, Any], quote: str, timeout: float = 8.0) -> tuple[bool, str]:
    """Require a citation quote to occur in the currently published RBI page."""
    identity_ok, identity_reason = verify_official_source_identity(document, timeout=timeout)
    if not identity_ok:
        return False, identity_reason
    url = str(document.get("source_url") or "")
    cached = _OFFICIAL_SOURCE_TEXT.get(url)
    if not cached or monotonic() - cached[0] >= 900:
        return False, "Official source text is unavailable for direct quotation verification."

    def normalize(value: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", html.unescape(value).lower())

    if normalize(quote) in normalize(cached[1]):
        return True, "Verbatim quotation confirmed on the current official RBI publication page."
    return False, "Quotation is absent from the current official RBI publication page."


def verify_official_source_content(document: Dict[str, Any], timeout: float = 8.0) -> tuple[bool, str]:
    """Check reviewed statutory anchors against both the RBI page and local snapshot.

    A matching title and circular number do not authenticate a processed file's
    contents. Each source therefore needs reviewed official_content_anchors.
    Indexing and citations fail closed if anchors are missing or differ.
    """
    identity_ok, identity_reason = verify_official_source_identity(document, timeout=timeout)
    if not identity_ok:
        return False, identity_reason
    anchors = document.get("official_content_anchors") or []
    source_path = document.get("source_filepath")
    if not anchors or not source_path:
        return False, "Official content anchors or local source filepath are missing."
    url = str(document.get("source_url") or "")
    cached = _OFFICIAL_SOURCE_TEXT.get(url)
    if not cached or monotonic() - cached[0] >= 900:
        return False, "Official source text is unavailable for content verification."
    try:
        local_text = _project_path(source_path).read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        return False, f"Local regulatory source could not be read: {exc}"

    def normalize(value: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", html.unescape(value).lower())

    official = normalize(cached[1])
    local = normalize(local_text)
    for anchor in anchors:
        anchor_norm = normalize(str(anchor))
        if not anchor_norm or anchor_norm not in official:
            return False, "A registered content anchor is absent from the official RBI publication."
        if anchor_norm not in local:
            return False, f"A verified RBI content anchor is absent from local snapshot {source_path}."
    return True, "Reviewed regulatory content anchors match the official RBI page and local snapshot."


def verify_official_metadata(
    document: Dict[str, Any], documents_by_id: Dict[str, Dict[str, Any]], timeout: float = 8.0
) -> tuple[bool, str]:
    """Verify registered publication/amendment/supersession dates against RBI text.

    Effective dates currently equal the official publication dates in this corpus.
    If a document has a distinct commencement date, it needs an explicit reviewed
    source anchor instead of inheriting that assumption.
    """
    identity_ok, reason = verify_official_source_identity(document, timeout=timeout)
    if not identity_ok:
        return False, reason
    url = str(document.get("source_url") or "")
    cached = _OFFICIAL_SOURCE_TEXT.get(url)
    if not cached or monotonic() - cached[0] >= 900:
        return False, "Official source text is unavailable for metadata verification."
    body = re.sub(r"\s+", " ", html.unescape(cached[1])).lower()

    def has_date(value: Any) -> bool:
        try:
            parsed = date.fromisoformat(str(value))
        except (TypeError, ValueError):
            return False
        month = parsed.strftime("%B").lower()
        day = str(parsed.day)
        return bool(re.search(rf"\b{month}\s+0?{day},\s*{parsed.year}\b", body))

    publication = document.get("publication_date")
    if not has_date(publication):
        return False, "Registered publication date is absent from the official RBI publication."
    if document.get("effective_date") != publication:
        return False, "Distinct effective dates require an explicit reviewed official-source anchor."

    amendment = document.get("amendment_date")
    if amendment is not None:
        try:
            parsed_amendment = date.fromisoformat(str(amendment))
        except (TypeError, ValueError):
            return False, "Registered amendment date is not a valid ISO date."
        amendment_phrase = (
            rf"updated\s+as\s+on\s+{parsed_amendment.strftime('%B').lower()}\s+"
            rf"0?{parsed_amendment.day},\s*{parsed_amendment.year}"
        )
        if not has_date(amendment) or not re.search(amendment_phrase, body):
            return False, "Registered amendment date is not confirmed by the official RBI update text."

    superseded_date = document.get("superseded_date")
    if superseded_date is not None:
        try:
            parsed_superseded_date = date.fromisoformat(str(superseded_date))
        except (TypeError, ValueError):
            return False, "Registered supersession date is not a valid ISO date."
        successor_id = document.get("superseded_by_document_id")
        successor = documents_by_id.get(successor_id or "")
        if not successor or successor.get("publication_date") != superseded_date:
            return False, "Supersession date lacks a registered successor published on that date."
        successor_ok, successor_reason = verify_official_source_identity(successor, timeout=timeout)
        if not successor_ok:
            return False, successor_reason
        successor_cache = _OFFICIAL_SOURCE_TEXT.get(str(successor.get("source_url") or ""))
        circular = str(document.get("circular_number") or "")
        circular_match = re.search(r"RBI/(?:[A-Z]+/)?[0-9]{4}-[0-9]{2}/[0-9]+", circular, re.I)
        if not successor_cache or not circular_match:
            return False, "Superseding official source or prior circular identifier is unavailable."
        norm = lambda value: re.sub(r"[^a-z0-9]+", "", value.lower())
        if norm(circular_match.group(0)) not in norm(successor_cache[1]):
            return False, "Successor RBI publication does not identify the repealed circular."
        try:
            successor_publication = date.fromisoformat(str(successor.get("publication_date")))
        except (TypeError, ValueError):
            return False, "Successor publication date is not a valid ISO date."
        if parsed_superseded_date != successor_publication:
            return False, "Supersession date does not equal the successor publication date."
        successor_date = (
            rf"\b{successor_publication.strftime('%B').lower()}\s+0?{successor_publication.day},\s*"
            rf"{successor_publication.year}\b"
        )
        if not re.search(successor_date, re.sub(r"\s+", " ", html.unescape(successor_cache[1])).lower()):
            return False, "Successor publication date is not present in the official RBI publication."
    return True, "Publication, amendment, effective and supersession metadata verified against official RBI publications."


def compute_file_sha256(filepath: str) -> str:
    """Calculate the cryptographic SHA-256 hash of a file on disk."""
    p = _project_path(filepath)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {filepath}")
    hasher = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def _extract_pdf_page_texts(pdf_bytes: bytes) -> List[str]:
    """Extract text from each page of the PDF bytes using the pinned pypdf API."""
    from pypdf import PdfReader

    reader = PdfReader(BytesIO(pdf_bytes), strict=True)
    if not reader.pages:
        raise ValueError("PDF contains no pages")
    return [(page.extract_text() or "") for page in reader.pages]


def _normalized_pdf_page_hash(text: str) -> str:
    normalized = re.sub(r"\s+", " ", re.sub(r"[|*_#:-]+", " ", text)).strip().lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def verify_pdf_page_provenance(document: Dict[str, Any]) -> tuple[bool, Dict[str, Any]]:
    """Validate page mappings against the exact official PDF and extracted page text.

    A page marker alone is never sufficient. The registry must name the original
    PDF, its SHA-256, the page-map sidecar and its SHA-256. Each mapped span must
    also carry the hash of extracted text for the cited original PDF page; this
    prevents a locally re-hashed sidecar from assigning arbitrary page numbers.
    """
    if document.get("page_provenance_verified") is not True:
        return False, {}
    pdf_path = document.get("source_pdf_filepath")
    pdf_url = urlparse(str(document.get("source_pdf_url") or ""))
    map_path = document.get("verified_page_map_filepath")
    pdf_hash = document.get("source_pdf_sha256")
    map_hash = document.get("verified_page_map_sha256")
    markdown_path = document.get("source_filepath")
    if not all((pdf_path, map_path, pdf_hash, map_hash, markdown_path)):
        return False, {}
    if pdf_url.scheme != "https" or pdf_url.hostname not in {"www.rbi.org.in", "rbi.org.in"}:
        return False, {}
    try:
        local_pdf = _project_path(pdf_path).read_bytes()
        if not local_pdf.startswith(b"%PDF-"):
            return False, {}
        if hashlib.sha256(local_pdf).hexdigest() != pdf_hash or compute_file_sha256(map_path) != map_hash:
            return False, {}
        # A locally consistent PDF/hash pair is not evidence of RBI provenance.
        # Fetch the registered RBI PDF over HTTPS and require byte-for-byte identity
        # before accepting any page map derived from the local file.
        official_ok, official_pdf, _reason = _fetch_official_resource(
            str(document.get("source_pdf_url") or ""), timeout=8.0, max_bytes=100 * 1024 * 1024
        )
        if not official_ok or not isinstance(official_pdf, bytes):
            return False, {}
        if not official_pdf.startswith(b"%PDF-") or hashlib.sha256(official_pdf).hexdigest() != pdf_hash:
            return False, {}
        if official_pdf != local_pdf:
            return False, {}
        pdf_page_texts = _extract_pdf_page_texts(official_pdf)
        pdf_identity_ok, _pdf_identity_reason = _identity_matches_body(
            document, " ".join(pdf_page_texts)
        )
        if not pdf_identity_ok:
            return False, {}
        markdown_path = _project_path(markdown_path)
        map_path = _project_path(map_path)
        if compute_file_sha256(str(markdown_path)) != document.get("source_hash"):
            return False, {}
        markdown_text = markdown_path.read_text(encoding="utf-8")
        page_map = json.loads(map_path.read_text(encoding="utf-8"))
        if page_map.get("source_pdf_sha256") != pdf_hash:
            return False, {}
        if page_map.get("source_markdown_sha256") != document.get("source_hash"):
            return False, {}
        spans = page_map.get("page_spans", [])
        if not isinstance(spans, list) or not spans:
            return False, {}
        previous_end = -1
        for span in spans:
            if not isinstance(span, dict):
                return False, {}
            start, end, page = span.get("start"), span.get("end"), span.get("page")
            page_text_hash = span.get("pdf_page_text_sha256")
            if (
                isinstance(start, bool) or not isinstance(start, int)
                or isinstance(end, bool) or not isinstance(end, int)
                or isinstance(page, bool) or not isinstance(page, int)
                or start < 0 or start < previous_end or end <= start
                or end > len(markdown_text)
                or page < 1 or page > len(pdf_page_texts)
                or not isinstance(page_text_hash, str)
                or not re.fullmatch(r"[0-9a-f]{64}", page_text_hash)
                or page_text_hash != _normalized_pdf_page_hash(pdf_page_texts[page - 1])
            ):
                return False, {}
            previous_end = end
        # Ephemeral extracted source text is returned to the citation verifier;
        # it is never persisted in registry metadata or the sidecar.
        page_map["_verified_pdf_page_texts"] = pdf_page_texts
        return True, page_map
    except (OSError, ValueError, TypeError, KeyError, AttributeError, ImportError):
        return False, {}
    except Exception as exc:
        logger.warning("Original-PDF page provenance could not be validated: %s", exc)
        return False, {}


def verify_regulatory_document_integrity(
    registry_path: str = "data/regulatory_registry.json"
) -> Dict[str, Any]:
    """
    Verify complete regulatory data integrity:
    1. Validates that every registered document exists on disk.
    2. Verifies that the SHA-256 hash matches the authoritative source hash.
    3. Validates mandatory metadata: dates (YYYY-MM-DD), regulator, status, version.
    4. Confirms consistency between publication_date, effective_date, and document_status.
    """
    path = _project_path(registry_path)
    if not path.exists():
        return {
            "all_valid": False,
            "error": f"Registry file not found at {registry_path}",
            "verified_count": 0,
            "details": {}
        }

    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "all_valid": False,
            "error": f"Regulatory registry could not be read: {exc}",
            "verified_count": 0,
            "total_documents": 0,
            "details": {},
        }

    documents = data.get("documents") if isinstance(data, dict) else None
    if not isinstance(documents, list) or not documents:
        return {
            "all_valid": False,
            "error": "Regulatory registry must contain a non-empty documents list.",
            "verified_count": 0,
            "total_documents": 0,
            "details": {},
        }
    if any(not isinstance(doc, dict) for doc in documents):
        return {
            "all_valid": False,
            "error": "Every regulatory registry document must be an object.",
            "verified_count": 0,
            "total_documents": len(documents),
            "details": {},
        }

    document_ids = [doc.get("document_id") for doc in documents]
    if any(not isinstance(doc_id, str) or not doc_id.strip() for doc_id in document_ids) or len(set(document_ids)) != len(document_ids):
        return {
            "all_valid": False,
            "error": "Regulatory registry document IDs must be non-empty and unique.",
            "verified_count": 0,
            "total_documents": len(documents),
            "details": {},
        }

    documents_by_id = {doc.get("document_id"): doc for doc in documents if doc.get("document_id")}
    details: Dict[str, Any] = {}
    all_valid = True
    with ThreadPoolExecutor(max_workers=min(8, max(1, len(documents)))) as executor:
        source_checks = {
            doc.get("document_id"): executor.submit(verify_official_source_identity, doc, 2.0)
            for doc in documents
        }

    for doc in documents:
        doc_id = doc.get("document_id", "UNKNOWN")
        source_path = doc.get("source_filepath")
        expected_hash = doc.get("source_hash")
        regulator = doc.get("regulator")
        pub_date = doc.get("publication_date")
        eff_date = doc.get("effective_date")
        status = doc.get("document_status")
        version = doc.get("version")

        doc_report = {
            "file_exists": False,
            "hash_valid": False,
            "metadata_valid": False,
            "actual_hash": None,
            "expected_hash": expected_hash,
            "errors": [],
            "source_authentic": False,
            "source_authenticity_reason": "Not checked.",
            "source_content_valid": False,
            "source_content_reason": "Not checked.",
            "official_metadata_valid": False,
            "official_metadata_reason": "Not checked."
        }

        source_ok, source_reason = source_checks[doc_id].result()
        doc_report["source_authentic"] = source_ok
        doc_report["source_authenticity_reason"] = source_reason
        if not source_ok:
            doc_report["errors"].append(source_reason)
            all_valid = False

        content_ok, content_reason = verify_official_source_content(doc, timeout=2.0)
        doc_report["source_content_valid"] = content_ok
        doc_report["source_content_reason"] = content_reason
        if not content_ok:
            doc_report["errors"].append(content_reason)
            all_valid = False

        official_metadata_ok, official_metadata_reason = verify_official_metadata(
            doc, documents_by_id, timeout=2.0
        )
        doc_report["official_metadata_valid"] = official_metadata_ok
        doc_report["official_metadata_reason"] = official_metadata_reason
        if not official_metadata_ok:
            doc_report["errors"].append(official_metadata_reason)
            all_valid = False

        # Check file and hash
        resolved_source_path = _project_path(source_path) if source_path else None
        if resolved_source_path and resolved_source_path.exists():
            doc_report["file_exists"] = True
            try:
                actual_hash = compute_file_sha256(str(resolved_source_path))
                doc_report["actual_hash"] = actual_hash
                if actual_hash == expected_hash:
                    doc_report["hash_valid"] = True
                else:
                    doc_report["errors"].append(
                        f"Hash mismatch: actual {actual_hash} != expected {expected_hash}"
                    )
                    all_valid = False
            except Exception as e:
                doc_report["errors"].append(f"Failed to hash {source_path}: {e}")
                all_valid = False
        else:
            doc_report["errors"].append(f"Source file {source_path} does not exist")
            all_valid = False

        # Check metadata completeness
        metadata_ok = True
        if not regulator or regulator != "Reserve Bank of India":
            doc_report["errors"].append(f"Invalid regulator: '{regulator}' (expected 'Reserve Bank of India')")
            metadata_ok = False
        try:
            date.fromisoformat(str(pub_date))
            publication_date_valid = True
        except ValueError:
            publication_date_valid = False
        if not publication_date_valid:
            doc_report["errors"].append(f"Invalid publication_date format: '{pub_date}'")
            metadata_ok = False
        try:
            date.fromisoformat(str(eff_date))
            effective_date_valid = True
        except ValueError:
            effective_date_valid = False
        if not effective_date_valid:
            doc_report["errors"].append(f"Invalid effective_date format: '{eff_date}'")
            metadata_ok = False
        amendment_date = doc.get("amendment_date")
        if amendment_date is not None:
            try:
                date.fromisoformat(str(amendment_date))
            except ValueError:
                doc_report["errors"].append(f"Invalid amendment_date format: '{amendment_date}'")
                metadata_ok = False
        if status not in ["ACTIVE", "REPEALED", "SUPERSEDED", "AMENDED"]:
            doc_report["errors"].append(f"Invalid document_status: '{status}'")
            metadata_ok = False
        if not version:
            doc_report["errors"].append("Missing version string")
            metadata_ok = False
        if doc.get("source_hash_algorithm") != "SHA-256" or doc.get("source_hash_scope") != "processed_markdown_snapshot":
            doc_report["errors"].append("Source hash algorithm/scope is missing or unsupported.")
            metadata_ok = False

        if not official_metadata_ok:
            metadata_ok = False

        doc_report["metadata_valid"] = metadata_ok
        if not metadata_ok:
            all_valid = False

        details[doc_id] = doc_report

    return {
        "all_valid": all_valid,
        "verified_count": len([
            d for d in details.values()
            if d["hash_valid"] and d["metadata_valid"] and d["source_authentic"]
            and d["source_content_valid"] and d["official_metadata_valid"]
        ]),
        "total_documents": len(documents),
        "details": details
    }


def require_verified_regulatory_sources(
    registry_path: str = "data/regulatory_registry.json",
) -> Dict[str, Any]:
    """Enforce fail-closed verification of every registered regulatory source before indexing."""
    integrity = verify_regulatory_document_integrity() if registry_path == "data/regulatory_registry.json" else verify_regulatory_document_integrity(registry_path)
    if not integrity.get("all_valid"):
        failures = [
            f"{doc_id}: {'; '.join(details.get('errors', []))}"
            for doc_id, details in integrity.get("details", {}).items()
            if not (
                details.get("hash_valid")
                and details.get("metadata_valid")
                and details.get("source_authentic")
                and details.get("source_content_valid")
            )
        ]
        detail_msg = " | ".join(failures) if failures else str(integrity.get("error", "Unknown integrity failure."))
        raise RuntimeError(f"Refusing to index unverified regulatory sources. {detail_msg}")
    return integrity


def verify_local_snapshot_hashes(
    registry_path: str = "data/regulatory_registry.json",
) -> Dict[str, str]:
    """Verify local processed Markdown snapshots match SHA-256 hashes in regulatory_registry.json."""
    path = _project_path(registry_path)
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    verified: Dict[str, str] = {}
    for doc in data.get("documents", []):
        doc_id = doc.get("document_id", "UNKNOWN")
        source_path = doc.get("source_filepath")
        expected_hash = doc.get("source_hash")
        if not source_path or not expected_hash:
            raise RuntimeError(f"Missing source_filepath or source_hash for {doc_id}")
        actual_hash = compute_file_sha256(source_path)
        if actual_hash != expected_hash:
            raise RuntimeError(
                f"Local snapshot hash mismatch for {doc_id} ({source_path}): "
                f"actual {actual_hash} != expected {expected_hash}"
            )
        verified[doc_id] = actual_hash
    return verified

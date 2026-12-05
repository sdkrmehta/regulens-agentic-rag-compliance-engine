"""Regression coverage for source registry and original-PDF page provenance."""

import hashlib
import json
from pathlib import Path

import pytest

import src.agent.verifier as verifier
import src.ingestion.integrity as integrity


QUOTE = "The borrower shall receive the explicit exit option without any penalty during the initial cooling off period."


def _fixture_document(tmp_path, page_number=2):
    pdf_bytes = b"%PDF-1.7 deterministic provenance fixture"
    pdf_path = tmp_path / "official.pdf"
    pdf_path.write_bytes(pdf_bytes)
    markdown = f"Preamble. {QUOTE} Closing text."
    markdown_path = tmp_path / "source.md"
    markdown_path.write_text(markdown, encoding="utf-8")
    pdf_page_texts = [
        "Reserve Bank of India (Digital Lending) Directions, 2025 RBI/2025-26/36. Page one.",
        f"{QUOTE} Other page two text.",
    ]
    page_map_path = tmp_path / "page-map.json"
    page_map = {
        "source_pdf_sha256": hashlib.sha256(pdf_bytes).hexdigest(),
        "source_markdown_sha256": integrity.compute_file_sha256(str(markdown_path)),
        "page_spans": [{
            "start": 0,
            "end": len(markdown),
            "page": page_number,
            "pdf_page_text_sha256": integrity._normalized_pdf_page_hash(pdf_page_texts[page_number - 1]),
        }],
    }
    page_map_path.write_text(json.dumps(page_map), encoding="utf-8")
    document = {
        "document_id": "RBI_FIXTURE",
        "document_title": "Reserve Bank of India (Digital Lending) Directions, 2025",
        "circular_number": "RBI/2025-26/36",
        "page_provenance_verified": True,
        "source_pdf_filepath": str(pdf_path),
        "source_pdf_url": "https://www.rbi.org.in/fixture.pdf",
        "source_pdf_sha256": hashlib.sha256(pdf_bytes).hexdigest(),
        "verified_page_map_filepath": str(page_map_path),
        "verified_page_map_sha256": integrity.compute_file_sha256(str(page_map_path)),
        "source_filepath": str(markdown_path),
        "source_hash": integrity.compute_file_sha256(str(markdown_path)),
    }
    return document, pdf_bytes, pdf_page_texts


def _mock_pdf_source(monkeypatch, pdf_bytes, page_texts):
    monkeypatch.setattr(
        integrity,
        "_fetch_official_resource",
        lambda *_args, **_kwargs: (True, pdf_bytes, ""),
    )
    monkeypatch.setattr(integrity, "_extract_pdf_page_texts", lambda _bytes: page_texts)


def test_page_map_is_bound_to_genuine_pdf_page_text_hash(tmp_path, monkeypatch):
    document, pdf_bytes, page_texts = _fixture_document(tmp_path)
    _mock_pdf_source(monkeypatch, pdf_bytes, page_texts)

    valid, page_map = integrity.verify_pdf_page_provenance(document)
    assert valid
    assert page_map["page_spans"][0]["page"] == 2
    assert page_map["_verified_pdf_page_texts"] == page_texts

    wrong_document = {**document, "document_title": "Unrelated RBI Direction"}
    assert integrity.verify_pdf_page_provenance(wrong_document) == (False, {})

    page_map_path = tmp_path / "page-map.json"
    forged = json.loads(page_map_path.read_text(encoding="utf-8"))
    forged["page_spans"][0]["pdf_page_text_sha256"] = "0" * 64
    page_map_path.write_text(json.dumps(forged), encoding="utf-8")
    document["verified_page_map_sha256"] = integrity.compute_file_sha256(str(page_map_path))
    assert integrity.verify_pdf_page_provenance(document) == (False, {})


def test_independent_page_verification_checks_quote_on_original_pdf_page(tmp_path, monkeypatch):
    document, pdf_bytes, page_texts = _fixture_document(tmp_path, page_number=1)
    # Create an internally valid sidecar which maps the quote's Markdown span to
    # page 1. Its page hash is genuine, but the quote exists only on PDF page 2.
    _mock_pdf_source(monkeypatch, pdf_bytes, page_texts)
    monkeypatch.setattr(verifier, "get_verified_registry", lambda: {"RBI_FIXTURE": document})
    verifier._PAGE_INDEX_CACHE.clear()
    verifier._PAGE_TEXT_CACHE.clear()

    ok, reason = verifier.independent_page_verification(QUOTE, "RBI_FIXTURE", 1)
    assert not ok
    assert "not present on the mapped page" in reason.lower()


def test_independent_page_verification_accepts_matching_original_pdf_page(tmp_path, monkeypatch):
    document, pdf_bytes, page_texts = _fixture_document(tmp_path, page_number=2)
    _mock_pdf_source(monkeypatch, pdf_bytes, page_texts)
    monkeypatch.setattr(verifier, "get_verified_registry", lambda: {"RBI_FIXTURE": document})
    verifier._PAGE_INDEX_CACHE.clear()
    verifier._PAGE_TEXT_CACHE.clear()

    ok, reason = verifier.independent_page_verification(QUOTE, "RBI_FIXTURE", 2)
    assert ok
    assert "independently confirmed" in reason.lower()
    assert verifier.verified_page_for_source_text("RBI_FIXTURE", QUOTE, 2) == 2
    assert verifier.verified_page_for_source_text("RBI_FIXTURE", QUOTE, 1) is None


def test_unmapped_or_unmatched_source_chunk_keeps_page_null(tmp_path, monkeypatch):
    document, pdf_bytes, page_texts = _fixture_document(tmp_path, page_number=2)
    _mock_pdf_source(monkeypatch, pdf_bytes, page_texts)
    monkeypatch.setattr(verifier, "get_verified_registry", lambda: {"RBI_FIXTURE": document})
    verifier._PAGE_INDEX_CACHE.clear()
    verifier._PAGE_TEXT_CACHE.clear()

    assert verifier.verified_page_for_source_text("RBI_FIXTURE", "Fabricated source text.", 2) is None


def test_authenticity_rejects_mutated_in_memory_registry_before_integrity_report(monkeypatch):
    canonical = json.loads((Path(__file__).resolve().parents[1] / "data" / "regulatory_registry.json").read_text(encoding="utf-8"))
    registry = {item["document_id"]: item for item in canonical["documents"]}
    registry["RBI_DL_2025"]["document_title"] = "Forged title"
    monkeypatch.setattr(
        "src.ingestion.integrity.verify_regulatory_document_integrity",
        lambda: (_ for _ in ()).throw(AssertionError("mutated registry reached integrity report")),
    )

    assert not verifier._registry_is_authentic(registry)


def test_citation_uses_registry_status_and_rejects_retrieved_status_forgery(monkeypatch, tmp_path):
    from src.schemas import CitationItem

    source_path = tmp_path / "historical-source.md"
    source_path.write_text(QUOTE, encoding="utf-8")
    registry = {
        "RBI_FIXTURE": {
            "document_title": "Reserve Bank of India (Digital Lending) Directions, 2025",
            "document_status": "REPEALED",
            "source_filepath": str(source_path),
        }
    }
    monkeypatch.setattr(verifier, "get_verified_registry", lambda: registry)
    monkeypatch.setattr(verifier, "_registry_is_authentic", lambda _registry: True)
    monkeypatch.setattr(
        "src.ingestion.integrity.verify_official_source_quote",
        lambda *_args, **_kwargs: (True, "verified fixture quote"),
    )
    citation = CitationItem(
        circular_name=registry["RBI_FIXTURE"]["document_title"],
        section_clause="Direction 10(i)",
        page_number=None,
        verbatim_quote=QUOTE,
        document_id="RBI_FIXTURE",
    )
    source = {
        "document_id": "RBI_FIXTURE", "text": QUOTE,
        "document_status": "ACTIVE", "page_number": None,
    }

    ok, status, _ = verifier.verify_citation_against_source(citation, [source], allow_historical=True)
    assert not ok and status == "UNVERIFIED"
    source["document_status"] = "REPEALED"
    ok, status, _ = verifier.verify_citation_against_source(citation, [source], allow_historical=False)
    assert not ok and status == "OUTDATED_SOURCE"
    ok, status, _ = verifier.verify_citation_against_source(citation, [source], allow_historical=True)
    assert ok and status == "VERIFIED"


@pytest.mark.parametrize("contents", ["{", json.dumps({"documents": [{"document_id": "DUP"}, {"document_id": "DUP"}]})])
def test_document_integrity_report_fails_closed_for_corrupt_or_duplicate_registry(tmp_path, contents):
    registry_path = tmp_path / "registry.json"
    registry_path.write_text(contents, encoding="utf-8")
    report = integrity.verify_regulatory_document_integrity(str(registry_path))
    assert not report["all_valid"]
    assert report["verified_count"] == 0

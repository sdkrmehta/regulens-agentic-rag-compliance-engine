"""Deterministic regression tests for registry-backed compliance rules."""

import json
import hashlib
from pathlib import Path

import pytest

from src.agent.registry import RegulatoryObligationRegistry, _number_value, extract_percentages


@pytest.fixture
def registry():
    return RegulatoryObligationRegistry("data/regulatory_obligations.json")


def test_word_number_percentages_are_parsed_without_conversion_error():
    assert _number_value("five") == 5.0
    assert extract_percentages("DLG is five percent") == [5.0]
    assert extract_percentages("DLG is 5.25 per cent") == [5.25]


@pytest.mark.parametrize("tenor", ["7-day", "30-day", "12-month"])
def test_one_day_cooling_off_meets_2025_minimum_for_any_tenor(registry, tenor):
    text = f"For a {tenor} loan, the cooling-off period shall be one day."
    assert registry.evaluate_clause(text) is None


def test_cooling_off_below_one_day_still_fails(registry):
    result = registry.evaluate_clause("The cooling-off period is 12 hours.")
    assert result and result["obligation_id"] == "OBL_DL_002"
    assert result["status"] == "FAIL"


@pytest.mark.parametrize("text", [
    "The cooling-off period is one day. No penalty shall be charged.",
    "The cooling-off period is one day. A foreclosure fee is not charged.",
])
def test_negated_exit_penalty_is_not_a_violation(registry, text):
    assert registry.evaluate_clause(text) is None


def test_active_penalty_is_not_excused_by_allowed_processing_fee(registry):
    text = (
        "The cooling-off period is one day. A 2% foreclosure fee applies; "
        "a reasonable one-time processing fee is disclosed upfront."
    )
    result = registry.evaluate_clause(text)
    assert result and result["obligation_id"] == "OBL_DL_003"


def test_processing_fee_requires_one_time_reasonable_upfront_disclosure(registry):
    assert registry.evaluate_clause(
        "The cooling-off period is one day. A reasonable one-time processing fee is disclosed upfront in the KFS."
    ) is None
    result = registry.evaluate_clause("The cooling-off period is one day. A processing fee will be charged.")
    assert result and result["obligation_id"] == "OBL_DL_003"


def test_contradictory_contact_permission_is_not_masked_by_a_negation(registry):
    text = "The DLA shall not access contacts, but may access the contact list for scoring."
    result = registry.evaluate_clause(text)
    assert result and result["obligation_id"] == "OBL_DL_001"


def test_dlg_5_percent_of_correct_denominator_passes_even_with_higher_apr(registry):
    text = (
        "DLG cover is limited to 5% of the total amount disbursed out of that loan portfolio; "
        "the APR is 18%."
    )
    assert registry.evaluate_clause(text) is None


@pytest.mark.parametrize("text", [
    "DLG cover is 5.1% of the total amount disbursed out of that loan portfolio.",
    "DLG cover is 5% of the outstanding balance.",
])
def test_dlg_cap_and_denominator_boundaries_fail(registry, text):
    result = registry.evaluate_clause(text)
    assert result and result["obligation_id"] == "OBL_DL_006"


def test_penalty_rule_dispatch_is_registry_type_driven(registry):
    penalty = registry.get_obligation("OBL_DL_003")
    assert penalty["rule_type"] == "PENALTY_PROHIBITION"
    assert "OBL_DL_003" not in __import__("inspect").getsource(registry._evaluate_clause_segment)


def test_registry_rejects_duplicate_ids_and_does_not_silently_disable(tmp_path):
    path = tmp_path / "obligations.json"
    path.write_text(json.dumps({"obligations": [{"obligation_id": "X"}, {"obligation_id": "X"}]}))
    with pytest.raises(ValueError, match="present and unique"):
        RegulatoryObligationRegistry(str(path))


def test_2025_processed_source_is_a_verified_summary_with_correct_rbi_rules():
    registry = json.loads(Path("data/regulatory_registry.json").read_text(encoding="utf-8"))
    source = next(doc for doc in registry["documents"] if doc["document_id"] == "RBI_DL_2025")
    markdown_path = Path(source["source_filepath"])
    markdown = markdown_path.read_text(encoding="utf-8").lower()

    # Hash verifies the checked-in snapshot; the independent official-source
    # comparison is documented in registry notes and in the summary itself.
    assert hashlib.sha256(markdown_path.read_bytes()).hexdigest() == source["source_hash"]
    assert "reviewed summary" in markdown
    assert "not a full-text transcription" in markdown
    assert "subject to the period so determined not being less than one day" in markdown
    assert "total amount disbursed out of that loan portfolio at any given time" in markdown
    assert "effective november 1, 2025" in markdown
    assert "effective june 15, 2025" in markdown
    assert "tenor of 7 days or more" not in markdown
    assert "total outstanding loan portfolio" not in markdown


def test_registered_source_snapshots_match_hashes_anchors_and_amendment_metadata():
    registry = json.loads(Path("data/regulatory_registry.json").read_text(encoding="utf-8"))
    for document in registry["documents"]:
        source_path = Path(document["source_filepath"])
        raw = source_path.read_bytes()
        markdown = raw.decode("utf-8").lower()
        assert hashlib.sha256(raw).hexdigest() == document["source_hash"]
        for anchor in document["official_content_anchors"]:
            assert anchor.lower() in markdown, (document["document_id"], anchor)

        if document["document_id"] == "RBI_KYC_2016":
            metadata_line = next(line for line in raw.decode("utf-8").splitlines() if "DOCUMENT_METADATA:" in line)
            metadata_json = metadata_line.partition("DOCUMENT_METADATA:")[2].removesuffix(" -->").strip()
            metadata = json.loads(metadata_json)
            assert metadata["amended_date"] == document["amendment_date"] == "2025-08-14"

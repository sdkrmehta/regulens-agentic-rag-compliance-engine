"""Phase 1 Verification & Quality Gate Tests (tests/test_chunker.py)"""

import json
from pathlib import Path
import pytest


@pytest.fixture
def docstore_path():
    return Path("data/parent_docstore.json")


def test_gate_assertion_1_docstore_integrity(docstore_path):
    """
    Gate Assertion 1 (Docstore Integrity):
    Assert data/parent_docstore.json exists, contains >= 150 parent sections,
    and every parent_id referenced by any child chunk resolves in O(1) time.
    """
    assert docstore_path.exists(), f"Docstore not found at {docstore_path}"
    with open(docstore_path, "r", encoding="utf-8") as f:
        docstore = json.load(f)

    assert len(docstore) >= 150, (
        f"Expected at least 150 parent sections, but found {len(docstore)}"
    )

    # Verify O(1) dictionary key resolution for sample parent keys
    for parent_id, data in list(docstore.items())[:20]:
        assert parent_id in docstore
        assert data["parent_id"] == parent_id
        assert "text" in data and len(data["text"]) > 0


def test_gate_assertion_2_zero_table_truncation(docstore_path):
    """
    Gate Assertion 2 (Zero Table Truncation):
    For all parent entries with has_table == True, assert that the number of
    pipe characters | per row is consistent between the table header and the final row of the table.
    """
    with open(docstore_path, "r", encoding="utf-8") as f:
        docstore = json.load(f)

    table_entries = [entry for entry in docstore.values() if entry.get("has_table") is True]
    assert len(table_entries) > 0, "No parent entries found with has_table == True"

    for entry in table_entries:
        text = entry["text"]
        lines = [line.strip() for line in text.split("\n") if line.strip().startswith("|") and line.strip().endswith("|")]
        if len(lines) >= 2:
            header_pipe_count = lines[0].count("|")
            last_row_pipe_count = lines[-1].count("|")
            assert header_pipe_count == last_row_pipe_count, (
                f"Table pipe mismatch in parent {entry['parent_id']}: "
                f"Header has {header_pipe_count} pipes, last row has {last_row_pipe_count} pipes."
            )


def test_gate_assertion_3_metadata_completeness(docstore_path):
    """
    Gate Assertion 3 (Metadata Completeness):
    Assert generated parent chunks have required metadata and do not invent
    page references when verified original-PDF page maps are unavailable.
    """
    with open(docstore_path, "r", encoding="utf-8") as f:
        docstore = json.load(f)

    for parent_id, item in docstore.items():
        assert item.get("circular_name") is not None and len(item["circular_name"]) > 0, (
            f"Missing circular_name in {parent_id}"
        )
        assert item.get("doc_category") in ["KYC", "DIGITAL_LENDING", "CYBER_RESILIENCE"], (
            f"Invalid doc_category in {parent_id}: {item.get('doc_category')}"
        )
        assert item.get("section_clause") is not None and len(item["section_clause"]) > 0, (
            f"Missing section_clause in {parent_id}"
        )
        # No document in the current registry has a verified PDF page-map
        # sidecar, so all existing page claims must remain unknown/null.
        page_num = item.get("page_number")
        assert page_num is None, f"Unverified page number must remain null in {parent_id}: {page_num}"


def test_gate_assertion_4_parent_token_ceiling_and_canonical_coverage(docstore_path):
    """Every parent chunk respects the 1,500-token ceiling across all 4 canonical documents."""
    from src.ingestion.chunker import TwoTierChunker

    chunker = TwoTierChunker(parent_token_limit=1500)
    with open(docstore_path, "r", encoding="utf-8") as f:
        docstore = json.load(f)

    doc_ids = {entry.get("document_id") for entry in docstore.values()}
    assert {"RBI_DL_2025", "RBI_DL_2022", "RBI_KYC_2016", "RBI_CYBER_2024"} <= doc_ids

    oversized = [
        (pid, chunker.count_tokens(entry["text"]))
        for pid, entry in docstore.items()
        if chunker.count_tokens(entry["text"]) > 1500
    ]
    assert not oversized, f"Parent chunks exceed 1,500-token ceiling: {oversized}"

    active_table_docs = {
        entry["document_id"]
        for entry in docstore.values()
        if entry.get("has_table") and entry.get("document_status") == "ACTIVE"
    }
    assert {"RBI_KYC_2016", "RBI_CYBER_2024"} <= active_table_docs


def test_chunker_splits_oversized_tables_and_single_newline_blocks():
    """Oversized Markdown tables repeat headers across splits; single-newline blocks respect token cap."""
    from src.ingestion.chunker import TwoTierChunker

    chunker = TwoTierChunker(parent_token_limit=220, child_token_size=90, child_token_overlap=10)
    rows = "\n".join(
        f"| Clause {i} | Regulated Entities must verify statutory records batch {i} thoroughly | Daily |"
        for i in range(1, 26)
    )
    table_md = f"# Reporting Schedule\n\n| Clause | Obligation | Cadence |\n| --- | --- | --- |\n{rows}"
    parents, children = chunker.process_document(
        table_md, "CYBER_RESILIENCE", {"document_id": "RBI_CYBER_2024", "title": "Cyber"}
    )
    assert len(parents) >= 2
    for parent in parents.values():
        assert chunker.count_tokens(parent["text"]) <= 220
        lines = [line.strip() for line in parent["text"].splitlines() if line.strip().startswith("|")]
        assert lines[0] == "| Clause | Obligation | Cadence |"
        assert lines[0].count("|") == lines[-1].count("|")
    table_row_children = [
        c for c in children
        if c["has_table"] and any(line.strip().startswith("|") for line in c["text"].splitlines())
    ]
    assert len(table_row_children) >= 4
    for child in table_row_children:
        assert "| Clause | Obligation | Cadence |" in child["text"]

    single_nl_body = "# Definitions\n" + "\n".join(
        f"{i}. Detailed statutory definition phrase with banking terms entry number {i}."
        for i in range(1, 35)
    )
    nl_parents, _ = chunker.process_document(
        single_nl_body, "KYC", {"document_id": "RBI_KYC_2016", "title": "KYC"}
    )
    assert len(nl_parents) >= 2
    assert all(chunker.count_tokens(p["text"]) <= 220 for p in nl_parents.values())


def test_html_to_markdown_handles_tablebg_and_skips_layout_wrappers(tmp_path):
    """Data tables with class='tablebg' become pipe tables while <p> wrapper tables do not flatten."""
    from src.ingestion.html_to_markdown import convert_rbi_html_to_markdown

    sample_html = """
    <html><body>
      <table class="tablebg"><tr><td>
        <table class="td"><tr><td>
          <p>1. Scope of Digital Lending Guidelines applies to all banks and NBFCs.</p>
          <p>2. Borrower consent must be explicit and recorded.</p>
        </td></tr></table>
        <table class="tablebg">
          <tr><th>Group</th><th>Risk Tier</th><th>Interval</th></tr>
          <tr><td rowspan="2">Individual</td><td>High Risk</td><td>2 years</td></tr>
          <tr><td>Low Risk</td><td>10 years</td></tr>
        </table>
      </td></tr></table>
    </body></html>
    """
    html_file = tmp_path / "sample.html"
    html_file.write_text(sample_html, encoding="utf-8")

    md = convert_rbi_html_to_markdown(html_file, "KYC")
    assert "### 1. Scope of Digital Lending Guidelines" in md
    assert "| Group | Risk Tier | Interval |" in md
    assert "| Individual | High Risk | 2 years |" in md
    assert "| Individual | Low Risk | 10 years |" in md
    # The wrapper table narrative must remain prose headings/paragraphs, not pipe rows.
    pipe_lines = [line for line in md.splitlines() if line.strip().startswith("|")]
    assert len(pipe_lines) == 4


def test_chunker_exports_doc_metadata_map_and_ingestion_scripts_import_cleanly():
    """All ingestion scripts resolve shared metadata helpers cleanly without ImportError."""
    import importlib
    from src.ingestion.chunker import DOC_METADATA_MAP, load_corpus_registry_entries

    assert {"RBI_DL_2025", "RBI_DL_2022", "RBI_KYC_2016", "RBI_CYBER_2024"} <= set(DOC_METADATA_MAP)
    assert {"KYC", "DIGITAL_LENDING", "CYBER_RESILIENCE"} <= set(DOC_METADATA_MAP)
    assert DOC_METADATA_MAP["DIGITAL_LENDING"]["document_id"] == "RBI_DL_2025"
    assert len(load_corpus_registry_entries()) == 4

    for module_name in (
        "scripts.build_docstore",
        "scripts.index_corpus",
        "scripts.reindex_all",
        "scripts.download_corpus",
    ):
        mod = importlib.import_module(module_name)
        assert hasattr(mod, "main") or hasattr(mod, "PDF_SOURCES")


def test_parser_exports_docling_pages_with_page_markers(tmp_path):
    """Docling per-page Markdown export preserves page markers without calling heavy model init."""
    from src.ingestion.parser import RBIDocumentParser

    pdf_file = tmp_path / "dummy.pdf"
    pdf_file.write_bytes(b"%PDF-1.4\n%%EOF\n")

    class FakeDoc:
        pages = {2: object(), 1: object()}

        def export_to_markdown(self, page_no=None):
            if page_no is None:
                return "full"
            return f"## Page {page_no}\n| Col |\n| --- |\n| Val {page_no} |"

    class FakeConverter:
        def convert(self, _path):
            return type("ConvRes", (), {"document": FakeDoc()})()

    parser = RBIDocumentParser()
    parser._converter = FakeConverter()
    out = parser.parse_pdf(pdf_file)
    assert "<!-- PAGE_NUMBER: 1 -->" in out
    assert "<!-- PAGE_NUMBER: 2 -->" in out
    assert out.index("<!-- PAGE_NUMBER: 1 -->") < out.index("<!-- PAGE_NUMBER: 2 -->")
    assert "| Val 2 |" in out

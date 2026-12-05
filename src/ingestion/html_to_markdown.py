"""RBI Gazette HTML-to-Markdown Converter with Table Preservation and Genuine Structural Provenance."""

import re
from pathlib import Path
from bs4 import BeautifulSoup, Tag

CLAUSE_HEADER_RE = re.compile(
    r"^(?:(?:Section|Para(?:graph)?|Clause|Chapter|Annex(?:ure)?|Schedule)\s*[\dIVX]+(?:\.[\d]+)*(?:\s*\([a-zA-Z0-9]+\))*|\d+\.\s+[A-Za-z]|\d+\.\d+\s+[A-Za-z]|\([a-z]\)\s+[A-Za-z])",
    re.IGNORECASE,
)


def _parse_span_attr(cell: Tag, attr: str) -> int:
    """Safely parse positive HTML colspan/rowspan values for aligned table normalization."""
    try:
        return max(1, int(cell.get(attr, 1)))
    except (TypeError, ValueError):
        return 1


def _is_layout_container_table(table_tag: Tag) -> bool:
    """Return True when an HTML table wraps nested tables or block prose layout elements."""
    return table_tag.find(["table", "p", "div", "h1", "h2", "h3", "h4", "ul", "ol"]) is not None


def table_to_markdown(table_tag: Tag) -> str:
    """Convert an HTML table to a clean Markdown pipe table preserving colspan/rowspan alignment."""
    rows: list[list[str]] = []
    max_cols = 0
    active_rowspans: dict[int, tuple[int, str]] = {}

    for tr in table_tag.find_all("tr"):
        cells = tr.find_all(["th", "td"])
        if not cells:
            continue

        row: list[str] = []
        col_idx = 0

        def _consume_rowspans() -> None:
            nonlocal col_idx
            while col_idx in active_rowspans:
                remaining, spanned_text = active_rowspans[col_idx]
                row.append(spanned_text)
                if remaining > 1:
                    active_rowspans[col_idx] = (remaining - 1, spanned_text)
                else:
                    del active_rowspans[col_idx]
                col_idx += 1

        for cell in cells:
            _consume_rowspans()
            text = cell.get_text(separator=" ", strip=True).replace("|", "\\|").replace("\n", " ")
            colspan = _parse_span_attr(cell, "colspan")
            rowspan = _parse_span_attr(cell, "rowspan")
            for offset in range(colspan):
                cell_val = text if offset == 0 else ""
                row.append(cell_val)
                if rowspan > 1:
                    active_rowspans[col_idx] = (rowspan - 1, cell_val)
                col_idx += 1

        _consume_rowspans()
        if any(row):
            rows.append(row)
            if len(row) > max_cols:
                max_cols = len(row)

    if not rows or max_cols == 0:
        return ""

    normalized_rows = []
    for row in rows:
        if len(row) < max_cols:
            row = row + [""] * (max_cols - len(row))
        normalized_rows.append(row)

    md_lines = []
    header = normalized_rows[0]
    md_lines.append("| " + " | ".join(header) + " |")
    md_lines.append("| " + " | ".join(["---"] * max_cols) + " |")
    for r in normalized_rows[1:]:
        md_lines.append("| " + " | ".join(r) + " |")

    return "\n" + "\n".join(md_lines) + "\n"


def convert_rbi_html_to_markdown(html_path: Path, doc_category: str) -> str:
    """
    Parse RBI Gazette HTML document into structured Markdown.
    Preserves headings, clause hierarchies, and multi-row data tables without treating layout wrappers as tables.
    """
    with open(html_path, "r", encoding="utf-8", errors="ignore") as f:
        soup = BeautifulSoup(f, "html.parser")

    container = soup.find("table", class_="tablebg")
    if not container:
        container = soup.find("div", id="accordion") or soup.body

    if not container:
        return ""

    # Remove superscript footnotes to prevent breaking numbered clause headers (e.g., '18. 62REs' -> '18. REs')
    for sup in container.find_all("sup"):
        sup.decompose()

    blocks = []
    converted_table_ids: set[int] = set()

    for el in container.find_all(["h1", "h2", "h3", "h4", "p", "table"]):
        # Skip inner elements of data tables already rendered as Markdown pipe tables.
        if any(id(parent) in converted_table_ids for parent in el.parents):
            continue

        if el.name in ["h1", "h2", "h3", "h4"]:
            text = el.get_text(strip=True)
            if text:
                level = el.name
                prefix = "#" if level == "h1" else "##" if level == "h2" else "###"
                blocks.append(f"\n\n{prefix} {text}\n\n")
        elif el.name == "table":
            if _is_layout_container_table(el):
                continue
            tbl_md = table_to_markdown(el)
            if tbl_md.strip():
                converted_table_ids.add(id(el))
                blocks.append(f"\n\n{tbl_md}\n\n")
        elif el.name == "p":
            if el.find("table"):
                continue
            text = el.get_text(separator=" ", strip=True)
            if text and len(text) > 5:
                is_clause_header = bool(CLAUSE_HEADER_RE.match(text))
                if not is_clause_header and el.get("class") and "head" in el.get("class"):
                    is_clause_header = True

                if is_clause_header:
                    blocks.append(f"\n\n### {text}\n\n")
                else:
                    blocks.append(f"\n\n{text}\n\n")

    return "".join(blocks).strip()

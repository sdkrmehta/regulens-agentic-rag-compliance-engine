"""Two-Tier Hierarchical Parent-Child Chunker with Regulatory Metadata & Provenance Preservation."""

import json
import re
import uuid
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

import tiktoken
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

CLAUSE_REGEX = re.compile(
    r"(?:Section|Para(?:graph)?|Clause|Annex(?:ure)?|Chapter|Schedule)\s*[\dIVX]+(?:\.[\d]+)*(?:\s*\([a-zA-Z0-9]+\))*|\bClause\s+\d+\b",
    re.IGNORECASE,
)

PAGE_MARKER_REGEX = re.compile(r"<!--\s*PAGE_NUMBER:\s*(\d+)\s*-->")
DOC_METADATA_REGEX = re.compile(r"<!--\s*DOCUMENT_METADATA:\s*(\{.*?\})\s*-->")


def _project_path(value: str | Path) -> Path:
    """Resolve repository-relative paths deterministically regardless of cwd."""
    path = Path(value)
    return path if path.is_absolute() else Path(__file__).resolve().parents[2] / path


def _registry_doc_to_metadata(doc: Dict[str, Any]) -> Dict[str, Any]:
    """Build TwoTierChunker metadata dictionary from a regulatory registry record."""
    meta: Dict[str, Any] = {
        "document_id": doc["document_id"],
        "title": doc.get("document_title", ""),
        "circular_number": doc.get("circular_number", ""),
        "date": doc.get("effective_date") or doc.get("publication_date"),
        "status": doc.get("document_status", "ACTIVE"),
        "version": doc.get("version", "1.0"),
    }
    if doc.get("amendment_date"):
        meta["amended_date"] = doc["amendment_date"]
    if doc.get("superseded_by_document_id"):
        meta["superseded_by"] = doc["superseded_by_document_id"]
    return meta


def load_corpus_registry_entries(
    registry_path: str | Path = "data/regulatory_registry.json",
) -> List[Dict[str, Any]]:
    """Load canonical corpus document entries and chunker metadata from regulatory_registry.json."""
    resolved = _project_path(registry_path)
    if not resolved.exists():
        return []
    data = json.loads(resolved.read_text(encoding="utf-8-sig"))
    entries: List[Dict[str, Any]] = []
    for doc in data.get("documents", []):
        doc_id = doc.get("document_id")
        filepath = doc.get("source_filepath")
        category = doc.get("regulation_category")
        if not (doc_id and filepath and category):
            continue
        entries.append(
            {
                "document_id": doc_id,
                "filepath": filepath,
                "category": category,
                "metadata": _registry_doc_to_metadata(doc),
            }
        )
    return entries


def _build_doc_metadata_map() -> Dict[str, Dict[str, Any]]:
    """Build backward-compatible metadata lookups keyed by document_id and active category."""
    mapping: Dict[str, Dict[str, Any]] = {}
    for entry in load_corpus_registry_entries():
        doc_id = entry["document_id"]
        category = entry["category"]
        meta = entry["metadata"]
        mapping[doc_id] = meta
        if category not in mapping or meta.get("status") == "ACTIVE":
            mapping[category] = meta
        elif doc_id == "RBI_DL_2022":
            mapping["DIGITAL_LENDING_2022"] = meta
    return mapping


DOC_METADATA_MAP: Dict[str, Dict[str, Any]] = _build_doc_metadata_map()


def _is_table_header_pair(line1: str, line2: str) -> bool:
    """Return True when two adjacent lines form a Markdown pipe table header and separator."""
    l1 = line1.strip()
    l2 = line2.strip()
    if not (l1.startswith("|") and l1.endswith("|") and l2.startswith("|") and l2.endswith("|")):
        return False
    # Separator cells contain dashes/colons/spaces between pipes (not arbitrary "--" inside prose).
    sep_cells = [c.strip() for c in l2.strip("|").split("|")]
    return bool(sep_cells) and all(c and set(c) <= {"-", ":"} and "-" in c for c in sep_cells)


def _find_table_header(text: str) -> Optional[Tuple[int, str]]:
    """Locate the line index and 'header\\nseparator' string for the first Markdown pipe table."""
    lines = text.strip().split("\n")
    for i in range(len(lines) - 1):
        if _is_table_header_pair(lines[i], lines[i + 1]):
            return i, f"{lines[i].strip()}\n{lines[i + 1].strip()}"
    return None


def extract_table_header(text: str) -> Optional[str]:
    """Extract table header and separator rows if text contains a Markdown table."""
    found = _find_table_header(text)
    return found[1] if found else None


def is_inside_table(text: str) -> bool:
    """Check if the text represents or contains Markdown table rows."""
    lines = [line.strip() for line in text.strip().split("\n") if line.strip()]
    table_lines = [line for line in lines if line.startswith("|") and line.endswith("|")]
    return len(table_lines) >= 2


def extract_section_clause(header_text: str, body_lead: str) -> str:
    """Extract statutory clause using CLAUSE_REGEX from header or body lead-in."""
    candidate = f"{header_text} {body_lead[:250]}"
    match = CLAUSE_REGEX.search(candidate)
    if match:
        return match.group(0).strip()
    first_line = header_text.strip().lstrip("#").strip()
    return first_line if first_line else "General Regulatory Provisions"


class TwoTierChunker:
    def __init__(
        self,
        parent_token_limit: int = 1500,
        child_token_size: int = 256,
        child_token_overlap: int = 32,
    ):
        self.parent_token_limit = parent_token_limit
        self.child_token_size = child_token_size
        self.child_token_overlap = child_token_overlap
        self.tokenizer = tiktoken.get_encoding("cl100k_base")

        self.header_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[
                ("#", "h1"),
                ("##", "h2"),
                ("###", "h3"),
                ("####", "h4"),
            ],
            strip_headers=False,
        )

        self.child_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            chunk_size=self.child_token_size,
            chunk_overlap=self.child_token_overlap,
        )
        self._parent_overflow_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            chunk_size=self.parent_token_limit,
            chunk_overlap=0,
        )

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text))

    @staticmethod
    def _table_pipe_width(text: str) -> Optional[int]:
        """Return pipe count of a table's header row when text contains a Markdown table."""
        found = _find_table_header(text)
        return found[1].split("\n", 1)[0].count("|") if found else None

    def _pack_units(
        self,
        units: List[str],
        separator: str,
        header_prefix: Optional[str] = None,
        split_table_width_change: bool = False,
    ) -> List[str]:
        """Greedily pack text units under parent_token_limit, optionally prepending a header block."""
        chunks: List[str] = []
        current: List[str] = []
        active_table_width: Optional[int] = None

        def _render(items: List[str]) -> str:
            body = separator.join(items)
            return f"{header_prefix}{separator}{body}" if header_prefix else body

        for unit in units:
            unit_width = self._table_pipe_width(unit) if split_table_width_change else None
            if not current:
                candidate = _render([unit])
                if self.count_tokens(candidate) <= self.parent_token_limit:
                    current = [unit]
                    active_table_width = unit_width
                else:
                    # Fallback when an unbreakable single unit (or prefixed unit) exceeds ceiling.
                    for piece in self._parent_overflow_splitter.split_text(candidate):
                        if piece.strip():
                            chunks.append(piece.strip())
                    active_table_width = None
                continue

            width_conflict = (
                split_table_width_change
                and active_table_width is not None
                and unit_width is not None
                and unit_width != active_table_width
            )
            candidate = _render([*current, unit])
            if not width_conflict and self.count_tokens(candidate) <= self.parent_token_limit:
                current.append(unit)
                if unit_width is not None:
                    active_table_width = unit_width
            else:
                chunks.append(_render(current))
                current = [unit]
                active_table_width = unit_width
                if self.count_tokens(_render(current)) > self.parent_token_limit:
                    for piece in self._parent_overflow_splitter.split_text(_render(current)):
                        if piece.strip():
                            chunks.append(piece.strip())
                    current = []
                    active_table_width = None

        if current:
            chunks.append(_render(current))
        return chunks

    def _split_oversized_table(self, block_text: str) -> List[str]:
        """Split an oversized Markdown table at row boundaries, repeating the header + separator."""
        lines = block_text.strip().split("\n")
        found = _find_table_header(block_text)
        if found is None:
            return self._split_text_lines(block_text)

        header_idx, table_header = found
        preamble = "\n".join(line for line in lines[:header_idx] if line.strip()).strip()

        data_rows: List[str] = []
        trailing_lines: List[str] = []
        in_rows = True
        for raw_line in lines[header_idx + 2:]:
            stripped = raw_line.strip()
            if in_rows and stripped.startswith("|") and stripped.endswith("|"):
                data_rows.append(stripped)
            elif stripped:
                in_rows = False
                trailing_lines.append(stripped)

        results: List[str] = []
        if preamble:
            results.extend(self._split_text_lines(preamble))
        if data_rows:
            results.extend(self._pack_units(data_rows, separator="\n", header_prefix=table_header))
        else:
            results.extend(self._split_text_lines(table_header))
        if trailing_lines:
            results.extend(self._split_text_lines("\n".join(trailing_lines)))
        return results

    def _split_text_lines(self, block_text: str) -> List[str]:
        """Split non-table oversized text along line boundaries, falling back to token splits."""
        if self.count_tokens(block_text) <= self.parent_token_limit:
            return [block_text]
        units: List[str] = []
        for line in block_text.split("\n"):
            if not line.strip():
                continue
            if self.count_tokens(line) <= self.parent_token_limit:
                units.append(line)
            else:
                units.extend(p for p in self._parent_overflow_splitter.split_text(line) if p.strip())
        return self._pack_units(units, separator="\n") if units else []

    @staticmethod
    def _split_paragraphs_and_tables(section_text: str) -> List[str]:
        """Split on blank lines while keeping consecutive Markdown tables isolated."""
        blocks: List[str] = []
        for para in section_text.split("\n\n"):
            if not para.strip():
                continue
            lines = para.split("\n")
            current_lines: List[str] = []
            seen_table = False
            for i, line in enumerate(lines):
                is_new_table = i + 1 < len(lines) and _is_table_header_pair(line, lines[i + 1])
                if is_new_table and seen_table and current_lines:
                    blocks.append("\n".join(current_lines))
                    current_lines = []
                if is_new_table:
                    seen_table = True
                current_lines.append(line)
            if current_lines:
                blocks.append("\n".join(current_lines))
        return blocks

    def split_parent_section(self, section_text: str) -> List[str]:
        """Sub-split section exceeding parent token limit without slicing tables mid-row."""
        paragraphs = self._split_paragraphs_and_tables(section_text)
        table_widths = {w for w in (self._table_pipe_width(para) for para in paragraphs) if w is not None}
        if self.count_tokens(section_text) <= self.parent_token_limit and len(table_widths) <= 1:
            return [section_text]

        atomic_blocks: List[str] = []
        for para in paragraphs:
            if self.count_tokens(para) <= self.parent_token_limit:
                atomic_blocks.append(para)
            elif is_inside_table(para) and extract_table_header(para) is not None:
                atomic_blocks.extend(self._split_oversized_table(para))
            else:
                atomic_blocks.extend(self._split_text_lines(para))

        return (
            self._pack_units(atomic_blocks, separator="\n\n", split_table_width_change=True)
            if atomic_blocks
            else [section_text]
        )

    def process_document(
        self,
        markdown_text: str,
        doc_category: str,
        doc_metadata: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Process a single Markdown document into Parent chunks (docstore) and Child chunks.
        Preserves true page provenance, statutory section breadcrumbs, and regulatory versioning.
        """
        # Parse embedded document metadata if present
        meta_dict = dict(doc_metadata or {})
        doc_meta_match = DOC_METADATA_REGEX.search(markdown_text)
        if doc_meta_match:
            try:
                embedded = json.loads(doc_meta_match.group(1))
                meta_dict.update(embedded)
            except Exception:
                pass

        doc_id = meta_dict.get("document_id", f"RBI_{doc_category}")
        circular_name = meta_dict.get("title") or meta_dict.get("circular_name") or f"RBI {doc_category} Direction"
        circular_number = meta_dict.get("circular_number", "")
        document_status = meta_dict.get("status") or meta_dict.get("document_status", "ACTIVE")
        effective_date = meta_dict.get("effective_date") or meta_dict.get("date")
        if effective_date:
            from datetime import date
            try:
                effective_date = date.fromisoformat(str(effective_date)[:10]).isoformat()
            except ValueError:
                effective_date = None
        doc_version = meta_dict.get("version", "1.0")

        # Markdown page comments are not proof that a page number came from an
        # original RBI PDF. Only accept them when the canonical registry has an
        # independently verified PDF provenance record and page-map artifact.
        page_provenance_verified = False
        try:
            registry_path = _project_path("data/regulatory_registry.json")
            if registry_path.exists():
                registry_data = json.loads(registry_path.read_text(encoding="utf-8-sig"))
                registry_doc = next(
                    (d for d in registry_data.get("documents", []) if d.get("document_id") == doc_id),
                    {},
                )
                from src.ingestion.integrity import verify_pdf_page_provenance
                page_provenance_verified, _ = verify_pdf_page_provenance(registry_doc)
        except (OSError, ValueError, TypeError):
            page_provenance_verified = False

        # Split into structural sections by heading
        header_sections = self.header_splitter.split_text(markdown_text)

        parents: Dict[str, Dict[str, Any]] = {}
        children: List[Dict[str, Any]] = []

        parent_idx = 0
        current_page: Optional[int] = None

        for section in header_sections:
            content = section.page_content

            # Detect real page marker if present in markdown
            page_matches = PAGE_MARKER_REGEX.findall(content)
            if page_matches and page_provenance_verified:
                current_page = int(page_matches[-1])

            # Extract header hierarchy breadcrumb
            h1 = section.metadata.get("h1", "")
            h2 = section.metadata.get("h2", "")
            h3 = section.metadata.get("h3", "")
            breadcrumb = " > ".join(filter(None, [h1, h2, h3])) or "General Provisions"

            # Sub-split oversized parent sections safely
            sub_sections = self.split_parent_section(content)

            for sub_text in sub_sections:
                parent_idx += 1
                if current_page and current_page > 0:
                    page_num = int(current_page)
                    page_tag = f"_P{page_num:03d}"
                else:
                    page_num = None
                    page_tag = "_Punknown"
                parent_id = f"{doc_id}{page_tag}_S{parent_idx:04d}"

                has_table = is_inside_table(sub_text)
                table_header = extract_table_header(sub_text) if has_table else None
                section_clause = extract_section_clause(breadcrumb, sub_text)

                parent_record = {
                    "parent_id": parent_id,
                    "document_id": doc_id,
                    "text": sub_text,
                    "circular_name": circular_name,
                    "circular_number": circular_number,
                    "doc_category": doc_category,
                    "section_clause": section_clause,
                    "source_location": breadcrumb,
                    "page_number": page_num,
                    "document_status": document_status,
                    "effective_date": effective_date,
                    "document_version": doc_version,
                    "has_table": has_table,
                }
                parents[parent_id] = parent_record

                # Tier 2: Generate Child Chunks
                child_texts = self.child_splitter.split_text(sub_text)
                for child_idx, child_text in enumerate(child_texts):
                    final_child_text = child_text
                    if has_table and table_header and "|" in child_text:
                        if table_header.split("\n")[0] not in child_text:
                            final_child_text = f"[{breadcrumb}]\n{table_header}\n{child_text}"
                        else:
                            final_child_text = f"[{breadcrumb}]\n{child_text}"
                    else:
                        final_child_text = f"[{breadcrumb} | {section_clause}]\n{child_text}"

                    child_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{parent_id}_child_{child_idx}"))

                    child_record = {
                        "child_id": child_id,
                        "parent_id": parent_id,
                        "document_id": doc_id,
                        "text": final_child_text,
                        "circular_name": circular_name,
                        "circular_number": circular_number,
                        "doc_category": doc_category,
                        "section_clause": section_clause,
                        "source_location": breadcrumb,
                        "page_number": page_num,
                        "document_status": document_status,
                        "effective_date": effective_date,
                        "document_version": doc_version,
                        "has_table": has_table,
                        "child_index": child_idx,
                    }
                    children.append(child_record)

        return parents, children

    def save_parent_docstore(self, parents: Dict[str, Dict[str, Any]], filepath: str = "data/parent_docstore.json"):
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_name(path.name + ".tmp")
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(parents, f, indent=2, ensure_ascii=False)
            f.flush()
            import os
            os.fsync(f.fileno())
        os.replace(temp_path, path)
        print(f"[SUCCESS] Saved {len(parents)} parent sections to {path}")


def build_corpus_chunks(
    chunker: TwoTierChunker,
    corpus_entries: List[Dict[str, Any]],
) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
    """Process all registered Markdown files through TwoTierChunker cleanly."""
    all_parents: Dict[str, Dict[str, Any]] = {}
    all_children: List[Dict[str, Any]] = []

    for item in corpus_entries:
        path = _project_path(item["filepath"])
        if not path.exists():
            print(f"[WARNING] Corpus file not found: {path}")
            continue

        text = path.read_text(encoding="utf-8")
        parents, children = chunker.process_document(
            markdown_text=text,
            doc_category=item["category"],
            doc_metadata=item["metadata"],
        )
        all_parents.update(parents)
        all_children.extend(children)
        doc_id = item["metadata"].get("document_id", item.get("document_id", item["category"]))
        status_label = item["metadata"].get("status", "ACTIVE")
        print(f"[{item['category']}] {doc_id} ({status_label}): {len(parents)} parents, {len(children)} children")

    return all_parents, all_children


def _reset_vector_store_docstore_cache() -> None:
    """Invalidate the cached in-memory parent docstore singleton after disk swaps."""
    import src.retrieval.vector_store as vector_store

    vector_store._PARENT_DOCSTORE = None
    vector_store._PARENT_DOCSTORE_PATH = None
    vector_store._PARENT_DOCSTORE_MTIME_NS = None


def persist_docstore_and_reset_cache(
    chunker: TwoTierChunker,
    all_parents: Dict[str, Dict[str, Any]],
    docstore_path: str | Path = "data/parent_docstore.json",
) -> None:
    """Persist rebuilt parent docstore atomically and clear in-process cache."""
    chunker.save_parent_docstore(all_parents, str(docstore_path))
    _reset_vector_store_docstore_cache()


def restore_docstore_and_reset_cache(
    previous_docstore: Optional[bytes],
    docstore_path: str | Path = "data/parent_docstore.json",
) -> None:
    """Restore previous docstore snapshot on failed atomic promotion and clear cache."""
    import os

    path = Path(docstore_path)
    try:
        if previous_docstore is None:
            path.unlink(missing_ok=True)
        else:
            restore_path = path.with_name(path.name + ".rollback.tmp")
            with open(restore_path, "wb") as restored:
                restored.write(previous_docstore)
                restored.flush()
                os.fsync(restored.fileno())
            os.replace(restore_path, path)
    finally:
        _reset_vector_store_docstore_cache()

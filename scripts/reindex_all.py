import json
import sys
from pathlib import Path

# Add project root to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ingestion.html_to_markdown import convert_rbi_html_to_markdown
from src.ingestion.chunker import (
    DOC_METADATA_MAP,
    TwoTierChunker,
    build_corpus_chunks,
    load_corpus_registry_entries,
    persist_docstore_and_reset_cache,
    restore_docstore_and_reset_cache,
)
from src.ingestion.integrity import require_verified_regulatory_sources
from src.retrieval.vector_store import (
    RBIHybridVectorStore,
    _sanitize_qdrant_url,
    get_qdrant_client,
    resolve_qdrant_connection_config,
)

HTML_SOURCES = [
    ("RBI_KYC_2016", "kyc_html.html", "KYC", "data/processed_md/rbi_kyc_master_direction.md"),
    ("RBI_DL_2022", "dl_html.html", "DIGITAL_LENDING", "data/processed_md/rbi_digital_lending_guidelines.md"),
    ("RBI_CYBER_2024", "cyb_html.html", "CYBER_RESILIENCE", "data/processed_md/rbi_cyber_resilience_master_direction.md"),
]


def export_html_sources() -> None:
    """Re-export registered HTML gazette snapshots to clean Markdown preserving metadata comments."""
    for doc_id, html_file, cat, out_path in HTML_SOURCES:
        html_p = ROOT_DIR / html_file
        if not html_p.exists():
            print(f"[WARNING] HTML source missing, retaining existing markdown: {html_p}")
            continue
        md_body = convert_rbi_html_to_markdown(html_p, cat)
        meta = DOC_METADATA_MAP.get(doc_id)
        header = f"<!-- DOCUMENT_METADATA: {json.dumps(meta, ensure_ascii=False)} -->\n\n" if meta else ""
        out_p = ROOT_DIR / out_path
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(f"{header}{md_body}\n", encoding="utf-8")
        print(f"Exported {out_path} ({len(md_body)} body chars)")


def main(export_html: bool = False):
    if export_html:
        export_html_sources()

    require_verified_regulatory_sources()

    qdrant_cfg = resolve_qdrant_connection_config()
    target_desc = (
        _sanitize_qdrant_url(qdrant_cfg["url"])
        if qdrant_cfg["mode"] == "server"
        else qdrant_cfg["embedded_path"]
    )
    print(f"[QDRANT] Mode={qdrant_cfg['mode']} Target={target_desc}")
    qdrant_client = get_qdrant_client()

    chunker = TwoTierChunker(
        parent_token_limit=1500,
        child_token_size=256,
        child_token_overlap=32,
    )
    entries = load_corpus_registry_entries()
    all_parents, all_children = build_corpus_chunks(chunker, entries)
    print(f"Total: {len(all_parents)} parents, {len(all_children)} children.")

    # Safe, atomic re-index into Qdrant.
    # The parent docstore is written to disk ONLY inside on_success, which fires
    # after the staging collection is verified and promoted to production.
    # If persistence fails after promotion, restore the previous docstore before
    # allowing the vector store to roll the active alias back.
    docstore_path = ROOT_DIR / "data" / "parent_docstore.json"
    store = RBIHybridVectorStore(client=qdrant_client, docstore_path=str(docstore_path))
    previous_docstore = docstore_path.read_bytes() if docstore_path.exists() else None

    def _persist_docstore():
        persist_docstore_and_reset_cache(chunker, all_parents, docstore_path)

    def _restore_docstore():
        restore_docstore_and_reset_cache(previous_docstore, docstore_path)

    store.atomic_reindex(
        all_children,
        batch_size=64,
        on_success=_persist_docstore,
        on_rollback=_restore_docstore,
    )
    print("Safe atomic re-indexing complete!")
    return len(all_parents), len(all_children)


if __name__ == "__main__":
    main()

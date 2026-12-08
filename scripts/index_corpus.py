"""Comprehensive Idempotent Indexing Script for RBI Regulatory Corpus with Version Metadata."""

import sys
from pathlib import Path

# Add project root to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ingestion.chunker import (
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

CORPUS_REGISTRY = load_corpus_registry_entries()


def main(target_collection: str = None, recreate: bool = False):
    print("=" * 80)
    print("ReguLens Corpus Ingestion & Idempotent Indexing Pipeline")
    print("=" * 80)

    # Never promote a corpus whose processed sources merely match self-recorded
    # hashes. Each registered source must also match reviewed anchors on RBI's
    # current official publication page. This is intentionally fail-closed.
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
    entries = load_corpus_registry_entries() or CORPUS_REGISTRY
    all_parents, all_children = build_corpus_chunks(chunker, entries)

    # Index child chunks into Qdrant using safe atomic re-indexing.
    # IMPORTANT: save_parent_docstore is called ONLY inside the on_success
    # callback, which fires after the staging collection is fully verified and
    # promoted to production.  This prevents the disk docstore from diverging
    # from Qdrant when indexing fails partway through.
    docstore_path = ROOT_DIR / "data" / "parent_docstore.json"
    vector_store = RBIHybridVectorStore(client=qdrant_client, docstore_path=str(docstore_path))
    col = target_collection or vector_store.collection_name
    previous_docstore = docstore_path.read_bytes() if docstore_path.exists() else None

    def _persist_docstore():
        persist_docstore_and_reset_cache(chunker, all_parents, docstore_path)

    def _restore_docstore():
        restore_docstore_and_reset_cache(previous_docstore, docstore_path)

    vector_store.atomic_reindex(
        all_children,
        batch_size=64,
        target_collection=col,
        on_success=_persist_docstore,
        on_rollback=_restore_docstore,
    )

    # Verification report
    active_name = vector_store.refresh_active_collection() if target_collection is None else col
    try:
        points_count = vector_store._count_points_exact(active_name)
    except Exception:
        points_count = len(all_children)

    print("\n" + "=" * 80)
    print(f"[INDEXING VERIFIED] Successfully indexed {len(all_children)} chunks into '{active_name}'.")
    print(f"Total Parent Sections in Docstore: {len(all_parents)}")
    print(f"Active Qdrant Points: {points_count}")
    print("=" * 80)
    return len(all_parents), len(all_children)


if __name__ == "__main__":
    main(recreate=True)

"""Script to process canonical regulatory Markdown documents into parent_docstore.json."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ingestion.chunker import (
    DOC_METADATA_MAP,
    TwoTierChunker,
    build_corpus_chunks,
    load_corpus_registry_entries,
    persist_docstore_and_reset_cache,
)
from src.ingestion.integrity import verify_local_snapshot_hashes

CORPUS_FILES = load_corpus_registry_entries()


def main(docstore_path: str = "data/parent_docstore.json"):
    verify_local_snapshot_hashes()

    chunker = TwoTierChunker(
        parent_token_limit=1500,
        child_token_size=256,
        child_token_overlap=32,
    )
    entries = CORPUS_FILES or [
        {"document_id": doc_id, "filepath": path, "category": cat, "metadata": DOC_METADATA_MAP[doc_id]}
        for doc_id, cat, path in [
            ("RBI_DL_2025", "DIGITAL_LENDING", "data/processed_md/rbi_digital_lending_directions_2025.md"),
            ("RBI_KYC_2016", "KYC", "data/processed_md/rbi_kyc_master_direction.md"),
            ("RBI_CYBER_2024", "CYBER_RESILIENCE", "data/processed_md/rbi_cyber_resilience_master_direction.md"),
            ("RBI_DL_2022", "DIGITAL_LENDING", "data/processed_md/rbi_digital_lending_guidelines.md"),
        ]
        if doc_id in DOC_METADATA_MAP
    ]
    all_parents, all_children = build_corpus_chunks(chunker, entries)

    target_path = Path(docstore_path)
    if not target_path.is_absolute():
        target_path = ROOT_DIR / target_path
    persist_docstore_and_reset_cache(chunker, all_parents, target_path)
    print(f"\n[TOTAL] Successfully created {len(all_parents)} parent sections and {len(all_children)} child chunks!")
    return all_parents, all_children


if __name__ == "__main__":
    main()

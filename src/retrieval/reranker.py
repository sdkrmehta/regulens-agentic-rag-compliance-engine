"""Cross-Encoder Reranking module using FlashRank (ms-marco-MiniLM-L-12-v2)."""

import os
from pathlib import Path
from typing import Dict, List, Any, Optional
from flashrank import Ranker, RerankRequest

from src.config import settings

ROOT_DIR = Path(__file__).resolve().parents[2]
_RANKER: Optional[Ranker] = None


def get_ranker() -> Ranker:
    global _RANKER
    if _RANKER is None:
        cache_dir = os.getenv("FLASHRANK_CACHE_DIR") or str(ROOT_DIR / ".model_cache")
        _RANKER = Ranker(
            model_name=settings.RERANK_MODEL,
            cache_dir=cache_dir,
        )
    return _RANKER


class FlashRankReranker:
    def __init__(self, top_k: Optional[int] = None, ranker: Optional[Ranker] = None):
        self.top_k = top_k or settings.RERANK_TOP_K
        self.ranker = ranker or get_ranker()

    def rerank(
        self,
        query: str,
        parent_documents: List[Dict[str, Any]],
        top_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Rerank deduplicated parent documents using FlashRank cross-encoder.
        """
        if not parent_documents:
            return []

        limit = top_k or self.top_k
        max_candidates = max(limit + 1, 5)
        candidates = parent_documents[:max_candidates] if len(parent_documents) > max_candidates else parent_documents

        # Prepare passages for FlashRank
        passages = []
        doc_map = {}
        for doc in candidates:
            doc_id = doc["parent_id"]
            # Deduplicate by id if passed multiple times
            if doc_id in doc_map:
                continue
            doc_map[doc_id] = doc
            passages.append({
                "id": doc_id,
                "text": doc.get("text", "")[:1200],  # Bound within cross-encoder context window for fast inference
                "meta": {
                    "circular_name": doc.get("circular_name", ""),
                    "section_clause": doc.get("section_clause", ""),
                    "page_number": doc.get("page_number"),
                    "has_table": doc.get("has_table", False),
                }
            })

        rerank_request = RerankRequest(query=query, passages=passages)
        ranked_passages = self.ranker.rerank(rerank_request)

        # Attach rerank score and return top_k
        reranked_docs = []
        for r_item in ranked_passages[:limit]:
            doc_id = r_item["id"]
            orig_doc = dict(doc_map[doc_id])
            orig_doc["rerank_score"] = float(r_item.get("score", 0.0))
            reranked_docs.append(orig_doc)

        return reranked_docs

"""Naive Dense-Only Baseline RAG Pipeline for controlled ablation comparison."""

import logging
from pathlib import Path
import json
from typing import List, Dict, Any
from langchain_text_splitters import RecursiveCharacterTextSplitter
from fastembed import TextEmbedding
from qdrant_client import QdrantClient, models

from src.config import settings
from src.agent.nodes import get_llm

logger = logging.getLogger(__name__)
ROOT_DIR = Path(__file__).resolve().parents[1]
BASELINE_COLLECTION = "baseline_naive_dense"


def _resolve_repo_path(path_value: str) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() or path.exists() else ROOT_DIR / path


class NaiveBaselineRAG:
    def __init__(self, client: QdrantClient = None):
        self.client = client or QdrantClient(":memory:")
        self.embed_model = TextEmbedding(model_name=settings.DENSE_EMBED_MODEL)
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
        )
        self.is_indexed = False

    def build_baseline_index(self, markdown_dir: str = "data/processed_md"):
        """Split text into fixed 500-character chunks and index into dense-only Qdrant collection."""
        self.client.recreate_collection(
            collection_name=BASELINE_COLLECTION,
            vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE),
        )

        md_files = sorted(_resolve_repo_path(markdown_dir).glob("*.md"))
        registry_path = _resolve_repo_path("data/regulatory_registry.json")
        registry_data = json.loads(registry_path.read_text(encoding="utf-8-sig")) if registry_path.exists() else {"documents": []}
        file_to_id = {Path(doc.get("source_filepath", "")).name: doc.get("document_id") for doc in registry_data.get("documents", [])}
        all_chunks = []
        for mf in md_files:
            with open(mf, "r", encoding="utf-8") as f:
                text = f.read()
            chunks = self.text_splitter.split_text(text)
            for idx, c in enumerate(chunks):
                all_chunks.append({
                    "id": f"{mf.stem}_{idx}",
                    "text": c,
                    "source": mf.name,
                    "document_id": file_to_id.get(mf.name),
                })

        print(f"[BASELINE] Split {len(md_files)} documents into {len(all_chunks)} naive 500-char chunks.")

        # Batch embed and upsert
        batch_size = 128
        for i in range(0, len(all_chunks), batch_size):
            batch = all_chunks[i : i + batch_size]
            texts = [b["text"] for b in batch]
            vectors = [v.tolist() for v in self.embed_model.embed(texts)]

            points = [
                models.PointStruct(
                    id=i + idx,
                    vector=vec,
                    payload={"text": b["text"], "source": b["source"], "document_id": b["document_id"]}
                )
                for idx, (b, vec) in enumerate(zip(batch, vectors))
            ]
            self.client.upsert(collection_name=BASELINE_COLLECTION, points=points)

        self.is_indexed = True
        print(f"[BASELINE] Indexed {len(all_chunks)} points in dense-only baseline.")

    def query(self, question: str, top_k: int = 4) -> Dict[str, Any]:
        """Dense-only retrieval with no grading, no rewriting, and direct synthesis."""
        if not self.is_indexed:
            self.build_baseline_index()

        q_vec = list(self.embed_model.embed([question]))[0].tolist()
        hits = self.client.query_points(
            collection_name=BASELINE_COLLECTION,
            query=q_vec,
            limit=top_k,
            with_payload=True
        ).points

        contexts = [h.payload.get("text", "") for h in hits]
        retrieved_documents = [
            {"text": h.payload.get("text", ""), "document_id": h.payload.get("document_id")}
            for h in hits
        ]

        # Pass directly to LLM without grading
        llm = get_llm(settings.SYNTHESIS_LLM_MODEL, temperature=0.0, max_tokens=1024)
        fallback = f"Dense retrieval top context: {contexts[0][:200]}..." if contexts else "No context found."
        if llm:
            prompt = f"Answer the following question based only on the provided context:\n\nContext:\n{' '.join(contexts)}\n\nQuestion: {question}"
            try:
                answer = llm.invoke(prompt).content.strip()
            except Exception as exc:
                logger.warning("Baseline synthesis LLM invocation failed: %s", exc)
                answer = fallback
        else:
            answer = fallback

        return {
            "question": question,
            "answer": answer,
            "retrieved_contexts": contexts,
            "retrieved_documents": retrieved_documents,
        }

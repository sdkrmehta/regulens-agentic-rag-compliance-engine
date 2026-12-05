"""RAGAS Evaluation Runner — Genuine RAGAS Framework Integration.

Compares Naive Baseline vs V3.0 Agentic Hybrid RAG using the official
``ragas`` library (https://docs.ragas.io/) for all four core metrics:

    - faithfulness          (NLI-based claim attribution)
    - answer_relevancy      (STS cosine between question and generated answer)
    - context_precision     (MAP@K of retrieved chunks vs ground-truth)
    - context_recall        (Attributed coverage of ground-truth assertions)

Genuine RAGAS evaluation requires the pinned RAGAS package, an evaluation LLM,
and embeddings. Missing dependencies or credentials stop the run without emitting
substitute scores.

Metric routing:
    RAGAS available + LLM available  → genuine ragas.metrics evaluation
    missing dependency or LLM         → explicit error; no scores are written
"""

import argparse
import csv
import json
import logging
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from eval.ir_metrics import (
    calculate_ir_metrics_for_eval,
    validate_ir_qrels,
)

logger = logging.getLogger(__name__)
ROOT_DIR = Path(__file__).resolve().parents[1]
PINNED_RAGAS_VERSION = "0.4.4"

# ---------------------------------------------------------------------------
# RAGAS availability detection
# ---------------------------------------------------------------------------
_RAGAS_AVAILABLE = False
_RAGAS_DATASET_CLS = None
_RAGAS_EVALUATE = None
_RAGAS_RUN_CONFIG_CLS = None
_RAGAS_METRICS = {}

try:
    from importlib.metadata import version as _package_version
    if _package_version("ragas") != PINNED_RAGAS_VERSION:
        raise ImportError(
            f"Expected pinned ragas=={PINNED_RAGAS_VERSION}, found {_package_version('ragas')}"
        )
    from ragas import RunConfig as _RagasRunConfig, evaluate as _ragas_evaluate
    from ragas.metrics import (
        faithfulness as _faithfulness_metric,
        answer_relevancy as _answer_relevancy_metric,
        context_precision as _context_precision_metric,
        context_recall as _context_recall_metric,
    )
    # ragas >= 0.1 uses datasets.Dataset as input
    from datasets import Dataset as _HFDataset
    _RAGAS_AVAILABLE = True
    _RAGAS_EVALUATE = _ragas_evaluate
    _RAGAS_RUN_CONFIG_CLS = _RagasRunConfig
    _RAGAS_DATASET_CLS = _HFDataset
    _RAGAS_METRICS = {
        "faithfulness": _faithfulness_metric,
        "answer_relevancy": _answer_relevancy_metric,
        "context_precision": _context_precision_metric,
        "context_recall": _context_recall_metric,
    }
    logger.info("[RAGAS] Genuine RAGAS framework loaded successfully.")
except ImportError as _e:
    logger.warning(f"[RAGAS] Library not importable ({_e}). Evaluation cannot proceed.")

# ---------------------------------------------------------------------------
# LLM availability detection (for RAGAS LLM-dependent metrics)
# ---------------------------------------------------------------------------
_RAGAS_LLM = None
_RAGAS_EMBEDDINGS = None


def _resolve_repo_path(path_value: str) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() or path.exists() else ROOT_DIR / path


def _init_ragas_llm_and_embeddings():
    """Attempt to initialise LangChain wrappers for RAGAS evaluation LLM and embeddings."""
    global _RAGAS_LLM, _RAGAS_EMBEDDINGS
    try:
        from src.config import settings
        if _RAGAS_LLM is None:
            api_key = settings.GROQ_API_KEY.get_secret_value() if settings.GROQ_API_KEY else ""
            if not api_key or api_key.startswith("gsk_your_groq"):
                raise RuntimeError("A valid GROQ_API_KEY is required for RAGAS LLM metrics.")
            from langchain_groq import ChatGroq
            from ragas.llms import LangchainLLMWrapper
            _RAGAS_LLM = LangchainLLMWrapper(
                ChatGroq(
                    model=settings.FAST_LLM_MODEL,
                    temperature=0.0,
                    max_tokens=2048,
                    api_key=api_key,
                )
            )

        # Adapt fastembed through LangChain's Embeddings interface and RAGAS's
        # supported wrapper.  This supplies both sync and async embed methods.
        if _RAGAS_EMBEDDINGS is None:
            from langchain_core.embeddings import Embeddings
            from ragas.embeddings import LangchainEmbeddingsWrapper
            from fastembed import TextEmbedding

            class _FastEmbedLangChain(Embeddings):
                """LangChain embedding adapter around fastembed TextEmbedding."""
                def __init__(self):
                    self._model = TextEmbedding(model_name=settings.DENSE_EMBED_MODEL)

                def embed_query(self, text: str) -> List[float]:
                    return list(self._model.embed([text]))[0].tolist()

                def embed_documents(self, texts: List[str]) -> List[List[float]]:
                    return [v.tolist() for v in self._model.embed(texts)]

            _RAGAS_EMBEDDINGS = LangchainEmbeddingsWrapper(_FastEmbedLangChain())
        logger.info("[RAGAS] LLM and embedding wrappers initialised.")
    except Exception as e:
        raise RuntimeError(f"Could not initialize required RAGAS LLM/embedding adapters: {e}") from e


def _run_genuine_ragas(
    question: str,
    retrieved_contexts: List[str],
    ground_truth: str,
    answer: str,
) -> Dict[str, float]:
    """
    Evaluate one sample with the genuine RAGAS framework.

    Returns a dict with keys: faithfulness, answer_relevancy,
    context_precision, context_recall  (all in [0.0, 1.0]).

    Raises when genuine RAGAS evaluation cannot run; no substitute scores are emitted.
    """
    if not _RAGAS_AVAILABLE:
        raise RuntimeError("RAGAS is required for evaluation; install requirements.txt before running benchmarks.")

    if not question.strip() or not ground_truth.strip() or not answer.strip():
        raise ValueError("RAGAS evaluation requires a non-empty question, ground truth, and system answer.")
    if any(not isinstance(context, str) for context in retrieved_contexts):
        raise ValueError("RAGAS retrieved contexts must be strings.")
    contexts = [context.strip() for context in retrieved_contexts if context.strip()]

    _init_ragas_llm_and_embeddings()

    try:
        sample = {
            "question": [question],
            "answer": [answer],
            "contexts": [contexts],
            "ground_truth": [ground_truth],
        }
        hf_dataset = _RAGAS_DATASET_CLS.from_dict(sample)

        # Choose metrics based on LLM availability
        if _RAGAS_LLM is not None:
            active_metrics = list(_RAGAS_METRICS.values())
            eval_kwargs: Dict[str, Any] = {
                "llm": _RAGAS_LLM,
                "embeddings": _RAGAS_EMBEDDINGS,
            }
            if _RAGAS_RUN_CONFIG_CLS is not None:
                eval_kwargs["run_config"] = _RAGAS_RUN_CONFIG_CLS(
                    max_workers=2, timeout=120, max_retries=5
                )
        else:
            raise RuntimeError("RAGAS LLM and embeddings are required for all four requested metrics.")

        result = _RAGAS_EVALUATE(
            dataset=hf_dataset,
            metrics=active_metrics,
            raise_exceptions=True,
            show_progress=False,
            **eval_kwargs,
        )

        result_dict = result.to_pandas().iloc[0].to_dict()

        required = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")
        scores = {}
        for name in required:
            raw_score = result_dict.get(name)
            if raw_score is None:
                raise ValueError(f"RAGAS result omitted required metric {name!r}")
            score = float(raw_score)
            if not math.isfinite(score):
                raise ValueError(f"RAGAS returned a non-finite score for {name!r}: {raw_score!r}")
            if not 0.0 <= score <= 1.0:
                raise ValueError(f"RAGAS returned an out-of-range score for {name!r}: {raw_score!r}")
            scores[name] = score
        return scores

    except Exception as e:
        raise RuntimeError(f"Genuine RAGAS evaluation failed: {e}") from e


def calculate_genuine_ragas_metrics(
    question: str,
    retrieved_contexts: List[str],
    ground_truth: str,
    answer: str,
) -> Dict[str, float]:
    """
    Public entrypoint for genuine RAGAS metrics only.

    Returns dict with keys: context_precision, context_recall,
    faithfulness, answer_relevancy  (all in [0.0, 1.0]).
    """
    return _run_genuine_ragas(question, retrieved_contexts, ground_truth, answer)


def enforce_quality_gate(
    summary: Dict[str, Any],
    min_faithfulness: Optional[float] = None,
    min_context_recall: Optional[float] = None,
) -> None:
    """Fail closed when aggregate Ragas metrics fall below required CI/CD thresholds."""
    failures: List[str] = []
    if min_faithfulness is not None:
        actual_f = float(summary.get("agentic_faithfulness", 0.0))
        if actual_f < min_faithfulness:
            failures.append(f"faithfulness {actual_f:.4f} < {min_faithfulness:.4f}")
    if min_context_recall is not None:
        actual_r = float(summary.get("agentic_recall", 0.0))
        if actual_r < min_context_recall:
            failures.append(f"context_recall {actual_r:.4f} < {min_context_recall:.4f}")
    if failures:
        raise RuntimeError("RAGAS quality gate failed: " + "; ".join(failures))


def run_benchmark(
    golden_dataset_path: str = "data/golden_eval_25.json",
    output_csv_path: str = "eval/benchmark_results.csv",
    sample_size: int = 25,
    cooldown_seconds: float = 2.0,
    min_faithfulness: Optional[float] = None,
    min_context_recall: Optional[float] = None,
):
    if not _RAGAS_AVAILABLE:
        raise RuntimeError("Pinned RAGAS dependency is unavailable; benchmark aborted without generating scores.")
    # Keep importing metric helpers independent from the complete serving stack;
    # only the benchmark execution needs retrieval, graph, and baseline modules.
    from src.agent.graph import compliance_agent
    from src.agent.nodes import get_vector_store
    from eval.baseline_rag import NaiveBaselineRAG

    ragas_mode = f"RAGAS {PINNED_RAGAS_VERSION}"
    resolved_golden = _resolve_repo_path(golden_dataset_path)
    resolved_qrels = resolved_golden.with_name("ir_qrels.json")
    resolved_registry = _resolve_repo_path("data/regulatory_registry.json")

    print(f"[RAGAS] Evaluation mode: {ragas_mode}")
    print(f"Loading golden dataset from {resolved_golden}...")
    with open(resolved_qrels, "r", encoding="utf-8-sig") as f:
        qrels = json.load(f)
    with open(resolved_golden, "r", encoding="utf-8-sig") as f:
        golden_dataset = json.load(f)
        dataset = golden_dataset[:sample_size]
    if not dataset:
        raise ValueError("Golden evaluation dataset is empty; benchmark cannot produce a meaningful report.")
    with open(resolved_registry, "r", encoding="utf-8-sig") as f:
        registry = json.load(f)
    known_document_ids = {
        str(document["document_id"])
        for document in registry.get("documents", [])
        if document.get("document_id")
    }
    validate_ir_qrels(golden_dataset, qrels, known_document_ids)

    # Initialize systems
    print("Initializing Naive Baseline RAG...")
    baseline = NaiveBaselineRAG()
    baseline.build_baseline_index()

    records = []
    baseline_totals = {"precision": 0.0, "recall": 0.0, "faithfulness": 0.0, "relevancy": 0.0, "ir_p": 0.0, "ir_r": 0.0, "mrr": 0.0, "ndcg": 0.0}
    agentic_totals = {"precision": 0.0, "recall": 0.0, "faithfulness": 0.0, "relevancy": 0.0, "ir_p": 0.0, "ir_r": 0.0, "mrr": 0.0, "ndcg": 0.0}

    print(f"\nRunning sequential benchmark across {len(dataset)} questions with {cooldown_seconds}s cooldown...")

    for i, item in enumerate(dataset, 1):
        q_id = item["question_id"]
        q_text = item["question"]
        gt = item["ground_truth"]
        tier = item.get("tier", "General")
        exp_circ = item.get("expected_circular")
        exp_clause = item.get("expected_clause")
        expected_qrels = qrels.get(q_id)
        if expected_qrels is None:
            raise ValueError(f"Missing independent IR qrels for {q_id}")

        print(f"[{i}/{len(dataset)}] Evaluating {q_id} ({tier}): {q_text[:60]}...")

        # 1. Run Baseline
        b_res = baseline.query(q_text, top_k=4)
        b_metrics = calculate_genuine_ragas_metrics(
            question=q_text,
            retrieved_contexts=b_res["retrieved_contexts"],
            ground_truth=gt,
            answer=b_res["answer"],
        )
        b_ir_metrics = calculate_ir_metrics_for_eval(
            retrieved_documents=b_res["retrieved_documents"],
            expected_doc_ids=expected_qrels,
            k=4,
        )

        # 2. Run Agentic Hybrid V3.0 and score the contexts actually used by the agent
        agent_out = compliance_agent.invoke({"question": q_text, "retry_count": 0})
        agent_resp = agent_out.get("final_response")
        if agent_resp is None or not agent_resp.answer.strip():
            raise RuntimeError(f"Agentic system returned no answer for {q_id}; benchmark aborted without scores.")
        agent_answer = agent_resp.answer

        hybrid_parents = (
            agent_out.get("graded_parents")
            or agent_out.get("retrieved_parents")
            or get_vector_store().hybrid_search_and_rerank(query=q_text, top_k=4)
        )
        hybrid_contexts = [p["text"] for p in hybrid_parents]

        a_metrics = calculate_genuine_ragas_metrics(
            question=q_text,
            retrieved_contexts=hybrid_contexts,
            ground_truth=gt,
            answer=agent_answer,
        )
        a_ir_metrics = calculate_ir_metrics_for_eval(
            retrieved_documents=hybrid_parents,
            expected_doc_ids=expected_qrels,
            k=4,
        )

        # Accumulate
        baseline_totals["precision"] += b_metrics["context_precision"]
        baseline_totals["recall"] += b_metrics["context_recall"]
        baseline_totals["faithfulness"] += b_metrics["faithfulness"]
        baseline_totals["relevancy"] += b_metrics["answer_relevancy"]
        baseline_totals["mrr"] += b_ir_metrics["mrr"]
        baseline_totals["ndcg"] += b_ir_metrics["ndcg@4"]
        baseline_totals["ir_p"] += b_ir_metrics["precision@4"]
        baseline_totals["ir_r"] += b_ir_metrics["recall@4"]

        agentic_totals["precision"] += a_metrics["context_precision"]
        agentic_totals["recall"] += a_metrics["context_recall"]
        agentic_totals["faithfulness"] += a_metrics["faithfulness"]
        agentic_totals["relevancy"] += a_metrics["answer_relevancy"]
        agentic_totals["mrr"] += a_ir_metrics["mrr"]
        agentic_totals["ndcg"] += a_ir_metrics["ndcg@4"]
        agentic_totals["ir_p"] += a_ir_metrics["precision@4"]
        agentic_totals["ir_r"] += a_ir_metrics["recall@4"]

        records.append({
            "question_id": q_id,
            "tier": tier,
            "question": q_text,
            "baseline_precision": b_metrics["context_precision"],
            "agentic_precision": a_metrics["context_precision"],
            "baseline_recall": b_metrics["context_recall"],
            "agentic_recall": a_metrics["context_recall"],
            "baseline_faithfulness": b_metrics["faithfulness"],
            "agentic_faithfulness": a_metrics["faithfulness"],
            "baseline_relevancy": b_metrics["answer_relevancy"],
            "agentic_relevancy": a_metrics["answer_relevancy"],
            "baseline_mrr": b_ir_metrics["mrr"],
            "agentic_mrr": a_ir_metrics["mrr"],
            "baseline_precision_at_4": b_ir_metrics["precision@4"],
            "agentic_precision_at_4": a_ir_metrics["precision@4"],
            "baseline_recall_at_4": b_ir_metrics["recall@4"],
            "agentic_recall_at_4": a_ir_metrics["recall@4"],
            "baseline_ndcg_at_4": b_ir_metrics["ndcg@4"],
            "agentic_ndcg_at_4": a_ir_metrics["ndcg@4"],
        })

        time.sleep(cooldown_seconds)

    # Compute averages
    n = len(dataset)
    b_avg_p   = round(baseline_totals["precision"]    / n, 4)
    b_avg_r   = round(baseline_totals["recall"]       / n, 4)
    b_avg_f   = round(baseline_totals["faithfulness"] / n, 4)
    b_avg_rel = round(baseline_totals["relevancy"]    / n, 4)
    b_avg_mrr = round(baseline_totals["mrr"]          / n, 4)
    b_avg_ndcg= round(baseline_totals["ndcg"]         / n, 4)
    b_avg_ir_p = round(baseline_totals["ir_p"] / n, 4)
    b_avg_ir_r = round(baseline_totals["ir_r"] / n, 4)

    a_avg_p   = round(agentic_totals["precision"]    / n, 4)
    a_avg_r   = round(agentic_totals["recall"]       / n, 4)
    a_avg_f   = round(agentic_totals["faithfulness"] / n, 4)
    a_avg_rel = round(agentic_totals["relevancy"]    / n, 4)
    a_avg_mrr = round(agentic_totals["mrr"]          / n, 4)
    a_avg_ndcg= round(agentic_totals["ndcg"]         / n, 4)
    a_avg_ir_p = round(agentic_totals["ir_p"] / n, 4)
    a_avg_ir_r = round(agentic_totals["ir_r"] / n, 4)

    # Keep aggregate IR and RAGAS values in the machine-readable report too.
    records.append({
        "question_id": "__MEAN__",
        "tier": "aggregate",
        "question": f"Arithmetic mean across {n} evaluated questions",
        "baseline_precision": b_avg_p,
        "agentic_precision": a_avg_p,
        "baseline_recall": b_avg_r,
        "agentic_recall": a_avg_r,
        "baseline_faithfulness": b_avg_f,
        "agentic_faithfulness": a_avg_f,
        "baseline_relevancy": b_avg_rel,
        "agentic_relevancy": a_avg_rel,
        "baseline_mrr": b_avg_mrr,
        "agentic_mrr": a_avg_mrr,
        "baseline_precision_at_4": b_avg_ir_p,
        "agentic_precision_at_4": a_avg_ir_p,
        "baseline_recall_at_4": b_avg_ir_r,
        "agentic_recall_at_4": a_avg_ir_r,
        "baseline_ndcg_at_4": b_avg_ndcg,
        "agentic_ndcg_at_4": a_avg_ndcg,
    })

    print("\n" + "=" * 75)
    print("GENUINE RAGAS & IR BENCHMARK RESULTS (Naive Baseline vs Agentic V3.0)")
    print(f"Evaluation mode: {ragas_mode}")
    print("=" * 75)
    print(f"Metric             | Naive Baseline | Agentic Hybrid V3.0 | Delta")
    print("-" * 75)
    print(f"Context Precision  | {b_avg_p:<14} | {a_avg_p:<19} | +{(a_avg_p - b_avg_p)*100:.1f}%")
    print(f"Context Recall     | {b_avg_r:<14} | {a_avg_r:<19} | +{(a_avg_r - b_avg_r)*100:.1f}%")
    print(f"Faithfulness       | {b_avg_f:<14} | {a_avg_f:<19} | +{(a_avg_f - b_avg_f)*100:.1f}%")
    print(f"Answer Relevancy   | {b_avg_rel:<14} | {a_avg_rel:<19} | +{(a_avg_rel - b_avg_rel)*100:.1f}%")
    print(f"MRR                | {b_avg_mrr:<14} | {a_avg_mrr:<19} | +{(a_avg_mrr - b_avg_mrr)*100:.1f}%")
    print(f"Precision@4         | {b_avg_ir_p:<14} | {a_avg_ir_p:<19} | +{(a_avg_ir_p - b_avg_ir_p)*100:.1f}%")
    print(f"Recall@4            | {b_avg_ir_r:<14} | {a_avg_ir_r:<19} | +{(a_avg_ir_r - b_avg_ir_r)*100:.1f}%")
    print(f"nDCG@4             | {b_avg_ndcg:<14} | {a_avg_ndcg:<19} | +{(a_avg_ndcg - b_avg_ndcg)*100:.1f}%")
    print("=" * 75)

    # Save CSV
    out_path = Path(output_csv_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "question_id", "tier", "question",
            "baseline_precision", "agentic_precision",
            "baseline_recall", "agentic_recall",
            "baseline_faithfulness", "agentic_faithfulness",
            "baseline_relevancy", "agentic_relevancy",
            "baseline_mrr", "agentic_mrr",
            "baseline_precision_at_4", "agentic_precision_at_4",
            "baseline_recall_at_4", "agentic_recall_at_4",
            "baseline_ndcg_at_4", "agentic_ndcg_at_4",
        ])
        writer.writeheader()
        writer.writerows(records)

    print(f"[SUCCESS] Exported genuine RAGAS and IR metrics to {out_path}")
    summary = {
        "ragas_mode": ragas_mode,
        "baseline_precision": b_avg_p,
        "agentic_precision": a_avg_p,
        "baseline_recall": b_avg_r,
        "agentic_recall": a_avg_r,
        "baseline_faithfulness": b_avg_f,
        "agentic_faithfulness": a_avg_f,
        "baseline_relevancy": b_avg_rel,
        "agentic_relevancy": a_avg_rel,
        "baseline_mrr": b_avg_mrr,
        "agentic_mrr": a_avg_mrr,
        "baseline_precision_at_4": b_avg_ir_p,
        "agentic_precision_at_4": a_avg_ir_p,
        "baseline_recall_at_4": b_avg_ir_r,
        "agentic_recall_at_4": a_avg_ir_r,
        "baseline_ndcg_at_4": b_avg_ndcg,
        "agentic_ndcg_at_4": a_avg_ndcg,
    }
    enforce_quality_gate(
        summary,
        min_faithfulness=min_faithfulness,
        min_context_recall=min_context_recall,
    )
    return summary


def main(argv: Optional[List[str]] = None) -> Dict[str, Any]:
    parser = argparse.ArgumentParser(description="Run throttled Ragas & IR evaluation benchmark.")
    parser.add_argument("--golden-dataset", default="data/golden_eval_25.json")
    parser.add_argument("--output-csv", default="eval/benchmark_results.csv")
    parser.add_argument("--sample-size", type=int, default=25)
    parser.add_argument("--cooldown", type=float, default=2.0)
    parser.add_argument("--min-faithfulness", type=float, default=None)
    parser.add_argument("--min-context-recall", type=float, default=None)
    args = parser.parse_args(argv)
    return run_benchmark(
        golden_dataset_path=args.golden_dataset,
        output_csv_path=args.output_csv,
        sample_size=args.sample_size,
        cooldown_seconds=args.cooldown,
        min_faithfulness=args.min_faithfulness,
        min_context_recall=args.min_context_recall,
    )


if __name__ == "__main__":
    main()

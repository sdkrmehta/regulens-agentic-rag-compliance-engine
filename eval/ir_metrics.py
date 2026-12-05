"""Information Retrieval (IR) Evaluation Metrics: Precision@K, Recall@K, MRR, and nDCG@K.

Provides standardized, mathematically rigorous ranking and retrieval metrics for compliance RAG.
"""

import math
from typing import List, Dict, Any, Optional, Set, Union, Mapping


def _binary_relevance_set(labels: Union[List[str], Set[str], Mapping[str, float]]) -> Set[str]:
    """Return document IDs with positive relevance, respecting graded qrels."""
    if isinstance(labels, Mapping):
        return {str(doc_id) for doc_id, grade in labels.items() if float(grade) > 0}
    return {str(doc_id) for doc_id in labels}


def _validated_grade_map(labels: Mapping[str, float]) -> Dict[str, float]:
    grade_map: Dict[str, float] = {}
    for doc_id, raw_grade in labels.items():
        try:
            grade = float(raw_grade)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid relevance grade for {doc_id!r}: {raw_grade!r}") from exc
        if not math.isfinite(grade) or grade < 0:
            raise ValueError(f"Relevance grades must be finite and non-negative: {doc_id!r}={raw_grade!r}")
        grade_map[str(doc_id)] = grade
    return grade_map


def validate_ir_qrels(
    dataset: List[Dict[str, Any]],
    qrels: Dict[str, Dict[str, Any]],
    known_document_ids: Optional[Set[str]] = None,
) -> None:
    """Validate document-level judgments before any benchmark scoring begins."""
    if not isinstance(qrels, dict):
        raise ValueError("IR qrels must be a JSON object keyed by question_id.")
    question_ids = [str(item.get("question_id", "")) for item in dataset]
    if any(not question_id for question_id in question_ids) or len(question_ids) != len(set(question_ids)):
        raise ValueError("Golden evaluation question IDs must be present and unique.")
    missing = set(question_ids) - set(qrels)
    extra = set(qrels) - set(question_ids)
    if missing or extra:
        raise ValueError(f"IR qrels must exactly cover the golden dataset; missing={sorted(missing)}, extra={sorted(extra)}")

    for question_id in question_ids:
        labels = qrels[question_id]
        if not isinstance(labels, Mapping):
            raise ValueError(f"Qrels for {question_id} must map document IDs to non-negative relevance grades.")
        for document_id, raw_grade in labels.items():
            try:
                grade = float(raw_grade)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid relevance grade for {question_id}/{document_id}: {raw_grade!r}") from exc
            if not math.isfinite(grade) or grade < 0:
                raise ValueError(f"Relevance grade must be finite and non-negative for {question_id}/{document_id}.")
            if known_document_ids is not None and document_id not in known_document_ids:
                raise ValueError(f"Qrels reference unknown regulatory document ID {document_id!r}.")


def calculate_precision_at_k(
    retrieved_doc_ids: List[str],
    ground_truth_doc_ids: Union[List[str], Set[str], Mapping[str, float]],
    k: int = 4
) -> float:
    """
    Calculate Precision@K: Ratio of relevant retrieved documents in top K.
    
    Formula:
        Precision@K = |{d in retrieved[:k] : d in ground_truth}| / k
    """
    if k <= 0:
        return 0.0
    if not retrieved_doc_ids or not ground_truth_doc_ids:
        return 0.0

    gt_set = _binary_relevance_set(ground_truth_doc_ids)
    if not gt_set:
        return 0.0
    top_k = list(dict.fromkeys(retrieved_doc_ids))[:k]
    relevant_retrieved = sum(1 for doc_id in top_k if doc_id in gt_set)
    return round(relevant_retrieved / k, 4)


def calculate_recall_at_k(
    retrieved_doc_ids: List[str],
    ground_truth_doc_ids: Union[List[str], Set[str], Mapping[str, float]],
    k: int = 4
) -> float:
    """
    Calculate Recall@K: Proportion of relevant documents successfully retrieved in top K.
    
    Formula:
        Recall@K = |{d in retrieved[:k] : d in ground_truth}| / |ground_truth|
    """
    if k <= 0 or not ground_truth_doc_ids:
        return 0.0
    if not retrieved_doc_ids:
        return 0.0

    gt_set = _binary_relevance_set(ground_truth_doc_ids)
    if len(gt_set) == 0:
        return 0.0

    top_k = list(dict.fromkeys(retrieved_doc_ids))[:k]
    relevant_retrieved = sum(1 for doc_id in top_k if doc_id in gt_set)
    return round(relevant_retrieved / len(gt_set), 4)


def calculate_reciprocal_rank(
    retrieved_doc_ids: List[str],
    ground_truth_doc_ids: Union[List[str], Set[str], Mapping[str, float]],
    k: Optional[int] = None
) -> float:
    """
    Calculate Reciprocal Rank (RR): Reciprocal of the rank of the first relevant document.
    
    Formula:
        RR = 1 / rank  (if first relevant document is at rank <= k; else 0.0)
    """
    if k is not None and k <= 0:
        return 0.0
    if not retrieved_doc_ids or not ground_truth_doc_ids:
        return 0.0

    gt_set = _binary_relevance_set(ground_truth_doc_ids)
    if not gt_set:
        return 0.0
    ranked = list(dict.fromkeys(retrieved_doc_ids))
    candidates = ranked[:k] if k is not None and k > 0 else ranked

    for rank, doc_id in enumerate(candidates, start=1):
        if doc_id in gt_set:
            return round(1.0 / rank, 4)

    return 0.0


def calculate_dcg_at_k(relevance_scores: List[float], k: int) -> float:
    """
    Compute Discounted Cumulative Gain at rank K.
    
    Formula:
        DCG@K = sum_{i=1}^K (2^{rel_i} - 1) / log2(i + 1)
    """
    dcg = 0.0
    for i, rel in enumerate(relevance_scores[:k], start=1):
        if rel > 0:
            dcg += (2.0 ** rel - 1.0) / math.log2(i + 1)
    return dcg


def calculate_ndcg_at_k(
    retrieved_doc_ids: List[str],
    ground_truth_relevance: Union[List[str], Set[str], Dict[str, float]],
    k: int = 4
) -> float:
    """
    Calculate Normalized Discounted Cumulative Gain at rank K (nDCG@K).
    Supports both binary ground truth (List/Set of doc_ids) and graded relevance (Dict[doc_id, score]).
    
    Formula:
        nDCG@K = DCG@K / IDCG@K
    """
    if k <= 0 or not retrieved_doc_ids or not ground_truth_relevance:
        return 0.0

    # Build relevance map
    if isinstance(ground_truth_relevance, Mapping):
        rel_map = _validated_grade_map(ground_truth_relevance)
        ideal_scores = sorted(rel_map.values(), reverse=True)
    else:
        gt_set = set(ground_truth_relevance)
        rel_map = {doc_id: 1.0 for doc_id in gt_set}
        ideal_scores = [1.0] * len(gt_set)

    # Actual retrieved relevance scores
    unique_retrieved = list(dict.fromkeys(retrieved_doc_ids))
    actual_scores = [rel_map.get(doc_id, 0.0) for doc_id in unique_retrieved[:k]]
    actual_dcg = calculate_dcg_at_k(actual_scores, k)

    # Ideal DCG
    ideal_dcg = calculate_dcg_at_k(ideal_scores, k)

    if ideal_dcg <= 0.0:
        return 0.0

    return round(min(1.0, actual_dcg / ideal_dcg), 4)


def evaluate_retrieval_ranking(
    retrieved_doc_ids: List[str],
    ground_truth_doc_ids: Union[List[str], Set[str], Dict[str, float]],
    k_values: List[int] = [1, 3, 4, 5, 10]
) -> Dict[str, float]:
    """
    Calculate a comprehensive suite of classic IR metrics for a single query.
    """
    metrics: Dict[str, float] = {}
    if isinstance(ground_truth_doc_ids, Mapping):
        relevance = _validated_grade_map(ground_truth_doc_ids)
    else:
        relevance = {str(doc_id): 1.0 for doc_id in set(ground_truth_doc_ids)}
    # A qrel entry with grade 0 is an explicit nonrelevant judgment. Keep the
    # full grade map for nDCG, but use only positive grades for binary metrics.
    gt_set = _binary_relevance_set(relevance)

    metrics["mrr"] = calculate_reciprocal_rank(retrieved_doc_ids, gt_set)

    for k in k_values:
        metrics[f"precision@{k}"] = calculate_precision_at_k(retrieved_doc_ids, gt_set, k=k)
        metrics[f"recall@{k}"] = calculate_recall_at_k(retrieved_doc_ids, gt_set, k=k)
        metrics[f"ndcg@{k}"] = calculate_ndcg_at_k(retrieved_doc_ids, relevance, k=k)

    return metrics


def calculate_ir_metrics_for_eval(
    retrieved_documents: List[Dict[str, Any]],
    expected_circular: Optional[str] = None,
    expected_clause: Optional[str] = None,
    expected_parent_ids: Optional[List[str]] = None,
    expected_doc_ids: Optional[Dict[str, float]] = None,
    k: int = 4
) -> Dict[str, float]:
    """
    Evaluate retrieved documents against golden benchmark expectation.
    Matches either by explicit expected_parent_ids, or semantic matching on expected circular & clause.
    """
    retrieved_ids = list(dict.fromkeys(d.get("parent_id") or d.get("document_id") or f"doc_{idx}" for idx, d in enumerate(retrieved_documents)))

    if expected_doc_ids is not None:
        doc_rank = list(dict.fromkeys(d.get("document_id") or f"doc_{idx}" for idx, d in enumerate(retrieved_documents)))
        grade_map = _validated_grade_map(expected_doc_ids)
        binary_relevance = _binary_relevance_set(grade_map)
        return {
            f"precision@{k}": calculate_precision_at_k(doc_rank, binary_relevance, k=k),
            f"recall@{k}": calculate_recall_at_k(doc_rank, binary_relevance, k=k),
            "mrr": calculate_reciprocal_rank(doc_rank, binary_relevance, k=k),
            f"ndcg@{k}": calculate_ndcg_at_k(doc_rank, grade_map, k=k),
        }
    
    # If explicit parent IDs given:
    if expected_parent_ids is not None:
        gt_set = set(expected_parent_ids)
        return {
            f"precision@{k}": calculate_precision_at_k(retrieved_ids, gt_set, k=k),
            f"recall@{k}": calculate_recall_at_k(retrieved_ids, gt_set, k=k),
            "mrr": calculate_reciprocal_rank(retrieved_ids, gt_set, k=k),
            f"ndcg@{k}": calculate_ndcg_at_k(retrieved_ids, gt_set, k=k),
        }

    raise ValueError(
        "Independent relevance judgments are required; pass expected_doc_ids or expected_parent_ids."
    )

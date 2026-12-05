import pytest

from eval.ir_metrics import (
    calculate_precision_at_k, calculate_recall_at_k,
    calculate_reciprocal_rank, calculate_ndcg_at_k,
    calculate_ir_metrics_for_eval, evaluate_retrieval_ranking, validate_ir_qrels,
)
from src.agent.registry import RegulatoryObligationRegistry


def test_ir_metrics_deduplicate_ranked_documents_and_handle_empty_relevance():
    assert calculate_precision_at_k(["a", "a", "b"], {"a"}, 2) == 0.5
    assert calculate_recall_at_k(["a", "a", "b"], {"a", "b"}, 3) == 1.0
    assert calculate_reciprocal_rank(["x", "a", "a"], {"a"}) == 0.5
    assert calculate_precision_at_k(["a"], set(), 4) == 0.0
    assert calculate_recall_at_k(["a"], set(), 4) == 0.0
    assert calculate_ndcg_at_k(["a"], {}, 4) == 0.0
    assert calculate_reciprocal_rank(["a"], {"a"}, k=0) == 0.0


def test_qrels_cover_golden_dataset_with_document_level_labels():
    import json
    from pathlib import Path
    golden = json.loads(Path("data/golden_eval_25.json").read_text(encoding="utf-8-sig"))
    qrels = json.loads(Path("data/ir_qrels.json").read_text(encoding="utf-8-sig"))
    assert {row["question_id"] for row in golden} == set(qrels)
    assert qrels["Q25"] == {"RBI_DL_2022": 2, "RBI_DL_2025": 1}
    assert all(relevance > 0 for labels in qrels.values() for relevance in labels.values())


def test_ragas_dependency_failure_does_not_emit_approximate_scores(monkeypatch):
    from eval import run_ragas
    monkeypatch.setattr(run_ragas, "_RAGAS_AVAILABLE", False)
    with pytest.raises(RuntimeError, match="RAGAS is required"):
        run_ragas.calculate_genuine_ragas_metrics("q", ["ctx"], "truth", "answer")


def test_benchmark_aborts_without_writing_a_score_file_when_ragas_is_unavailable(monkeypatch, tmp_path):
    from eval import run_ragas
    output_path = tmp_path / "results.csv"
    monkeypatch.setattr(run_ragas, "_RAGAS_AVAILABLE", False)
    with pytest.raises(RuntimeError, match="Pinned RAGAS dependency is unavailable"):
        run_ragas.run_benchmark(output_csv_path=str(output_path))
    assert not output_path.exists()


def test_ragas_runner_calls_framework_with_supported_inputs_and_strict_errors(monkeypatch):
    from eval import run_ragas

    observed = {}

    class Dataset:
        @staticmethod
        def from_dict(data):
            observed["dataset"] = data
            return data

    class Row:
        def to_dict(self):
            return {
                "faithfulness": 0.9, "answer_relevancy": 0.8,
                "context_precision": 0.7, "context_recall": 0.6,
            }

    class Frame:
        iloc = [Row()]

    class Result:
        def to_pandas(self):
            return Frame()

    def evaluate(**kwargs):
        observed["evaluate"] = kwargs
        return Result()

    monkeypatch.setattr(run_ragas, "_RAGAS_AVAILABLE", True)
    monkeypatch.setattr(run_ragas, "_init_ragas_llm_and_embeddings", lambda: None)
    monkeypatch.setattr(run_ragas, "_RAGAS_LLM", object())
    monkeypatch.setattr(run_ragas, "_RAGAS_EMBEDDINGS", object())
    monkeypatch.setattr(run_ragas, "_RAGAS_DATASET_CLS", Dataset)
    monkeypatch.setattr(run_ragas, "_RAGAS_EVALUATE", evaluate)
    monkeypatch.setattr(run_ragas, "_RAGAS_METRICS", {name: object() for name in (
        "faithfulness", "answer_relevancy", "context_precision", "context_recall"
    )})

    scores = run_ragas.calculate_genuine_ragas_metrics("question", [], "ground truth", "answer")
    assert scores["faithfulness"] == 0.9
    assert observed["dataset"]["contexts"] == [[]]
    assert observed["evaluate"]["raise_exceptions"] is True
    assert observed["evaluate"]["show_progress"] is False
    assert observed["evaluate"]["run_config"].max_workers == 2
    assert observed["evaluate"]["run_config"].timeout == 120
    assert observed["evaluate"]["run_config"].max_retries == 5
    assert len(observed["evaluate"]["metrics"]) == 4


def test_ragas_runner_rejects_missing_answer_without_scoring(monkeypatch):
    from eval import run_ragas
    called = []
    monkeypatch.setattr(run_ragas, "_RAGAS_AVAILABLE", True)
    monkeypatch.setattr(run_ragas, "_init_ragas_llm_and_embeddings", lambda: called.append("init"))
    with pytest.raises(ValueError, match="non-empty"):
        run_ragas.calculate_genuine_ragas_metrics("question", [], "ground truth", " ")
    assert called == []


def test_ir_qrels_validation_requires_exact_questions_and_known_source_ids():
    import json
    from pathlib import Path
    golden = json.loads(Path("data/golden_eval_25.json").read_text(encoding="utf-8-sig"))
    qrels = json.loads(Path("data/ir_qrels.json").read_text(encoding="utf-8-sig"))
    registry = json.loads(Path("data/regulatory_registry.json").read_text(encoding="utf-8-sig"))
    known_ids = {item["document_id"] for item in registry["documents"]}
    validate_ir_qrels(golden, qrels, known_ids)
    with pytest.raises(ValueError, match="exactly cover"):
        validate_ir_qrels(golden, {"Q01": qrels["Q01"]}, known_ids)
    with pytest.raises(ValueError, match="unknown regulatory"):
        validate_ir_qrels(golden, {**qrels, "Q01": {"FAKE": 2}}, known_ids)
    with pytest.raises(ValueError, match="non-negative"):
        validate_ir_qrels(golden, {**qrels, "Q01": {"RBI_CYBER_2024": -1}}, known_ids)


def test_ndcg_respects_graded_relevance():
    ideal = calculate_ndcg_at_k(["high", "low"], {"high": 3, "low": 1}, 2)
    reversed_order = calculate_ndcg_at_k(["low", "high"], {"high": 3, "low": 1}, 2)
    assert ideal == 1.0
    assert 0 < reversed_order < ideal


def test_ir_report_requires_independent_qrels_and_uses_grades_for_ndcg():
    docs = [{"document_id": "low"}, {"document_id": "high"}]
    with pytest.raises(ValueError, match="Independent relevance judgments"):
        calculate_ir_metrics_for_eval(docs, expected_circular="RBI", expected_clause="Direction 10")
    result = calculate_ir_metrics_for_eval(
        docs, expected_doc_ids={"high": 3, "low": 1}, k=2
    )
    assert result["precision@2"] == 1.0
    assert result["recall@2"] == 1.0
    assert result["ndcg@2"] < 1.0


def test_zero_and_empty_relevance_grades_are_not_counted_as_relevant():
    qrels = {"irrelevant": 0, "relevant": 2}
    assert calculate_precision_at_k(["irrelevant"], qrels, 1) == 0.0
    assert calculate_recall_at_k(["irrelevant"], qrels, 1) == 0.0
    assert calculate_reciprocal_rank(["irrelevant"], qrels) == 0.0
    assert calculate_ndcg_at_k(["irrelevant"], qrels, 1) == 0.0
    mixed = evaluate_retrieval_ranking(["irrelevant", "relevant"], qrels, k_values=[1, 2])
    assert mixed["mrr"] == 0.5
    assert mixed["precision@1"] == 0.0
    assert mixed["recall@2"] == 1.0
    empty = evaluate_retrieval_ranking(["a", "b"], {"a": 0, "b": 0})
    assert empty["mrr"] == 0.0
    assert all(value == 0.0 for value in empty.values())
    assert calculate_ir_metrics_for_eval([], expected_parent_ids=[], k=4)["ndcg@4"] == 0.0


def test_ir_metrics_reject_invalid_graded_qrels():
    with pytest.raises(ValueError, match="non-negative"):
        calculate_ndcg_at_k(["a"], {"a": -1}, 1)
    with pytest.raises(ValueError, match="finite"):
        calculate_ir_metrics_for_eval([], expected_doc_ids={"a": float("inf")})


def test_official_2025_cooling_off_threshold_and_fee_exception():
    reg = RegulatoryObligationRegistry()
    assert reg.evaluate_clause("14-day loan has a 2-day cooling-off period") is None
    assert reg.evaluate_clause("5-day loan has a 1-day cooling-off period") is None
    assert reg.evaluate_clause("14-day loan has a 6-hour cooling-off period")["status"] == "FAIL"
    assert reg.evaluate_clause("1-day cooling-off; reasonable one-time processing fee disclosed upfront") is None
    assert reg.evaluate_clause("A cooling-off period of one day applies to every tenor") is None
    assert reg.evaluate_clause("A 14-day loan has a cooling-off period but no duration is stated")["status"] == "FAIL"
    assert reg.evaluate_clause("1-day cooling-off subject to a 2% foreclosure penalty")["status"] == "FAIL"


def test_dlg_cap_boundary_and_correct_denominator_description():
    reg = RegulatoryObligationRegistry()
    denominator = "of total amount disbursed out of that loan portfolio"
    assert reg.evaluate_clause(f"DLG cover is exactly 5 percent {denominator}") is None
    assert reg.evaluate_clause(f"DLG cover is exactly five percent {denominator}") is None
    assert reg.evaluate_clause(f"DLG cover is 5.01 percent {denominator}")["status"] == "FAIL"
    assert reg.evaluate_clause("DLG cover is exactly 5 percent of the loan principal")["status"] == "FAIL"
    assert reg.evaluate_clause("DLG cover is exactly 5 percent of total amount disbursed in the underlying loan portfolio")["status"] == "FAIL"
    assert reg.evaluate_clause("DLG cover is exactly 5 percent")["status"] == "FAIL"
    obl = reg.get_obligation("OBL_DL_006")
    assert "total amount disbursed" in obl["statutory_rule"].lower()


def test_contact_restrictions_distinguish_prohibited_access_from_compliant_prohibition():
    reg = RegulatoryObligationRegistry()
    compliant = "The DLA shall not access the borrower's contact list or call logs."
    prohibited = "The DLA may access the borrower's contacts and call logs for profiling."
    assert reg.evaluate_clause(compliant) is None
    assert reg.evaluate_clause(prohibited)["status"] == "FAIL"


def test_compliant_segment_cannot_mask_a_separate_prohibited_action():
    reg = RegulatoryObligationRegistry()
    mixed_clauses = [
        "The DLA shall not access the borrower contact list but may access call logs for profiling.",
        "The RE shall not use a pool account for borrower repayments but repayments are routed through the third-party pool account.",
        "The DLA shall not collect biometric data but may store biometric data on its server.",
        "The KFS shall not be omitted, however the KFS is not required before contract execution.",
    ]
    assert [reg.evaluate_clause(clause)["obligation_id"] for clause in mixed_clauses] == [
        "OBL_DL_001", "OBL_DL_004", "OBL_DL_005", "OBL_DL_007"
    ]


def test_pass_through_biometrics_and_kfs_negation_are_not_false_violations():
    reg = RegulatoryObligationRegistry()
    assert reg.evaluate_clause("The RE shall not use a pool account for borrower repayments.") is None
    assert reg.evaluate_clause("Repayments are routed through a third-party pool account.")["status"] == "FAIL"
    assert reg.evaluate_clause("The DLA shall not collect biometric data.") is None
    assert reg.evaluate_clause("The DLA may retain borrower biometric data on its server.")["status"] == "FAIL"
    assert reg.evaluate_clause("The KFS shall not be omitted before contract execution.") is None
    assert reg.evaluate_clause("The KFS is not required before the loan contract.")["status"] == "FAIL"


def test_penalty_negation_is_local_and_does_not_cancel_a_separate_fee():
    reg = RegulatoryObligationRegistry()
    assert reg.evaluate_clause("1-day cooling-off period. Exit without penalty or foreclosure fee") is None
    mixed = "No foreclosure fee applies; a 3% exit charge applies during cooling-off."
    assert reg.evaluate_clause("1-day cooling-off period. " + mixed)["status"] == "FAIL"
    assert reg.evaluate_clause("1-day cooling-off period. Any foreclosure penalty is not applicable.") is None
    assert reg.evaluate_clause("A reasonable one-time processing fee disclosed upfront may be retained.") is None
    assert reg.evaluate_clause(
        "A 2% foreclosure penalty applies; a reasonable one-time processing fee is disclosed upfront."
    )["status"] == "FAIL"


def test_official_rbi_citation_metadata_has_correct_paragraphs_and_circulars():
    obligations = {o["obligation_id"]: o for o in RegulatoryObligationRegistry().get_all_obligations()}
    assert obligations["OBL_DL_002"]["clause"].startswith("Direction 10")
    assert obligations["OBL_DL_006"]["clause"] == "Direction 23: Cap on DLG"
    assert "18(a)(ii)" in obligations["OBL_KYC_001"]["clause"]
    cyber = obligations["OBL_CYB_001"]
    assert "RBI/DPSS/2024-25/123" in cyber["circular_number"]
    assert "22(4)" in cyber["clause"]
    assert obligations["OBL_CYB_003"]["clause"].endswith("paragraph 27(1): Other Security Measures")
    assert RegulatoryObligationRegistry().evaluate_clause(
        "Payment transactions involving electronic account debits use password-only authentication."
    )["obligation_id"] == "OBL_CYB_003"
    assert RegulatoryObligationRegistry().evaluate_clause(
        "Payment transactions involving electronic account debits use multi-factor authentication."
    ) is None


def test_registry_enforces_kyc_schedule_and_negated_mfa_language():
    reg = RegulatoryObligationRegistry()
    assert reg.evaluate_clause("KYC updates for high-risk customers are performed every 3 years.")["status"] == "FAIL"
    assert reg.evaluate_clause("KYC updates for high-risk customers are performed every 2 years.") is None
    assert reg.evaluate_clause("The low-risk customer KYC update schedule is every 11 years.")["status"] == "FAIL"
    transition = (
        "For low-risk individual customers, the RE shall allow transactions and ensure KYC updation "
        "within one year of its falling due or up to June 30, 2026, whichever is later. "
        "The periodic KYC update schedule is every 11 years for low-risk customers."
    )
    assert reg.evaluate_clause(transition, as_of_date="2026-05-01") is None
    assert reg.evaluate_clause(transition, as_of_date="2026-07-01")["status"] == "FAIL"
    assert reg.evaluate_clause("The PSO shall not use single-factor authentication for payment transactions.") is None
    assert reg.evaluate_clause("The PSO may use single-factor authentication for payment transactions.")["status"] == "FAIL"


def test_pinned_dependencies_import_and_requirements_locked():
    from pathlib import Path
    import pypdf
    import ragas
    from ragas import RunConfig, evaluate
    from eval import run_ragas

    assert ragas.__version__ == "0.4.4"
    assert pypdf.__version__ == "7.0.1"
    assert callable(evaluate)
    assert RunConfig(max_workers=2, timeout=120, max_retries=5).max_workers == 2
    assert run_ragas._RAGAS_AVAILABLE is True

    req_lines = [
        line.strip()
        for line in Path("requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert req_lines
    assert all("==" in line for line in req_lines), f"Unpinned dependency lines: {[l for l in req_lines if '==' not in l]}"


def test_ragas_quality_gate_and_ci_workflow_configuration():
    from pathlib import Path
    from eval.run_ragas import enforce_quality_gate

    enforce_quality_gate(
        {"agentic_faithfulness": 0.90, "agentic_recall": 0.87},
        min_faithfulness=0.88,
        min_context_recall=0.85,
    )
    with pytest.raises(RuntimeError, match="faithfulness"):
        enforce_quality_gate(
            {"agentic_faithfulness": 0.80, "agentic_recall": 0.90},
            min_faithfulness=0.88,
            min_context_recall=0.85,
        )
    with pytest.raises(RuntimeError, match="context_recall"):
        enforce_quality_gate(
            {"agentic_faithfulness": 0.92, "agentic_recall": 0.70},
            min_faithfulness=0.88,
            min_context_recall=0.85,
        )

    ci_text = Path(".github/workflows/ci_eval.yml").read_text(encoding="utf-8")
    assert "eval/run_ragas.py" in ci_text
    assert "--sample-size 5" in ci_text
    assert "--min-faithfulness 0.88" in ci_text
    assert "--min-context-recall 0.85" in ci_text


def test_baseline_rag_handles_empty_hits_without_index_error(monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    from qdrant_client import QdrantClient, models
    import eval.baseline_rag as baseline_module

    client = QdrantClient(":memory:")
    client.recreate_collection(
        collection_name=baseline_module.BASELINE_COLLECTION,
        vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE),
    )
    baseline = baseline_module.NaiveBaselineRAG.__new__(baseline_module.NaiveBaselineRAG)
    baseline.client = client
    baseline.is_indexed = True
    baseline.embed_model = SimpleNamespace(embed=lambda texts: [np.zeros(384, dtype=float) for _ in texts])
    monkeypatch.setattr(baseline_module, "get_llm", lambda *_args, **_kwargs: None)

    result = baseline.query("What is the cooling-off period?", top_k=4)
    assert result["retrieved_contexts"] == []
    assert result["answer"] == "No context found."


def test_groq_model_settings_match_live_supported_defaults():
    from src.config import Settings

    cfg = Settings(_env_file=None)
    assert cfg.FAST_LLM_MODEL == "openai/gpt-oss-20b"
    assert cfg.SYNTHESIS_LLM_MODEL == "openai/gpt-oss-120b"
    assert cfg.RRF_PREFETCH_LIMIT == 15

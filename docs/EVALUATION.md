# Evaluation Protocol and Current Verification Status

## RAGAS evaluation

`eval/run_ragas.py` uses pinned `ragas==0.2.15` and that release's supported `evaluate`, legacy metrics, Hugging Face dataset, LangChain LLM wrapper, and LangChain embeddings wrapper APIs. It evaluates Faithfulness, Answer Relevancy, Context Precision, and Context Recall. Metric exceptions are configured to raise; missing answers, dependencies, credentials, missing metrics, non-finite values, and out-of-range values abort the evaluation. No replacement score is emitted.

## IR evaluation

Document-level qrels are stored separately in `data/ir_qrels.json` and keyed by the golden question IDs in `data/golden_eval_25.json`. Grade 2 means directly relevant, grade 1 means related but not a direct answer, and omitted documents are treated as grade 0. For example, Q25 directly asks about the repealed 2022 rule, while the superseding 2025 Direction receives a lower relatedness grade. Before a run, the evaluator checks exact question coverage, finite non-negative grades, and source IDs against the regulatory registry. The judgments are independent of retrieval rankings, but do not have a second-review/adjudication record and should not be described as independently peer-reviewed. `eval/ir_metrics.py` calculates de-duplicated Precision@K, Recall@K, MRR, and graded nDCG@K. Binary metrics treat only positive grades as relevant; nDCG uses the grades. The CSV contains per-query rows and an aggregate mean row. Empty relevance sets yield zero metrics.

## Score status

The numeric results and latency figures that appeared in earlier versions of this document were produced against an outdated regulatory dataset and a custom evaluation implementation. They are superseded and must not be treated as verified RAGAS or IR results. Those stale rows were removed from `eval/benchmark_results.csv`; it currently contains only the output header. A fresh benchmark has not been run in this checkout: the Python dependencies are not installed and package network access failed. No current evaluation scores are reported here.

Run the benchmark in an environment with the pinned dependencies, configured evaluation credentials, an available indexed corpus, and the required official regulatory sources. Preserve the generated CSV and execution logs as the evidence for any future reported scores.

# Test and verification status

## Commands

Run the complete test suite after installing `requirements.txt`:

```powershell
python -m pytest tests -q
python -m compileall -q src eval frontend scripts tests
docker compose up --build
```

Run the RAGAS and IR benchmark separately only after verifying and indexing the official source corpus:

```powershell
python -m eval.run_ragas
```

The benchmark intentionally aborts when RAGAS, its evaluator dependencies, credentials, or the corpus are unavailable. It does not write substitute scores.

## Verification performed in this checkout (2026-12-05)

- Python compilation & dependency integrity: `requirements.txt` dependencies (`ragas==0.4.4`, `pypdf==7.0.1`, `langfuse==5.2.0`, `fastapi`, `langgraph`, `qdrant-client`, etc.) are installed and pass `pip check`, `py_compile`, and JSON schema checks under Python 3.11.18.
- Deterministic unit and mocked regression suites passed offline via `pytest`:
  - `tests/test_api_and_telemetry.py` (Langfuse 5.2 callback/config gating, FastAPI endpoints, Streamlit AST checks)
  - `tests/test_auditor.py` mocked unit tests + `tests/test_registry_rules.py` (contract decomposition, LLM quote verification/downgrade, obligation rules)
  - `tests/test_verifier.py` offline/mocked tests, `tests/test_citation_e2e.py`, `tests/test_chunker.py`, `tests/test_provenance_integrity.py`
  - `tests/test_infrastructure_regressions.py` and `tests/test_issue_regressions.py` non-vector-store regression checks
- Environment-gated / unrun integration checks in this sandbox:
  - Unmocked `RBIHybridVectorStore` / `EntityScopedSemanticCache` tests when `BAAI/bge-small-en-v1.5` weights are not pre-cached locally.
  - Genuine RAGAS/IR end-to-end benchmark (`eval/run_ragas.py`), which requires Groq API access, an indexed Qdrant collection, and pre-cached ONNX embedding weights.
  - Docker daemon build/runtime tests (`docker compose up --build`) when Docker Desktop daemon / daemon socket access is unavailable.
  - Live RBI HTTPS authenticity verification (`rbi.org.in` outbound HTTP 403/offline block causes fail-closed `UNVERIFIED` / `degraded` status as intended).

No unverified benchmark numbers or live deployment claims are asserted. See `pytest` runs above for exact offline/mocked vs environment-gated scope.

## Regression coverage in the repository

The test modules include cases for historical LangGraph retrieval, cache isolation dimensions, date filtering, citation identity and page provenance, official-source authenticity, obligation boundaries and negation, RAGAS dependency failure, graded IR metrics, alias promotion rollback, active collection metrics, and frontend/Docker configuration. Their execution remains pending the required dependencies and Docker engine.

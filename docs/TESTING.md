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

## Verification performed in this checkout (2026-11-13)

- Python compilation: passed for `src`, `eval`, `frontend`, `scripts`, and `tests` using Python 3.11.18.
- JSON parsing: passed for JSON files under `data/`.
- Dependency-free obligation-registry smoke checks: 11 targeted rule cases passed, covering negation, contact access, one-day cooling-off, DLG threshold/denominator, KYC intervals, and MFA.
- IR helper smoke checks: passed for mandatory qrels and graded nDCG behavior.
- Citation page-span smoke check: passed; a quote extending beyond verified page spans was rejected.
- Official metadata helper smoke check: passed for source dates and a repealed circular reference using controlled fixtures.
- `docker compose config --quiet`: passed using a temporary empty `.env`, which was removed afterwards.
- Full pytest suite: not run. `pytest` is not installed, and no project dependencies could be installed in this environment.
- Genuine RAGAS/IR benchmark: not run. RAGAS and its dependencies are not installed, and the authenticated corpus/index is unavailable.
- Docker deployment/Qdrant integration tests: not run. The Docker CLI is installed, but the Docker engine is unavailable.
- Live RBI authenticity checks: fail closed in this Python runtime because its `_ssl` module is blocked by application control. Official RBI pages were inspected separately, but the application itself could not perform the live checks.

No previous pass totals, benchmark numbers, or deployment outcomes should be interpreted as current verification evidence. In particular, the checked-in processed Markdown snapshots do not satisfy the official content anchors, so regulatory integrity reports false and the indexing script refuses to promote them. Production Qdrant data was not touched.

## Regression coverage in the repository

The test modules include cases for historical LangGraph retrieval, cache isolation dimensions, date filtering, citation identity and page provenance, official-source authenticity, obligation boundaries and negation, RAGAS dependency failure, graded IR metrics, alias promotion rollback, active collection metrics, and frontend/Docker configuration. Their execution remains pending the required dependencies and Docker engine.

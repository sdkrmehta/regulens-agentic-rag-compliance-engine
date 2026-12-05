# 🛡️ ReguLens: Agentic RAG & Financial Compliance Engine

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph_StateGraph-orange.svg)](https://github.com/langchain-ai/langgraph)
[![Qdrant Hybrid RRF](https://img.shields.io/badge/Vector_DB-Qdrant_Hybrid_RRF-red.svg?logo=qdrant&logoColor=white)](https://qdrant.tech/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI_Async-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Frontend-Streamlit_Workstation-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Groq Dual-Model](https://img.shields.io/badge/LLMs-Groq_gpt--oss--120b_%7C_20b-purple.svg)](https://groq.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **Enterprise-Grade Self-Correcting Agentic RAG & Automated Fintech Contract Compliance Auditing System**  
> Built to support research over **Reserve Bank of India (RBI) Master Directions** across KYC, Digital Lending, and Cyber Resilience. Checked-in source SHA-256 hashes and content anchors match [`data/regulatory_registry.json`](data/regulatory_registry.json), while live citation/source verification and corpus indexing fail closed whenever official RBI HTTPS identity checks or PDF page provenance cannot be verified in offline/air-gapped environments.

---

## 📌 Executive Summary & Problem Statement

Financial regulations published by the **Reserve Bank of India (RBI)** govern trillions of rupees across public/private banks, Non-Banking Financial Companies (NBFCs), and digital lending startups. A single statutory compliance violation (such as illegal mobile phone data harvesting, non-compliant cooling-off windows, or delayed cyber crisis escalation) exposes fintech operators to immediate regulatory bans, monetary penalties, and license revocations.

### Why Standard Naive RAG Fails in Financial Compliance:
1. **Multi-Column Table Destruction:** RBI circulars feature dense multi-column compliance matrices (e.g., *V-CIP encryption specifications*, *risk-tiered KYC updation timelines*, *APR calculation formulas*). Standard naive character chunkers (`RecursiveCharacterTextSplitter`) slice tables mid-row, permanently dissociating regulatory thresholds from their column headers.
2. **Acronym Ambiguity & Banking Dialects:** Statutory queries frequently involve cryptic abbreviations (`KFS`, `DLA`, `LSP`, `RE`, `V-CIP`, `OVD`, `CKYCR`). Pure dense embedding search experiences severe semantic drift and retrieval dilution without hybrid lexical scoring and acronym rewriting.
3. **Hallucinated Timelines & Legal Liability:** Generic LLMs routinely fabricate look-up deadlines or reporting timelines. RBI Digital Lending Directions 2025 require at least one cooling-off day for every tenor; unusual incidents must be reported to RBI within six hours under the non-bank PSO cyber Directions, and cybersecurity incidents must also be reported to CERT-In under its applicable reporting rules.
4. **Cache Contamination Across Entity Modifiers:** Semantically similar queries about high-risk and low-risk KYC schedules can have close vector representations. Cache reuse therefore also checks extracted regulatory entities and request filters.

**ReguLens solves these challenges** through a two-tier **Parent-Child Ingestion Engine**, a **Dual-Model Stateful LangGraph State Machine**, deterministic **Python Substring Quote Verification**, and an **Entity-Scoped Semantic Cache**.

---

## 🏛️ System Architecture

ReguLens separates document processing and live query execution into two decoupled, deterministic pipelines:

### 1. Ingestion & Document Processing Pipeline
```mermaid
flowchart TD
    subgraph Ingestion ["Ingestion & Document Processing Pipeline"]
        A["Official RBI Master Directions<br/>(KYC, Digital Lending, Cyber Resilience)"] --> B["Document Parser<br/>(table structure retained; page claims require verified PDF provenance)"]
        B --> C["Two-Tier Structural Chunker<br/>(Parent: 1,500 tokens | Child: 256 tokens)"]
        C --> D[("Local Parent Docstore<br/>data/parent_docstore.json")]
        C --> E["FastEmbed ONNX CPU Engine<br/>Dense: BAAI/bge-small-en-v1.5<br/>Sparse: Qdrant/bm25"]
        E --> F[("Qdrant Hybrid Vector Store<br/>Collection: rbi_compliance_hybrid")]
    end
```

### 2. Stateful Agentic Runtime Graph
```mermaid
flowchart TD
    subgraph Runtime ["Runtime Stateful Agentic Execution Graph"]
        Q["User Regulatory Query / Contract Clause"] --> C1{"Entity-Scoped Semantic Cache<br/>(Cosine >= 0.93 + Entity Guard)"}
        C1 -- "Hit" --> CR["Return previously verified CitedResponse"]
        C1 -- "Miss" --> R["Router Node<br/>(FAST_LLM_MODEL: openai/gpt-oss-20b)"]
        
        R -- "Out of Scope" --> OOS["Out of Scope Fallback"]
        R -- "Compliance QA" --> H["Hybrid Prefetch & Reranker<br/>(Dense + BM25 RRF -> FlashRank Cross-Encoder)"]
        
        H --> G["Batch Grader Node<br/>(Single-Call openai/gpt-oss-20b)"]
        G -- "No Chunks Relevant<br/>(retry_count < 2)" --> RW["Query Rewriter Node<br/>(Acronym Expansion Loop)"]
        RW --> H
        G -- "Max Retries (retry=2)" --> FB["Safe Statutory Fallback"]
        
        G -- "Relevant Chunks (>=1)" --> S["Generator Node<br/>(SYNTHESIS_LLM_MODEL: openai/gpt-oss-120b)"]
        S --> V["Deterministic Quote Verifier<br/>(normalized source quote matching)"]
        V --> WTC["Write-Through Entity Cache"]
        WTC --> RESP["Final Verifiable CitedResponse"]
    end
```

---

## Evaluation status

The golden QA set (`25` items) and separate document-level qrels are maintained in [`data/golden_eval_25.json`](data/golden_eval_25.json) and [`data/ir_qrels.json`](data/ir_qrels.json), paired with pinned `ragas==0.4.4` evaluation in [`eval/run_ragas.py`](eval/run_ragas.py) and IR metrics in [`eval/ir_metrics.py`](eval/ir_metrics.py). No live RAGAS benchmark scores are claimed in this checkout where offline network/weight caches or live Qdrant/Groq evaluation were not executed. See [`docs/EVALUATION.md`](docs/EVALUATION.md).

---

## ⚖️ Module Spotlight: Fintech Contract Clause Auditor

Beyond Q&A, ReguLens includes an automated **Multi-Clause FinTech Contract Compliance Auditor** ([`src/agent/auditor.py`](src/agent/auditor.py)) backed by a version-controlled obligation registry ([`data/regulatory_obligations.json`](data/regulatory_obligations.json)) and deterministic LLM quote verification.

### Real-World Audit Example
**Drafted Agreement Language Submitted:**
> *"The borrower irrevocably consents that the DLA may access phone contacts, call logs, and photo gallery for credit scoring, and agrees to a 1-day cooling-off period subject to a 5% foreclosure fee."*

**Automated Statutory Audit Report Output:**
- **Overall Verdict:** `NON_COMPLIANT` 🚨
- **Decomposed Stipulations Audited:** 2 coupled atomic obligations (both violating RBI Directions — the cooling-off clause remains paired with its exit fee so penalty context is never lost)

| # | Contract Excerpt | Status | Violated Circular & Clause | Verbatim RBI Rule | Mandatory Legal Remediation Rewrite |
| :-: | :--- | :-: | :--- | :--- | :--- |
| **1** | *"The borrower irrevocably consents that the DLA may access phone contacts, call logs, and photo gallery for credit scoring"* | **`FAIL`** | **Reserve Bank of India (Digital Lending) Directions, 2025**<br/>Direction 12(i) (*Collection, usage and sharing of borrower data*) | DLAs are explicitly prohibited from accessing mobile phone resources, including file and media storage, contact lists, phonebooks, call logs, and telephony functions. | Remove all clauses granting access to borrower contacts, call logs, or media files. Limit mobile permissions strictly to one-time camera/microphone/location access for onboarding and KYC with prior explicit consent. |
| **2** | *"a 1-day cooling-off period subject to a 5% foreclosure fee"* | **`FAIL`** | **Reserve Bank of India (Digital Lending) Directions, 2025**<br/>Direction 10(i)-(ii) (*Exit option and processing fee*) | Direction 10(i) allows exit by paying principal and proportionate APR without penalty during cooling-off; under Direction 10(ii), only a reasonable one-time processing fee disclosed upfront in the KFS may be retained. | Remove exit penalties and foreclosure charges; retain only a reasonable one-time processing fee disclosed upfront in the KFS. |

---

## 🚀 Deployment & Local Reproduction Guide

### Option A: Docker Compose (Recommended Local Stack)
Launch the entire multi-service system (`qdrant`, `fastapi-backend`, and `streamlit-frontend`) with pre-cached ONNX weights:

```bash
# 1. Clone repository
git clone https://github.com/sdkrmehta/regulens-agentic-rag-compliance-engine.git
cd regulens-agentic-rag-compliance-engine

# 2. Configure credentials (optional if injected in environment)
cp .env.example .env
# Edit .env with GROQ_API_KEY, plus optional QDRANT_API_KEY and LANGFUSE_* keys

# 3. Launch multi-service stack
docker compose up --build
```

Access the user interfaces:
- **Streamlit Dual-Tab Workstation:** `http://localhost:8501`
- **FastAPI OpenAPI Interactive Docs:** `http://localhost:8000/docs`
- **Qdrant Vector DB Console:** `http://localhost:6333/dashboard`

> **Note on Streamlit / Docker Integration**: `frontend/app.py` operates as an HTTP client targeting `FASTAPI_URL` (with standalone in-process fallback when backend is absent), and `.dockerignore` keeps local `.env`, `.venv/`, `qdrant_storage/`, and scratch artifacts out of container builds.

---

### Option B: Cloud Production Deployment (Free-Tier Stack)
1. **Vector Index (Qdrant Cloud 1GB Free Tier):** Set `QDRANT_URL` and `QDRANT_API_KEY`, ensure live RBI source verification passes, and run `python scripts/index_corpus.py`.
2. **Hugging Face Spaces (Docker SDK):** Deploy using [`Dockerfile`](Dockerfile) and [`start.sh`](start.sh), which launches `uvicorn src.api.main:app --host 127.0.0.1 --port 8000` in the background and `streamlit run frontend/app.py --server.port 7860` in the foreground using pre-cached weights in `/app/.model_cache`.
3. **Streamlit Community Cloud:** Point the app entrypoint to [`frontend/app.py`](frontend/app.py) (configured via [`.streamlit/config.toml`](.streamlit/config.toml)) with `GROQ_API_KEY`, `QDRANT_URL`, `QDRANT_API_KEY`, and optional `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` set in Streamlit Secrets.

---

### Option C: Local Python Environment (PowerShell / Bash)

```bash
# 1. Activate Python 3.11 virtual environment
.\.venv\Scripts\Activate.ps1   # Windows PowerShell
# source .venv/bin/activate    # Linux / macOS

# 2. Install pinned dependencies
pip install -r requirements.txt

# 3. Configure environment
cp .env.example .env
# Set GROQ_API_KEY (and optional LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY) in .env

# 4. Index corpus into Qdrant (requires reachable Qdrant and live official RBI verification)
python scripts/index_corpus.py

# 5. Launch FastAPI backend (omit --reload if Windows AppLocker restricts _multiprocessing)
uvicorn src.api.main:app --host 0.0.0.0 --port 8000

# 6. Launch Streamlit frontend (in a separate terminal)
streamlit run frontend/app.py --server.port 8501
```

---

## 🧪 Comprehensive Test Suite & Quality Gates

All dependencies in `requirements.txt` are locked and verified via `pip check`. Offline/mocked unit and regression suites (`tests/test_api_and_telemetry.py`, `tests/test_auditor.py` mocked cases, `tests/test_registry_rules.py`, `tests/test_verifier.py` offline cases, `tests/test_citation_e2e.py`, `tests/test_chunker.py`, `tests/test_provenance_integrity.py`, and `tests/test_infrastructure_regressions.py`) run and pass without network access; tests requiring uncached `BAAI/bge-small-en-v1.5` weight downloads, live Qdrant, live Groq/Ragas evaluation, or live `rbi.org.in` verification are documented in [`docs/TESTING.md`](docs/TESTING.md).

```bash
# Run full offline/unit regression suite (excluding uncached embedding-model downloads)
pytest tests/ -k "not cache and not gate_assertion_1_cycle_termination and not test_gate_assertion_1_multi_violation_detection and not test_gate_assertion_1_fastapi_endpoint and not test_gate_assertion_2_latency_slas" -v

# Run full suite when weights, Qdrant, and API keys are available
pytest tests/ -v
```

See [`docs/TESTING.md`](docs/TESTING.md) for current verification scope and commands.

---

## 📚 Technical Architecture Documentation

Detailed architectural and engineering documentation is available in [`docs/`](docs/):

| Document | Description |
|---|---|
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | High-level system architecture, dual vector spaces, and decoupled microservices |
| [`docs/INGESTION_PIPELINE.md`](docs/INGESTION_PIPELINE.md) | Docling parser, true page geometry, and hierarchical parent-child chunking |
| [`docs/RETRIEVAL_PIPELINE.md`](docs/RETRIEVAL_PIPELINE.md) | Dense + BM25 RRF fusion ($k=60$), FlashRank cross-encoder, and docstore fallback |
| [`docs/AGENT_WORKFLOW.md`](docs/AGENT_WORKFLOW.md) | LangGraph cyclic state machine, single-call batch grading, and cycle termination |
| [`docs/CITATION_VERIFICATION.md`](docs/CITATION_VERIFICATION.md) | Deterministic 10–25 word substring verification algorithm & risk grading |
| [`docs/REGULATORY_VERSIONING.md`](docs/REGULATORY_VERSIONING.md) | 2025 Digital Lending Directions vs 2022 Guidelines & temporal isolation |
| [`docs/EVALUATION.md`](docs/EVALUATION.md) | RAGAS and independent-qrels IR methodology and current score status |
| [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) | Docker Compose multi-service deployment and resolution of container errors |
| [`docs/TESTING.md`](docs/TESTING.md) | Test commands and current verification status |
| [`docs/FINAL_IMPLEMENTATION_REPORT.md`](docs/FINAL_IMPLEMENTATION_REPORT.md) | Superseded implementation claims and current verification limitations |

To run individual benchmark and ablation profilers:
```bash
# Run Ragas RAG quality benchmark
python eval/run_ragas.py

# Run Sequential Latency & Token Burn Profiler
python eval/latency_benchmark.py
```

---

## Project summary

```markdown
- Provides hybrid dense/sparse retrieval, LangGraph orchestration, a Streamlit frontend, and a structured obligation registry.
- Supports explicit historical retrieval, request-scoped semantic caching, fail-closed citation checks, and alias-based Qdrant indexing.
- Includes contract-audit and evaluation modules. Their production accuracy and benchmark performance require the authenticated source corpus and full test/evaluation runs; neither is claimed as independently validated in this checkout.
```

---

## Retrieval, history, and verification

Parent-child chunking lets retrieval search focused child passages and return their parent sections. Markdown page comments are not accepted as page evidence on their own: the original PDF and a cryptographically verified page map are required. No page maps are currently registered, so citations remain page-null.

Historical mode is carried in LangGraph state and is part of semantic-cache isolation. Cache reuse also requires exact agreement on query type, extracted regulatory entities, category, entity type, effective date, and corpus version. Those guards reduce cross-request reuse risks; they do not establish source authenticity or regulatory correctness by themselves.

---

## 📄 License & Regulatory Disclaimer
This project is licensed under the **MIT License**.  
*Disclaimer: ReguLens is an advanced AI compliance research engine designed for assistive regulatory research and contract auditing. It does not constitute formal legal counsel. All determinations should be ratified by certified compliance officers and legal professionals.*

# Deployment & Production Operations Guide

ReguLens is architected for production deployment via Docker Compose or standalone bare-metal environments. It features pre-cached ONNX models, decoupled client-server microservices, and automated health checks.

---

## 1. Multi-Service Container Architecture

```mermaid
flowchart TD
    Client([User Browser]) -->|Port 8501| Streamlit[regulens-frontend\nStreamlit UI]
    Streamlit -->|Internal HTTP :8000| Backend[regulens-backend\nFastAPI REST API]
    Backend -->|Internal HTTP :6333| Qdrant[regulens-qdrant\nQdrant Hybrid Vector DB]
    
    subgraph Persistent Storage
        QdrantStorage[(qdrant_data Volume\nVector Indexes)]
        ModelCache[(Pre-cached ONNX Models\nFastEmbed & FlashRank)]
    end
    
    Qdrant --> QdrantStorage
    Backend --> ModelCache
```

---

## 2. Docker Compose Deployment

### Services Configuration (`docker-compose.yml`)

1. **`qdrant`**: Pinned Qdrant vector database (`qdrant/qdrant:v1.13.6` built via `Dockerfile.qdrant` with BusyBox `wget` probing `http://127.0.0.1:6333/readyz`) exposing REST (6333) and gRPC (6334) with persistent volume `qdrant_data`.
2. **`fastapi-backend`**: FastAPI REST API container (`regulens-app:3.0.0`) running Uvicorn on port 8000 with an HTTP `/health` check verifying API responsiveness and parent docstore load cleanly in offline/air-gapped environments.
3. **`streamlit-frontend`**: Streamlit compliance workstation (`regulens-app:3.0.0`) on port 8501 with `/_stcore/health` readiness check.

### Quick Start
To launch the complete platform:

```bash
# 1. Optionally create your .env file from the template (env_file is optional in Compose)
cp .env.example .env

# 2. Build and launch all three microservices
docker compose up --build
```

Access the user interfaces:
- **Streamlit Dual-Tab Workstation**: `http://localhost:8501`
- **FastAPI Interactive Swagger Docs**: `http://localhost:8000/docs`
- **Qdrant Vector Web Dashboard**: `http://localhost:6333/dashboard`

---

## 3. Resolving the Streamlit `ModuleNotFoundError: No module named 'src'`

### Root Cause of Legacy Container Error
In the initial prototype, `streamlit-frontend` attempted to directly import Python modules from `src/` inside an isolated container environment where `PYTHONPATH` was not mounted or where `src` was not copied into the runtime image. This produced the fatal runtime crash:
`ModuleNotFoundError: No module named 'src'` at `/app/frontend/app.py`.

### Architectural Resolution
1. **Microservice Decoupling**:
   - `frontend/app.py` was refactored into a pure HTTP client that queries the backend via REST endpoints (`http://fastapi-backend:8000/api/v1/query`, `/api/v1/audit`, `/api/v1/metrics`).
   - The frontend no longer requires direct Python imports of internal retrieval or LLM graph modules.
2. **Path Hardening**:
   - Defensive path resolution was added to `frontend/app.py`:
     ```python
     ROOT_DIR = Path(__file__).resolve().parent.parent
     if str(ROOT_DIR) not in sys.path:
         sys.path.insert(0, str(ROOT_DIR))
     ```
3. **Docker Environment Injection**:
   - Explicit `PYTHONPATH=/app` and `FASTAPI_URL=http://fastapi-backend:8000` were configured in `docker-compose.yml`.

---

## 4. Pre-Cached Weight Dockerfile & Single-Container Cloud Entrypoint

Regulatory compliance engines cannot tolerate download delays or network timeouts when scaling new container replicas.

The `Dockerfile` pins `FASTEMBED_CACHE_PATH`, `HF_HOME`, and `FLASHRANK_CACHE_DIR` to `/app/.model_cache` and pre-caches all embedding and cross-encoder ONNX weights during the container build stage:

```dockerfile
ENV FASTEMBED_CACHE_PATH=/app/.model_cache \
    HF_HOME=/app/.model_cache \
    FLASHRANK_CACHE_DIR=/app/.model_cache \
    HF_HUB_ENABLE_HF_TRANSFER=0

RUN mkdir -p /app/.model_cache && python -c "\
from fastembed import TextEmbedding, SparseTextEmbedding;\
from flashrank import Ranker;\
TextEmbedding(model_name='BAAI/bge-small-en-v1.5', cache_dir='/app/.model_cache');\
SparseTextEmbedding(model_name='Qdrant/bm25', cache_dir='/app/.model_cache');\
Ranker(model_name='ms-marco-MiniLM-L-12-v2', cache_dir='/app/.model_cache');\
print('Pre-cached all ONNX model weights into /app/.model_cache successfully!')\
" && chmod -R a+rX /app/.model_cache
```

This guarantees:
- **Instant Container Boot**: Zero model downloading occurs when the container starts.
- **Air-Gapped & Offline Ready**: Container images retain ONNX weights cleanly; `fastapi-backend` healthcheck checks `/health` (app + docstore readiness) without blocking on external `rbi.org.in` network calls, while `.dockerignore` excludes local `.env`, `.venv/`, and `qdrant_storage/` artifacts.

---

## 5. Local Bare-Metal Execution (Without Docker)

To run the application locally on your workstation using the virtual environment:

### Terminal 1 — Start FastAPI Backend:
```bash
.\.venv\Scripts\Activate.ps1
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

### Terminal 2 — Start Streamlit Frontend:
```bash
.\.venv\Scripts\Activate.ps1
streamlit run frontend/app.py --server.port 8501
```

---

## 6. Health Checks & Monitoring Endpoints

| Endpoint | Method | Purpose | SLA |
|---|---|---|---|
| `/health` | `GET` | Liveness + docstore/Qdrant/configured model check | < 10ms |
| `/ready` | `GET` | Full readiness (docstore, Qdrant, regulatory integrity) | < 50ms |
| `/api/v1/health` | `GET` | API v1 liveness | < 10ms |
| `/api/v1/metrics` | `GET` | Cache hit ratio, active/repealed counts, model & Langfuse status | < 15ms |

---

## 7. Cloud Production Deployment (Free Tier)

### Option A: Qdrant Cloud + Hugging Face Spaces (Docker SDK)
1. Provision a 1GB forever-free cluster on Qdrant Cloud and set `QDRANT_URL` + `QDRANT_API_KEY`.
2. Populate cloud vectors cleanly via `python scripts/index_corpus.py`.
3. Deploy the repository root using [`Dockerfile`](Dockerfile) and [`start.sh`](start.sh): `start.sh` launches `uvicorn src.api.main:app --host 127.0.0.1 --port 8000 &` in the background, waits for `/health`, and starts `streamlit run frontend/app.py --server.port "${PORT:-7860}" --server.address 0.0.0.0 --server.headless true` in the foreground.

### Option B: Streamlit Community Cloud
Deploy [`frontend/app.py`](frontend/app.py) directly with [`.streamlit/config.toml`](.streamlit/config.toml) and configure `GROQ_API_KEY`, `QDRANT_URL`, `QDRANT_API_KEY`, and optional `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` in Secrets (the frontend operates standalone via in-process orchestration when `FASTAPI_URL` is not deployed separately).

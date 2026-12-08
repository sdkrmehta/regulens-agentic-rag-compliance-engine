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
| `/api/v1/live` | `GET` | Lightweight liveness check (zero Qdrant/model/RBI calls) | < 5ms |
| `/health` | `GET` | Liveness + docstore/Qdrant/configured model check | < 10ms |
| `/ready` | `GET` | Full readiness (docstore, Qdrant, regulatory integrity) | < 50ms |
| `/api/v1/health` | `GET` | API v1 liveness | < 10ms |
| `/api/v1/metrics` | `GET` | Cache hit ratio, active/repealed counts, cached integrity, model & Langfuse status | < 15ms |

---

## 7. Cloud Production Deployment (Free Tier)

### Option A: Qdrant Cloud + Hugging Face Spaces (Docker SDK)
1. Provision a 1GB forever-free cluster on Qdrant Cloud and set `QDRANT_URL` + `QDRANT_API_KEY`.
2. Populate cloud vectors cleanly via `python scripts/index_corpus.py`.
3. Deploy the repository root using [`Dockerfile`](Dockerfile) and [`start.sh`](start.sh): `start.sh` launches `uvicorn src.api.main:app --host 127.0.0.1 --port 8000 &` in the background, waits for `/health`, and starts `streamlit run frontend/app.py --server.port "${PORT:-7860}" --server.address 0.0.0.0 --server.headless true` in the foreground.

### Option B: Streamlit Community Cloud
Deploy [`frontend/app.py`](frontend/app.py) directly with [`.streamlit/config.toml`](.streamlit/config.toml) and configure `GROQ_API_KEY`, `QDRANT_URL`, `QDRANT_API_KEY`, and optional `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` in Secrets (the frontend operates standalone via in-process orchestration when `FASTAPI_URL` is not deployed separately).

---

## 8. Split Deployment: Render Frontend + Local Laptop Backend (Cloudflare Tunnel)

This deployment topology hosts **only the lightweight Streamlit UI on Render**, while your **laptop** runs the AI/RAG backend (FastAPI, LangGraph, FastEmbed, FlashRank, Contract Auditor) and Docker Qdrant, connected over an authenticated HTTPS **Cloudflare Named Tunnel**.

```mermaid
flowchart LR
    User([Authorized User Browser]) -->|HTTPS + Cloudflare Access| Render[Render Python Web Service\nStreamlit frontend/app.py\nREMOTE_BACKEND_ONLY=true]
    Render -->|HTTPS + X-API-Key Header| Tunnel[Cloudflare Named Tunnel\napi.your-domain.com]
    Tunnel -->|http://127.0.0.1:8000| FastAPI[Laptop: FastAPI + LangGraph\nFastEmbed + FlashRank]
    FastAPI -->|http://localhost:6333| Qdrant[Laptop: Docker Qdrant\n127.0.0.1:6333]
    FastAPI -->|Outbound HTTPS| Groq[Groq LLM API & Official RBI Checks]
```

### 8.1 Service Type & Why Render Static Sites Will Not Work
- Deploy on Render as a **Python Web Service** (see [`render.yaml`](../render.yaml)), **not** a Static Site.
- Streamlit runs a stateful Python HTTP + WebSocket server and executes `frontend/app.py` server-side on Render; it cannot be served as static HTML/JS assets.

### 8.2 Render Web Service Configuration
Create a **Web Service** on Render connected to your repository (or import `render.yaml`) with:
- **Runtime:** Python 3 (`3.11.x`)
- **Build Command:**
  ```bash
  pip install -r requirements-frontend.txt
  ```
- **Start Command:**
  ```bash
  streamlit run frontend/app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true
  ```
- **Health Check Path:** `/_stcore/health`

[`requirements-frontend.txt`](../requirements-frontend.txt) installs only `streamlit` and `requests` (zero FastEmbed, FlashRank, Qdrant, LangGraph, or Docling dependencies), and [`frontend/app.py`](../frontend/app.py) lazily defers heavy imports when `REMOTE_BACKEND_ONLY=true`.

### 8.3 Environment Variables

#### Render Web Service Environment Variables
| Variable | Value / Example | Purpose |
|---|---|---|
| `REMOTE_BACKEND_ONLY` | `true` | Disables in-process RAG fallback on Render |
| `FASTAPI_URL` | `https://api.your-domain.com` | Public HTTPS hostname of your Cloudflare Tunnel (no trailing slash) |
| `FASTAPI_API_KEY` | `<strong-random-secret>` | Must match local `.env` `FASTAPI_API_KEY` (sent as `X-API-Key`) |
| `BACKEND_HEALTH_TIMEOUT_SECONDS` | `8` | Timeout for `/api/v1/live` and `/api/v1/metrics` |
| `BACKEND_REQUEST_TIMEOUT_SECONDS` | `120` | Timeout for `/api/v1/query` and `/api/v1/audit` |
| `METRICS_CACHE_TTL_SECONDS` | `30` | Caches sidebar metrics in Streamlit session state across reruns |

#### Local Laptop `.env` Variables
Copy [`.env.example`](../.env.example) to `.env` and populate secrets locally (never commit `.env`):
| Variable | Value / Example | Purpose |
|---|---|---|
| `GROQ_API_KEY` | `gsk_...` | Groq LLM inference key |
| `FAST_LLM_MODEL` | `openai/gpt-oss-20b` | Router / batch grader / clause decomposer model |
| `SYNTHESIS_LLM_MODEL` | `openai/gpt-oss-120b` | Synthesis / contract audit model |
| `QDRANT_MODE` | `server` | Enforces explicit Docker Qdrant connection (never silently opens `./qdrant_storage`) |
| `QDRANT_URL` | `http://localhost:6333` | Local Docker Qdrant HTTP endpoint |
| `QDRANT_API_KEY` | *(optional)* | Optional Qdrant server API key |
| `QDRANT_TIMEOUT_SECONDS` | `10` | Qdrant HTTP timeout |
| `QDRANT_CONNECT_RETRIES` | `3` | Retry attempts for container startup delays |
| `QDRANT_CONNECT_RETRY_DELAY_SECONDS` | `1` | Delay between Qdrant startup retries |
| `FASTAPI_REQUIRE_AUTH` | `true` | Fail closed on missing/invalid `X-API-Key` |
| `FASTAPI_API_KEY` | `<same-strong-random-secret>` | Generate with `python -c "import secrets; print(secrets.token_urlsafe(32))"` |
| `CORS_ALLOWED_ORIGINS` | *(empty)* | Leave empty for server-to-server Streamlit; never use `*` |
| `INTEGRITY_CACHE_TTL_SECONDS` | `300` | Caches RBI verification inside `/api/v1/metrics` |

### 8.4 Named Cloudflare Tunnel Setup (Backend Exposure)
1. Install `cloudflared` on your laptop and authenticate:
   ```bash
   cloudflared tunnel login
   ```
2. Create a named tunnel (persists a stable hostname across restarts):
   ```bash
   cloudflared tunnel create regulens-backend
   ```
3. Route a DNS CNAME record to your tunnel:
   ```bash
   cloudflared tunnel route dns regulens-backend api.your-domain.com
   ```
4. Copy [`deploy/cloudflared-config.example.yml`](../deploy/cloudflared-config.example.yml) to `~/.cloudflared/config.yml`, replacing `REPLACE_WITH_TUNNEL_UUID` and `api.your-domain.com`.
   - **Critical security rule:** Only ingress `http://127.0.0.1:8000` (FastAPI). **Never expose Qdrant ports (`6333`, `6334`) or the Qdrant dashboard** through the tunnel.

### 8.5 Protecting the Render Frontend with Cloudflare Access
Because Render `*.onrender.com` URLs are public by default and Streamlit itself has no user login screen, place **Cloudflare Zero Trust Access** in front of your frontend:
1. Add a custom domain (e.g., `regulens.your-domain.com`) to your Render Web Service.
2. Create a **proxied (orange-cloud)** CNAME in Cloudflare DNS pointing `regulens.your-domain.com` -> `<your-render-service>.onrender.com`.
3. Create a Self-Hosted Access Application in Cloudflare Zero Trust using [`deploy/cloudflare-access.example.json`](../deploy/cloudflare-access.example.json) to restrict login to authorized user emails or your identity provider.

### 8.6 Local Laptop Startup Order & Background Scripts Clarification
- **No persistent background worker daemons exist:** ReguLens does not use Celery, Redis, or cron workers. Scripts in `scripts/` (`download_corpus.py`, `index_corpus.py`, `reindex_all.py`, `build_docstore.py`) are **manual one-off CLI ingestion/indexing jobs**.
- **Normal startup order on your laptop:**
  1. Start Qdrant Docker server (bound strictly to `127.0.0.1:6333`):
     ```bash
     docker compose up -d qdrant
     ```
  2. *(First-time setup or corpus updates only)* Run manual ingestion/indexing against Qdrant server:
     ```bash
     python scripts/index_corpus.py
     ```
  3. Start FastAPI bound strictly to localhost (not `0.0.0.0`):
     ```bash
     uvicorn src.api.main:app --host 127.0.0.1 --port 8000
     ```
  4. Start the named Cloudflare Tunnel:
     ```bash
     cloudflared tunnel run regulens-backend
     ```

### 8.7 Availability Limitations & Troubleshooting
- **Laptop dependency:** Because FastAPI, Qdrant, and `cloudflared` run on your laptop, **the Render frontend loses backend functionality whenever your laptop shuts down, sleeps/hibernates, loses internet, or stops any of those three services.** When disconnected, the UI explicitly displays a remote-backend error banner with a retry button rather than running fallback RAG inside Render.
- **Render free-tier spin-down:** Free Render Web Services sleep after ~15 minutes of inactivity and take ~30–60s to wake on the next visit.
- **HTTP `401` / `503` on Render:** Verify `FASTAPI_API_KEY` matches identically on Render and local `.env`, and confirm it is not a placeholder value.
- **Qdrant connection refused on startup:** Ensure `docker compose up -d qdrant` is healthy (`http://127.0.0.1:6333/readyz`) before starting Uvicorn or indexing; in `QDRANT_MODE=server`, FastAPI intentionally fails loudly instead of silently opening `./qdrant_storage`.
- **Timeout errors on long audits:** Increase `BACKEND_REQUEST_TIMEOUT_SECONDS` (e.g. `180`) on Render if multi-clause contract audits over tunnel latency exceed `120s`.

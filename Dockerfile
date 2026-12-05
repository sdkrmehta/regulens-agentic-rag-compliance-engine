# Multi-stage production container with pre-cached ONNX weights
FROM python:3.11-slim

WORKDIR /app

ENV PYTHONPATH=/app \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/app/.model_cache \
    HF_HOME=/app/.model_cache \
    FLASHRANK_CACHE_DIR=/app/.model_cache \
    HF_HUB_ENABLE_HF_TRANSFER=0

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install pinned Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-cache ONNX embedding & reranker model weights directly into /app/.model_cache
RUN mkdir -p /app/.model_cache && python -c "\
from fastembed import TextEmbedding, SparseTextEmbedding;\
from flashrank import Ranker;\
TextEmbedding(model_name='BAAI/bge-small-en-v1.5', cache_dir='/app/.model_cache');\
SparseTextEmbedding(model_name='Qdrant/bm25', cache_dir='/app/.model_cache');\
Ranker(model_name='ms-marco-MiniLM-L-12-v2', cache_dir='/app/.model_cache');\
print('Pre-cached all ONNX model weights into /app/.model_cache successfully!')\
" && chmod -R a+rX /app/.model_cache

# Copy source code, verified data, UI, scripts, and entrypoint
COPY src/ ./src/
COPY data/ ./data/
COPY frontend/ ./frontend/
COPY scripts/ ./scripts/
COPY .streamlit/ ./.streamlit/
COPY start.sh ./start.sh
RUN chmod +x /app/start.sh

EXPOSE 7860 8000 8501

CMD ["./start.sh"]

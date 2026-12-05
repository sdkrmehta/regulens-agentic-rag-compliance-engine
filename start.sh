#!/usr/bin/env sh
set -eu

export PYTHONPATH="${PYTHONPATH:-/app}"
export FASTAPI_URL="${FASTAPI_URL:-http://127.0.0.1:8000}"
STREAMLIT_PORT="${PORT:-${STREAMLIT_SERVER_PORT:-7860}}"

uvicorn src.api.main:app --host 127.0.0.1 --port 8000 &
UVICORN_PID=$!

cleanup() {
    if kill -0 "$UVICORN_PID" 2>/dev/null; then
        kill "$UVICORN_PID" 2>/dev/null || true
    fi
}
trap cleanup INT TERM

# Wait briefly for FastAPI /health before launching Streamlit workstation
i=0
while [ "$i" -lt 30 ]; do
    if python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=1)" >/dev/null 2>&1; then
        break
    fi
    i=$((i + 1))
    sleep 1
done

exec streamlit run frontend/app.py \
    --server.port "$STREAMLIT_PORT" \
    --server.address 0.0.0.0 \
    --server.headless true

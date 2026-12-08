"""Tests for Phase 5: Lightweight Render frontend packaging, configs, and startup."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import requests
import yaml


def test_requirements_frontend_is_minimal_and_excludes_ai_deps():
    req_path = Path("requirements-frontend.txt")
    assert req_path.is_file()
    lines = [
        line.strip().lower()
        for line in req_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert len(lines) == 2
    assert any(line.startswith("streamlit==") for line in lines)
    assert any(line.startswith("requests==") for line in lines)

    forbidden = (
        "fastembed",
        "flashrank",
        "qdrant",
        "langgraph",
        "langchain",
        "docling",
        "fastapi",
        "uvicorn",
        "ragas",
        "datasets",
        "groq",
        "pypdf",
    )
    for line in lines:
        assert not any(bad in line for bad in forbidden), f"Unexpected heavy dependency in requirements-frontend.txt: {line}"


def test_render_yaml_and_cloudflared_configs_are_valid():
    render_data = yaml.safe_load(Path("render.yaml").read_text(encoding="utf-8"))
    services = render_data.get("services", [])
    assert len(services) == 1
    svc = services[0]
    assert svc["type"] == "web"
    assert svc["runtime"] == "python"
    assert svc["buildCommand"] == "pip install -r requirements-frontend.txt"
    assert "streamlit run frontend/app.py" in svc["startCommand"]
    assert "$PORT" in svc["startCommand"]
    assert svc["healthCheckPath"] == "/_stcore/health"

    env_map = {item["key"]: item for item in svc["envVars"]}
    assert env_map["REMOTE_BACKEND_ONLY"]["value"] == "true"
    assert env_map["FASTAPI_URL"]["sync"] is False
    assert env_map["FASTAPI_API_KEY"]["sync"] is False

    cf_data = yaml.safe_load(Path("deploy/cloudflared-config.example.yml").read_text(encoding="utf-8"))
    ingress = cf_data.get("ingress", [])
    assert any(rule.get("service") == "http://127.0.0.1:8000" for rule in ingress)
    assert not any("6333" in str(rule.get("service", "")) or "6334" in str(rule.get("service", "")) for rule in ingress)
    assert ingress[-1]["service"] == "http_status:404"


def test_env_example_and_deployment_docs_cover_split_deployment():
    env_example = Path(".env.example").read_text(encoding="utf-8")
    for key in (
        "GROQ_API_KEY=",
        "QDRANT_MODE=server",
        "QDRANT_URL=http://localhost:6333",
        "FASTAPI_REQUIRE_AUTH=true",
        "FASTAPI_API_KEY=",
        "CORS_ALLOWED_ORIGINS=",
        "REMOTE_BACKEND_ONLY=true",
        "BACKEND_HEALTH_TIMEOUT_SECONDS=8",
        "BACKEND_REQUEST_TIMEOUT_SECONDS=120",
    ):
        assert key in env_example, f"Missing {key} in .env.example"
    assert "gsk_live_" not in env_example

    deploy_doc = Path("docs/DEPLOYMENT.md").read_text(encoding="utf-8")
    for phrase in (
        "pip install -r requirements-frontend.txt",
        "streamlit run frontend/app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true",
        "docker compose up -d qdrant",
        "uvicorn src.api.main:app --host 127.0.0.1 --port 8000",
        "cloudflared tunnel",
        "Python Web Service",
        "Static Site",
        "QDRANT_MODE",
        "X-API-Key",
    ):
        assert phrase in deploy_doc, f"Missing '{phrase}' in docs/DEPLOYMENT.md"


def test_frontend_starts_with_render_port_without_ai_packages(tmp_path):
    repo_root = Path(__file__).resolve().parents[1]
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        free_port = sock.getsockname()[1]

    # Launch Streamlit via Python blocking heavy AI/backend imports via meta_path hook.
    # Note: Streamlit 1.67 itself uses Starlette/Uvicorn internally, so only AI/backend/ingestion deps are blocked.
    launcher = f"""
import sys
from importlib.abc import MetaPathFinder

BLOCKED = {{
    "fastembed", "flashrank", "qdrant_client", "langgraph", "langchain",
    "langchain_core", "langchain_groq", "docling", "fastapi",
    "pydantic_settings", "groq", "ragas", "datasets"
}}

class Blocker(MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        top = fullname.split(".")[0]
        if top in BLOCKED:
            raise ModuleNotFoundError(f"Blocked heavy package in frontend-only test: {{fullname}}")
        return None

sys.meta_path.insert(0, Blocker())
from streamlit.web import cli as stcli
sys.argv = [
    "streamlit", "run", "frontend/app.py",
    "--server.port", "{free_port}",
    "--server.address", "127.0.0.1",
    "--server.headless", "true",
]
sys.exit(stcli.main())
"""
    env = os.environ.copy()
    env["PORT"] = str(free_port)
    env["REMOTE_BACKEND_ONLY"] = "true"
    env["FASTAPI_URL"] = "https://tunnel.example.com"
    env["FASTAPI_API_KEY"] = "test-render-key"
    env["HOME"] = str(tmp_path)
    env["USERPROFILE"] = str(tmp_path)
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"

    proc = subprocess.Popen(
        [sys.executable, "-c", launcher],
        cwd=str(repo_root),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        healthy = False
        deadline = time.monotonic() + 25.0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                out, err = proc.communicate(timeout=5)
                raise AssertionError(f"Streamlit exited early ({proc.returncode}):\nSTDOUT:\n{out}\nSTDERR:\n{err}")
            try:
                resp = requests.get(
                    f"http://127.0.0.1:{free_port}/_stcore/health",
                    timeout=1.0,
                    proxies={"http": None, "https": None},
                )
                if resp.status_code == 200:
                    healthy = True
                    break
            except Exception:
                time.sleep(0.3)
        assert healthy, f"Streamlit did not respond 200 on /_stcore/health port {free_port}"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)

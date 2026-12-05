from pathlib import Path
import ast
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest


def _apply_fake_alias_operations(change_aliases_operations, aliases: dict[str, str]) -> None:
    """Apply Qdrant alias operation wrappers to a mock alias-to-collection mapping."""
    from qdrant_client import models

    for operation in change_aliases_operations:
        if isinstance(operation, models.DeleteAliasOperation):
            aliases.pop(operation.delete_alias.alias_name, None)
        elif isinstance(operation, models.CreateAliasOperation):
            create = operation.create_alias
            aliases[create.alias_name] = create.collection_name
        else:
            raise AssertionError(
                f"Expected DeleteAliasOperation or CreateAliasOperation, got {type(operation).__name__}"
            )


def test_frontend_source_compiles():
    source = Path("frontend/app.py").read_text(encoding="utf-8-sig")
    compile(source, "frontend/app.py", "exec")


def test_dashboard_uses_verified_integrity_and_dynamic_metrics():
    source = Path("frontend/app.py").read_text(encoding="utf-8-sig")
    assert 'requests.get(f"{base_url}/api/v1/metrics"' in source
    assert "verify_regulatory_document_integrity()" in source
    assert '"3.0"' not in source


def test_qdrant_healthcheck_requires_real_http_200_without_curl():
    compose = Path("docker-compose.yml").read_text(encoding="utf-8").split("fastapi-backend:")[0]
    assert "/readyz" in compose and "busybox" in compose and "wget" in compose
    assert "qdrant/qdrant:v1.13.6" in Path("Dockerfile.qdrant").read_text(encoding="utf-8")


def test_readiness_probe_rejects_http_failure_and_recovers():
    state = {"ready": False}
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200 if state["ready"] else 503)
            self.end_headers()
        def log_message(self, *args):
            pass
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}/readyz"
    try:
        with pytest.raises(HTTPError) as error:
            urlopen(url, timeout=1)
        assert error.value.code == 503
        state["ready"] = True
        with urlopen(url, timeout=1) as response:
            assert response.status == 200
    finally:
        server.shutdown()
        server.server_close()


def test_metrics_and_docstore_resolve_after_collection_alias_promotion(tmp_path, monkeypatch):
    from src.retrieval import vector_store

    store = vector_store.RBIHybridVectorStore.__new__(vector_store.RBIHybridVectorStore)
    store._production_collection = "prod"
    store._active_alias = "prod_active"
    active_target = {"name": "prod_v1"}
    store._alias_target = lambda alias: active_target["name"]
    assert store.refresh_active_collection() == "prod_active"
    active_target["name"] = "prod_v2"
    assert store.refresh_active_collection() == "prod_active"

    path = tmp_path / "parents.json"
    path.write_text('{"old": {"text": "old"}}', encoding="utf-8")
    monkeypatch.setattr(vector_store, "_PARENT_DOCSTORE", None)
    first = vector_store.get_parent_docstore(str(path))
    assert "old" in first
    path.write_text('{"new": {"text": "refreshed"}}', encoding="utf-8")
    second = vector_store.get_parent_docstore(str(path))
    assert "new" in second and "old" not in second


def test_metrics_endpoint_refreshes_active_alias_before_counting(monkeypatch):
    from src.api import main as api

    counted = []
    class Store:
        collection_name = "old_physical_collection"
        def refresh_active_collection(self):
            self.collection_name = "prod_active"
            return self.collection_name
    class Client:
        def get_collection(self, name):
            counted.append(name)
            return type("Collection", (), {"points_count": 12})()
    class Cache:
        def get_telemetry(self):
            return {"hits": 0, "misses": 0}

    monkeypatch.setattr(api, "lifespan_state", {
        "client": Client(), "vector_store": Store(), "cache": Cache()
    })
    monkeypatch.setattr(api, "get_parent_docstore", lambda: {"p": {}})
    monkeypatch.setattr(api, "verify_regulatory_document_integrity", lambda: {"all_valid": False})
    metrics = api.get_system_metrics()
    assert counted == ["prod_active"]
    assert metrics["indexed_chunks"] == 12
    assert metrics["indexed_chunks_available"] is True


def test_metrics_expose_qdrant_failure_instead_of_presenting_zero_as_live_count(monkeypatch):
    from src.api import main as api
    class Store:
        def refresh_active_collection(self):
            return "prod_active"
    class Client:
        def get_collection(self, name):
            raise RuntimeError("Qdrant unavailable")
    class Cache:
        def get_telemetry(self):
            return {"hits": 0, "misses": 0}
    monkeypatch.setattr(api, "lifespan_state", {
        "client": Client(), "vector_store": Store(), "cache": Cache()
    })
    monkeypatch.setattr(api, "get_parent_docstore", lambda: {})
    monkeypatch.setattr(api, "verify_regulatory_document_integrity", lambda: {"all_valid": False})
    metrics = api.get_system_metrics()
    assert metrics["indexed_chunks"] == 0
    assert metrics["indexed_chunks_available"] is False


def test_alias_listing_failure_never_falls_back_to_physical_collection():
    from src.retrieval.vector_store import RBIHybridVectorStore

    class Client:
        def get_collection_aliases(self):
            raise RuntimeError("simulated Qdrant alias listing failure")
    store = RBIHybridVectorStore.__new__(RBIHybridVectorStore)
    store.client = Client()
    store._production_collection = "prod"
    store._active_alias = "prod_active"
    store.collection_name = "prod"
    assert store.refresh_active_collection() == "prod_active"


@pytest.mark.parametrize("script_path", ["scripts/index_corpus.py", "scripts/reindex_all.py"])
def test_all_indexing_entrypoints_compensate_docstore_after_persistence_failure(script_path):
    tree = ast.parse(Path(script_path).read_text(encoding="utf-8"), filename=script_path)
    calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "atomic_reindex"
    ]
    assert calls, f"{script_path} must use the guarded atomic indexing workflow"
    assert all(
        any(keyword.arg == "on_rollback" for keyword in call.keywords)
        for call in calls
    ), f"{script_path} must restore docstore state before alias rollback"


def test_indexing_fails_closed_when_regulatory_source_content_is_unverified(monkeypatch):
    from scripts import index_corpus
    monkeypatch.setattr(
        "src.ingestion.integrity.verify_regulatory_document_integrity",
        lambda: {
            "all_valid": False,
            "details": {"RBI_DL_2025": {
                "hash_valid": True, "metadata_valid": True,
                "source_authentic": True, "source_content_valid": False,
                "errors": ["official content anchor mismatch"],
            }},
        },
    )
    with pytest.raises(RuntimeError, match="Refusing to index unverified regulatory sources"):
        index_corpus.main()


def test_atomic_reindex_promotion_failure_preserves_existing_alias_and_docstore(monkeypatch):
    from src.retrieval.vector_store import RBIHybridVectorStore

    class Alias:
        def __init__(self, name, target):
            self.alias_name, self.collection_name = name, target

    class FakeClient:
        def __init__(self):
            self.target = "prod_v1"
        def get_collection_aliases(self):
            return type("Response", (), {"aliases": [Alias("prod_active", self.target)]})()
        def collection_exists(self, name):
            return name == "prod_v1"
        def update_collection_aliases(self, change_aliases_operations):
            raise RuntimeError("simulated promotion fault")
        def delete_collection(self, name):
            pass

    store = RBIHybridVectorStore.__new__(RBIHybridVectorStore)
    store.client = FakeClient()
    store._production_collection = "prod"
    store._active_alias = "prod_active"
    store.collection_name = "prod_active"
    store._alias_target = lambda name: store.client.target
    store.init_collection = lambda **kwargs: None
    store.index_child_chunks = lambda **kwargs: None
    store._count_points_exact = lambda name: 1
    docstore_writes = []
    with pytest.raises(RuntimeError, match="simulated promotion fault"):
        store.atomic_reindex([{"child_id": "c1"}], on_success=lambda: docstore_writes.append(True))
    assert store.client.target == "prod_v1"
    assert docstore_writes == []


def test_parent_docstore_callback_runs_only_after_verified_alias_promotion():
    from src.retrieval.vector_store import RBIHybridVectorStore

    class FakeClient:
        def __init__(self):
            self.target = "prod_v1"
            self.events = []
        def get_collection_aliases(self):
            return type("Response", (), {"aliases": [type("Alias", (), {
                "alias_name": "prod_active", "collection_name": self.target,
            })()]})()
        def collection_exists(self, name):
            return name == "prod_v1"
        def update_collection_aliases(self, change_aliases_operations):
            self.events.append("promote")
            aliases = {"prod_active": self.target} if self.target is not None else {}
            _apply_fake_alias_operations(change_aliases_operations, aliases)
            self.target = aliases.get("prod_active")
        def delete_collection(self, _name):
            pass

    store = RBIHybridVectorStore.__new__(RBIHybridVectorStore)
    store.client = FakeClient()
    store._production_collection = "prod"
    store._active_alias = "prod_active"
    store.collection_name = "prod_active"
    store._alias_target = lambda name: store.client.target if name == "prod_active" else None
    store.init_collection = lambda **_kwargs: store.client.events.append("create_staging")
    store.index_child_chunks = lambda **_kwargs: store.client.events.append("index")
    def count(name):
        store.client.events.append("verify_staging" if name.startswith("prod_staging_") else "verify_alias")
        return 1
    store._count_points_exact = count

    def persist_docstore():
        assert store.client.target.startswith("prod_staging_")
        assert store.client.events[-1] == "verify_alias"
        store.client.events.append("persist_docstore")

    assert store.atomic_reindex([{"child_id": "one"}], on_success=persist_docstore)
    events = store.client.events
    assert events.index("verify_staging") < events.index("promote")
    assert events.index("verify_alias") < events.index("persist_docstore")
    assert store.client.target.startswith("prod_staging_")


def test_exact_count_failure_aborts_before_alias_promotion():
    from src.retrieval.vector_store import RBIHybridVectorStore

    class FakeClient:
        def __init__(self):
            self.target = "prod_v1"
            self.deleted = []
        def get_collection_aliases(self):
            return type("Response", (), {"aliases": [type("Alias", (), {
                "alias_name": "prod_active", "collection_name": self.target,
            })()]})()
        def collection_exists(self, name):
            return name == "prod_v1" or name.startswith("prod_staging_")
        def count(self, **_kwargs):
            raise RuntimeError("count endpoint unavailable")
        def update_collection_aliases(self, _change_aliases_operations=None,
                                      change_aliases_operations=None):
            raise AssertionError("exact count failure must precede alias promotion")
        def delete_collection(self, name):
            self.deleted.append(name)

    store = RBIHybridVectorStore.__new__(RBIHybridVectorStore)
    store.client = FakeClient()
    store._production_collection = "prod"
    store._active_alias = "prod_active"
    store.collection_name = "prod_active"
    store._alias_target = lambda name: store.client.target if name == "prod_active" else None
    store.init_collection = lambda **_kwargs: None
    store.index_child_chunks = lambda **_kwargs: None

    with pytest.raises(RuntimeError, match="Could not verify exact Qdrant point count"):
        store.atomic_reindex([{"child_id": "one"}])
    assert store.client.target == "prod_v1"
    assert any(name.startswith("prod_staging_") for name in store.client.deleted)


def test_alias_change_during_staging_aborts_without_overwriting_concurrent_target():
    from src.retrieval.vector_store import RBIHybridVectorStore

    class FakeClient:
        def __init__(self):
            self.target = "prod_v1"
        def get_collection_aliases(self):
            return type("Response", (), {"aliases": [type("Alias", (), {
                "alias_name": "prod_active", "collection_name": self.target,
            })()]})()
        def collection_exists(self, name):
            return name in {"prod_v1", "prod_v2"}
        def update_collection_aliases(self, _change_collection_aliases_operations=None,
                                      change_aliases_operations=None):
            # Promotion must not be attempted after the conflict is observed.
            raise AssertionError("conflicting alias should abort before mutation")
        def delete_collection(self, _name):
            pass

    store = RBIHybridVectorStore.__new__(RBIHybridVectorStore)
    store.client = FakeClient()
    store._production_collection = "prod"
    store._active_alias = "prod_active"
    store.collection_name = "prod_active"
    store._alias_target = lambda name: store.client.target if name == "prod_active" else None
    store.init_collection = lambda **_kwargs: None
    def index(**_kwargs):
        store.client.target = "prod_v2"
    store.index_child_chunks = index
    store._count_points_exact = lambda _name: 1

    with pytest.raises(RuntimeError, match="changed during staging"):
        store.atomic_reindex([{"child_id": "one"}])
    assert store.client.target == "prod_v2"


@pytest.mark.parametrize("failure_stage", ["index", "validate", "verify_promoted", "docstore"])
def test_atomic_reindex_rolls_back_all_promotion_stages(monkeypatch, failure_stage):
    from src.retrieval.vector_store import RBIHybridVectorStore

    class Alias:
        alias_name = "prod_active"
        collection_name = "prod_v1"

    class FakeClient:
        def __init__(self):
            self.target = "prod_v1"
        def get_collection_aliases(self):
            return type("Response", (), {"aliases": [type("A", (), {"alias_name": "prod_active", "collection_name": self.target})()]})()
        def collection_exists(self, name):
            return name == "prod_v1"
        def update_collection_aliases(self, change_aliases_operations):
            aliases = {"prod_active": self.target} if self.target is not None else {}
            _apply_fake_alias_operations(change_aliases_operations, aliases)
            self.target = aliases.get("prod_active")
        def delete_collection(self, name):
            pass
        def get_collections(self):
            return type("Response", (), {"collections": []})()

    store = RBIHybridVectorStore.__new__(RBIHybridVectorStore)
    store.client = FakeClient()
    store._production_collection = "prod"
    store._active_alias = "prod_active"
    store.collection_name = "prod_active"
    store._alias_target = lambda name: store.client.target if name == "prod_active" else None
    store.init_collection = lambda **kwargs: None
    def index(**kwargs):
        if failure_stage == "index":
            raise RuntimeError("simulated indexing failure")
    store.index_child_chunks = index
    counts = {"alias": 0}
    def count(name):
        if failure_stage == "validate":
            return 0
        if name == "prod_active":
            counts["alias"] += 1
            if failure_stage == "verify_promoted" and counts["alias"] == 1:
                return 0
        return 1
    store._count_points_exact = count
    writes = []
    compensations = []
    def persist():
        if failure_stage == "docstore":
            writes.append("partial")
            raise RuntimeError("simulated docstore persistence failure")
        writes.append("saved")

    def rollback_docstore():
        writes.clear()
        compensations.append("restored")

    with pytest.raises(RuntimeError):
        store.atomic_reindex(
            [{"child_id": "one"}], on_success=persist,
            on_rollback=rollback_docstore,
        )
    assert store.client.target == "prod_v1"
    assert writes == []
    assert compensations == (["restored"] if failure_stage == "docstore" else [])


def test_atomic_reindex_compensation_failure_retains_promoted_collection(monkeypatch):
    from src.retrieval.vector_store import RBIHybridVectorStore

    class FakeClient:
        def __init__(self):
            self.target = "prod_v1"
            self.deleted = []
        def get_collection_aliases(self):
            return type("Response", (), {"aliases": [type("Alias", (), {
                "alias_name": "prod_active", "collection_name": self.target,
            })()]})()
        def collection_exists(self, name):
            return name == "prod_v1"
        def update_collection_aliases(self, change_aliases_operations):
            aliases = {"prod_active": self.target} if self.target is not None else {}
            _apply_fake_alias_operations(change_aliases_operations, aliases)
            self.target = aliases.get("prod_active")
        def delete_collection(self, name):
            self.deleted.append(name)
        def get_collections(self):
            return type("Response", (), {"collections": []})()

    store = RBIHybridVectorStore.__new__(RBIHybridVectorStore)
    store.client = FakeClient()
    store._production_collection = "prod"
    store._active_alias = "prod_active"
    store.collection_name = "prod_active"
    store._alias_target = lambda name: store.client.target if name == "prod_active" else None
    store.init_collection = lambda **_kwargs: None
    store.index_child_chunks = lambda **_kwargs: None
    store._count_points_exact = lambda _name: 1

    with pytest.raises(RuntimeError, match="compensation was unavailable or failed"):
        store.atomic_reindex(
            [{"child_id": "one"}],
            on_success=lambda: (_ for _ in ()).throw(RuntimeError("partial write")),
            on_rollback=lambda: (_ for _ in ()).throw(RuntimeError("restore failed")),
        )
    assert store.client.target.startswith("prod_staging_")
    assert "prod_v1" not in store.client.deleted
    assert store.client.target not in store.client.deleted


def test_custom_target_reindex_does_not_touch_production_alias_or_other_staging(monkeypatch):
    from src.retrieval.vector_store import RBIHybridVectorStore

    class Alias:
        def __init__(self, alias_name, collection_name):
            self.alias_name = alias_name
            self.collection_name = collection_name

    class FakeClient:
        def __init__(self):
            self.aliases = {"prod_active": "prod_v1"}
            self.deleted = []
        def get_collection_aliases(self):
            return type("Response", (), {"aliases": [Alias(k, v) for k, v in self.aliases.items()]})()
        def collection_exists(self, name):
            return name == "prod_v1"
        def update_collection_aliases(self, change_aliases_operations):
            _apply_fake_alias_operations(change_aliases_operations, self.aliases)
        def delete_collection(self, name):
            self.deleted.append(name)
        def get_collections(self):
            names = [
                "test_staging_1_abandoned",
                "test_staging_9999999999_recent",
                "test_staging_concurrent",
            ]
            return type("Response", (), {"collections": [
                type("Collection", (), {"name": name})() for name in names
            ]})()

    store = RBIHybridVectorStore.__new__(RBIHybridVectorStore)
    store.client = FakeClient()
    store._production_collection = "prod"
    store._active_alias = "prod_active"
    store.collection_name = "prod_active"
    store._alias_target = lambda name: store.client.aliases.get(name)
    store.init_collection = lambda **_kwargs: None
    store.index_child_chunks = lambda **_kwargs: None
    store._count_points_exact = lambda _name: 1

    assert store.atomic_reindex([{"child_id": "one"}], target_collection="test")
    assert store.client.aliases["prod_active"] == "prod_v1"
    assert store.client.aliases["test_active"].startswith("test_staging_")
    assert "test_staging_1_abandoned" in store.client.deleted
    assert "test_staging_9999999999_recent" not in store.client.deleted
    assert "test_staging_concurrent" not in store.client.deleted


def test_atomic_reindex_uses_real_qdrant_alias_operations(monkeypatch):
    from qdrant_client import QdrantClient, models
    import src.retrieval.vector_store as vector_store_module

    monkeypatch.setattr(vector_store_module, "_QDRANT_OFFLINE", False)

    store = vector_store_module.RBIHybridVectorStore.__new__(
        vector_store_module.RBIHybridVectorStore
    )
    store.client = QdrantClient(":memory:")
    store._production_collection = "rbi_compliance_hybrid"
    store._active_alias = "rbi_compliance_hybrid_active"
    store.collection_name = "rbi_compliance_hybrid_active"
    store.docstore = {}
    store.embed_texts = lambda texts, batch_size=64: (
        [[0.1] + [0.0] * 383 for _ in texts],
        [models.SparseVector(indices=[1], values=[1.0]) for _ in texts],
    )

    chunks_v1 = [
        {
            "child_id": "c_v1_1",
            "parent_id": "p_v1",
            "document_id": "RBI_KYC_2025",
            "text": "Initial KYC verification requirement.",
            "circular_name": "KYC Master Direction",
            "doc_category": "kyc",
            "document_status": "ACTIVE",
            "effective_date": "2025-01-01",
        }
    ]
    assert store.atomic_reindex(chunks_v1)

    aliases_v1 = {a.alias_name: a.collection_name for a in store.client.get_aliases().aliases}
    first_target = aliases_v1["rbi_compliance_hybrid_active"]
    assert first_target.startswith("rbi_compliance_hybrid_staging_")
    assert store.refresh_active_collection() == "rbi_compliance_hybrid_active"
    assert store.client.count("rbi_compliance_hybrid_active", exact=True).count == 1

    chunks_v2 = [
        {
            "child_id": "c_v2_1",
            "parent_id": "p_v2_a",
            "document_id": "RBI_KYC_2025",
            "text": "Updated KYC customer due diligence clause A.",
            "circular_name": "KYC Master Direction",
            "doc_category": "kyc",
            "document_status": "ACTIVE",
            "effective_date": "2025-01-01",
        },
        {
            "child_id": "c_v2_2",
            "parent_id": "p_v2_b",
            "document_id": "RBI_KYC_2025",
            "text": "Updated KYC periodic updation clause B.",
            "circular_name": "KYC Master Direction",
            "doc_category": "kyc",
            "document_status": "ACTIVE",
            "effective_date": "2025-01-01",
        },
    ]
    assert store.atomic_reindex(chunks_v2)

    aliases_v2 = {a.alias_name: a.collection_name for a in store.client.get_aliases().aliases}
    second_target = aliases_v2["rbi_compliance_hybrid_active"]
    assert second_target != first_target
    assert store.refresh_active_collection() == "rbi_compliance_hybrid_active"
    assert store.client.count("rbi_compliance_hybrid_active", exact=True).count == 2

    fake_docstore = {
        c["parent_id"]: {
            "parent_id": c["parent_id"],
            "document_id": c["document_id"],
            "text": c["text"],
            "circular_name": c["circular_name"],
            "doc_category": c["doc_category"],
            "document_status": c["document_status"],
            "effective_date": c["effective_date"],
            "page_number": 1,
        }
        for c in chunks_v2
    }
    monkeypatch.setattr(vector_store_module, "get_parent_docstore", lambda: fake_docstore)
    results = store.hybrid_search("KYC requirement", top_k=5)
    assert {item["parent_id"] for item in results} == {"p_v2_a", "p_v2_b"}

    with pytest.raises(RuntimeError, match="docstore write failed"):
        store.atomic_reindex(
            chunks_v1,
            on_success=lambda: (_ for _ in ()).throw(RuntimeError("docstore write failed")),
            on_rollback=lambda: None,
        )
    aliases_after_rollback = {a.alias_name: a.collection_name for a in store.client.get_aliases().aliases}
    assert aliases_after_rollback["rbi_compliance_hybrid_active"] == second_target
    assert store.client.count("rbi_compliance_hybrid_active", exact=True).count == 2


def test_rrf_prefetch_limit_matches_blueprint_default(monkeypatch):
    from src.config import Settings, settings
    import src.retrieval.vector_store as vector_store_module

    assert Settings().RRF_PREFETCH_LIMIT == 15
    assert settings.RRF_PREFETCH_LIMIT == 15

    captured = {}

    class StubReranker:
        def __init__(self, top_k=None):
            captured["rerank_top_k"] = top_k

        def rerank(self, query, parent_documents, top_k=None):
            return parent_documents

    store = vector_store_module.RBIHybridVectorStore.__new__(
        vector_store_module.RBIHybridVectorStore
    )
    monkeypatch.setattr(
        store,
        "hybrid_search",
        lambda **kwargs: captured.setdefault("prefetch_top_k", kwargs["top_k"]) and [] or [],
    )
    monkeypatch.setattr(vector_store_module, "FlashRankReranker", StubReranker)

    store.hybrid_search_and_rerank("digital lending KFS", top_k=5)
    assert captured["prefetch_top_k"] == 15
    assert captured["rerank_top_k"] == 5


def test_dockerfile_start_sh_and_dockerignore_contracts():
    dockerfile = Path("Dockerfile").read_text(encoding="utf-8")
    assert "FASTEMBED_CACHE_PATH=/app/.model_cache" in dockerfile
    assert "HF_HOME=/app/.model_cache" in dockerfile
    assert "FLASHRANK_CACHE_DIR=/app/.model_cache" in dockerfile
    assert "cache_dir='/app/.model_cache'" in dockerfile
    assert "COPY start.sh ./start.sh" in dockerfile
    assert "chmod +x /app/start.sh" in dockerfile
    assert "EXPOSE 7860 8000 8501" in dockerfile
    assert 'CMD ["./start.sh"]' in dockerfile

    start_sh_bytes = Path("start.sh").read_bytes()
    assert b"\r\n" not in start_sh_bytes
    start_sh = start_sh_bytes.decode("utf-8")
    assert "uvicorn src.api.main:app --host 127.0.0.1 --port 8000" in start_sh
    assert "streamlit run frontend/app.py" in start_sh
    assert "7860" in start_sh

    dockerignore = Path(".dockerignore").read_text(encoding="utf-8")
    for required_ignore in (".env", ".venv/", "qdrant_storage/", "*.pdf"):
        assert required_ignore in dockerignore

    streamlit_cfg = Path(".streamlit/config.toml").read_text(encoding="utf-8")
    assert "headless = true" in streamlit_cfg


def test_docker_compose_yaml_and_healthcheck_contracts():
    import yaml

    data = yaml.safe_load(Path("docker-compose.yml").read_text(encoding="utf-8"))
    services = data.get("services", {})
    assert {"qdrant", "fastapi-backend", "streamlit-frontend"}.issubset(services)

    backend = services["fastapi-backend"]
    frontend = services["streamlit-frontend"]
    assert backend["image"] == frontend["image"] == "regulens-app:3.0.0"
    assert backend["env_file"] == [{"path": ".env", "required": False}]
    assert frontend["env_file"] == [{"path": ".env", "required": False}]
    assert "http://127.0.0.1:8000/health" in " ".join(backend["healthcheck"]["test"])
    assert "FASTEMBED_CACHE_PATH=/app/.model_cache" in backend["environment"]
    assert "FASTEMBED_CACHE_PATH=/app/.model_cache" in frontend["environment"]


def test_reranker_cache_dir_resolves_from_repo_root(monkeypatch, tmp_path):
    from src.retrieval import reranker

    captured = {}

    class _FakeRanker:
        def __init__(self, model_name, cache_dir):
            captured["model_name"] = model_name
            captured["cache_dir"] = cache_dir

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(reranker, "_RANKER", None)
    monkeypatch.delenv("FLASHRANK_CACHE_DIR", raising=False)
    monkeypatch.setattr(reranker, "Ranker", _FakeRanker)

    reranker.get_ranker()
    assert Path(captured["cache_dir"]) == reranker.ROOT_DIR / ".model_cache"

    monkeypatch.setattr(reranker, "_RANKER", None)
    monkeypatch.setenv("FLASHRANK_CACHE_DIR", str(tmp_path / "custom_cache"))
    reranker.get_ranker()
    assert captured["cache_dir"] == str(tmp_path / "custom_cache")

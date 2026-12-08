"""Hybrid Vector Engine combining Dense (bge-small-en-v1.5) and Sparse (BM25) with Metadata Filtering."""

import atexit
import json
import hashlib
import logging
import os
import re
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from urllib.parse import urlparse

from fastembed import TextEmbedding, SparseTextEmbedding
from qdrant_client import QdrantClient, models

from src.config import settings
from src.query_scope import parse_effective_date, resolve_historical_mode
from src.retrieval.reranker import FlashRankReranker

logger = logging.getLogger(__name__)

# Global singletons for in-memory caching
_DENSE_MODEL: Optional[TextEmbedding] = None
_SPARSE_MODEL: Optional[SparseTextEmbedding] = None
_PARENT_DOCSTORE: Optional[Dict[str, Dict[str, Any]]] = None
_PARENT_DOCSTORE_PATH: Optional[str] = None
_PARENT_DOCSTORE_MTIME_NS: Optional[int] = None
_REGULATORY_REGISTRY_MAP: Optional[Dict[str, Dict[str, Any]]] = None
_QDRANT_CLIENT: Optional[QdrantClient] = None
_QDRANT_CLIENT_CONFIG: Optional[Tuple[Any, ...]] = None
_QDRANT_CLIENT_GUARD = threading.Lock()
_EMBEDDED_LOCK_FD: Optional[int] = None
_EMBEDDED_LOCK_PATH: Optional[str] = None
_QDRANT_OFFLINE: bool = False
_ATOMIC_REINDEX_LOCKS: Dict[str, threading.Lock] = {}
_ATOMIC_REINDEX_LOCKS_GUARD = threading.Lock()
_STALE_STAGING_GRACE_SECONDS = 24 * 60 * 60


class QdrantConnectionError(RuntimeError):
    """Raised when connecting to Qdrant fails or configuration is invalid."""


class QdrantAuthenticationError(QdrantConnectionError):
    """Raised when Qdrant rejects the configured API key."""


class QdrantEmbeddedLockError(QdrantConnectionError):
    """Raised when embedded Qdrant storage is already locked by another process."""


@contextmanager
def _cross_process_reindex_lock(alias_name: str):
    """Coordinate reindexers that share the mounted project data directory."""
    lock_dir = Path(__file__).resolve().parents[2] / "data" / ".reindex_locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_name = hashlib.sha256(alias_name.encode("utf-8")).hexdigest()[:24] + ".lock"
    descriptor = os.open(lock_dir / lock_name, os.O_CREAT | os.O_RDWR, 0o600)
    acquired = False
    try:
        if os.fstat(descriptor).st_size == 0:
            os.write(descriptor, b"\0")
        os.lseek(descriptor, 0, os.SEEK_SET)
        if sys.platform == "win32":
            import msvcrt
            deadline = time.monotonic() + 3600
            while True:
                try:
                    msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
                    acquired = True
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Timed out waiting for indexing lock '{alias_name}'.")
                    time.sleep(0.1)
        else:
            import fcntl
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            acquired = True
        yield
    finally:
        if acquired:
            os.lseek(descriptor, 0, os.SEEK_SET)
            if sys.platform == "win32":
                import msvcrt
                msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)
# Tracks whether Qdrant accepted a DATETIME index for effective_date.
# Set to True after a successful DatetimeRange query; set to False on first
# failure so subsequent point-in-time queries use a complete docstore scan,
# avoiding top-k truncation before date filtering.
_QDRANT_DATETIME_INDEX_SUPPORTED: Optional[bool] = None  # None = unknown, True/False = confirmed


def _effective_date_allows(document_effective_date: Optional[str], as_of_date: Optional[str]) -> bool:
    """Fail closed for point-in-time queries when a document date is absent/invalid."""
    if as_of_date is None:
        return True
    try:
        as_of = parse_effective_date(as_of_date)
        document_date = parse_effective_date(document_effective_date)
    except (TypeError, ValueError):
        return False
    if as_of is None or document_date is None:
        return False
    return document_date <= as_of


def _verified_page_number(document_id: Optional[str], page_number: Any, source_text: str = "") -> Optional[int]:
    """Return a page only when this source text is present on the authentic PDF page."""
    if isinstance(page_number, bool) or not isinstance(page_number, int) or page_number <= 0:
        return None
    from src.agent.verifier import verified_page_for_source_text
    return verified_page_for_source_text(document_id, source_text, page_number)


def get_regulatory_registry_map() -> Dict[str, Dict[str, Any]]:
    """Cached lookup of authoritative regulatory circular metadata from data/regulatory_registry.json."""
    global _REGULATORY_REGISTRY_MAP
    if _REGULATORY_REGISTRY_MAP is None:
        reg_path = Path("data/regulatory_registry.json")
        if reg_path.exists():
            try:
                with open(reg_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    _REGULATORY_REGISTRY_MAP = {
                        doc["document_id"]: doc for doc in data.get("documents", [])
                    }
            except Exception:
                _REGULATORY_REGISTRY_MAP = {}
        else:
            _REGULATORY_REGISTRY_MAP = {}
    return _REGULATORY_REGISTRY_MAP


def entity_type_matches(entity_type_query: str, doc_entities: List[str]) -> bool:
    """Check if query entity type matches document regulated entity types."""
    if not entity_type_query:
        return True
    q = entity_type_query.strip().lower()
    # Canonical synonyms & abbreviations
    synonyms_map = {
        "nbfc": ["non-banking financial", "nbfc"],
        "nbfcs": ["non-banking financial", "nbfc"],
        "bank": ["commercial bank", "banks", "bank"],
        "banks": ["commercial bank", "banks", "bank"],
        "commercial bank": ["commercial bank", "banks"],
        "commercial banks": ["commercial bank", "banks"],
        "pso": ["payment system operator", "pso"],
        "psos": ["payment system operator", "pso"],
        "lsp": ["lending service provider", "lsp"],
        "lsps": ["lending service provider", "lsp"],
        "dla": ["digital lending app", "dla"],
        "dlas": ["digital lending app", "dla"],
    }
    targets = synonyms_map.get(q, [q])
    for de in doc_entities:
        de_lower = de.lower()
        if any(t in de_lower for t in targets):
            return True
    return False


def get_dense_model() -> TextEmbedding:
    global _DENSE_MODEL
    if _DENSE_MODEL is None:
        _DENSE_MODEL = TextEmbedding(model_name=settings.DENSE_EMBED_MODEL)
    return _DENSE_MODEL


def get_sparse_model() -> SparseTextEmbedding:
    global _SPARSE_MODEL
    if _SPARSE_MODEL is None:
        _SPARSE_MODEL = SparseTextEmbedding(model_name=settings.SPARSE_EMBED_MODEL)
    return _SPARSE_MODEL


def get_parent_docstore(docstore_path: str = "data/parent_docstore.json") -> Dict[str, Dict[str, Any]]:
    global _PARENT_DOCSTORE, _PARENT_DOCSTORE_PATH, _PARENT_DOCSTORE_MTIME_NS
    path = Path(docstore_path)
    mtime_ns = path.stat().st_mtime_ns if path.exists() else None
    if _PARENT_DOCSTORE is None or _PARENT_DOCSTORE_PATH != str(path) or _PARENT_DOCSTORE_MTIME_NS != mtime_ns:
        if path.exists():
            with open(path, "r", encoding="utf-8-sig") as f:
                loaded = json.load(f)
        else:
            loaded = {}
        _PARENT_DOCSTORE = loaded
        _PARENT_DOCSTORE_PATH = str(path)
        _PARENT_DOCSTORE_MTIME_NS = mtime_ns
    return _PARENT_DOCSTORE


def _sanitize_qdrant_url(url: str) -> str:
    """Return scheme/host/port representation of Qdrant URL without userinfo or query."""
    if not url:
        return "unconfigured"
    parsed = urlparse(url)
    if parsed.scheme and parsed.hostname:
        port_part = f":{parsed.port}" if parsed.port else ""
        return f"{parsed.scheme}://{parsed.hostname}{port_part}"
    return url.split("?", 1)[0].split("#", 1)[0]


def _read_positive_float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
        return value if value > 0.0 else default
    except ValueError:
        return default


def _read_positive_int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
        return value if value >= 1 else default
    except ValueError:
        return default


def get_qdrant_mode() -> str:
    """Return validated Qdrant operating mode ('server' or 'embedded')."""
    raw_mode = os.getenv("QDRANT_MODE")
    if raw_mode is None or not raw_mode.strip():
        raw_mode = getattr(settings, "QDRANT_MODE", "server")
    mode = str(raw_mode).strip().lower()
    if mode not in {"server", "embedded"}:
        raise QdrantConnectionError(
            f"Unsupported QDRANT_MODE='{mode}'. Expected 'server' or 'embedded'."
        )
    return mode


def resolve_qdrant_connection_config() -> Dict[str, Any]:
    """Resolve explicit Qdrant connection configuration from environment and settings."""
    mode = get_qdrant_mode()

    env_url = os.getenv("QDRANT_URL")
    env_host = os.getenv("QDRANT_HOST")
    env_port = os.getenv("QDRANT_PORT")
    if env_url and env_url.strip():
        qdrant_url = env_url.strip().rstrip("/")
    elif env_host and env_host.strip():
        port = _read_positive_int_env("QDRANT_PORT", int(getattr(settings, "QDRANT_PORT", 6333)))
        qdrant_url = f"http://{env_host.strip()}:{port}"
    else:
        qdrant_url = str(getattr(settings, "QDRANT_URL", "http://localhost:6333")).strip().rstrip("/")
        if env_port and env_port.strip() and getattr(settings, "QDRANT_HOST", None):
            port = _read_positive_int_env("QDRANT_PORT", int(getattr(settings, "QDRANT_PORT", 6333)))
            qdrant_url = f"http://{settings.QDRANT_HOST}:{port}"

    env_key = os.getenv("QDRANT_API_KEY")
    if env_key is not None:
        api_key = env_key.strip() or None
    elif settings.QDRANT_API_KEY:
        api_key = settings.QDRANT_API_KEY.get_secret_value().strip() or None
    else:
        api_key = None

    timeout = _read_positive_float_env(
        "QDRANT_TIMEOUT_SECONDS", float(getattr(settings, "QDRANT_TIMEOUT_SECONDS", 10.0))
    )
    retries = _read_positive_int_env(
        "QDRANT_CONNECT_RETRIES", int(getattr(settings, "QDRANT_CONNECT_RETRIES", 3))
    )
    raw_delay = os.getenv("QDRANT_CONNECT_RETRY_DELAY_SECONDS")
    if raw_delay is not None and raw_delay.strip():
        try:
            retry_delay = max(0.0, float(raw_delay.strip()))
        except ValueError:
            retry_delay = float(getattr(settings, "QDRANT_CONNECT_RETRY_DELAY_SECONDS", 1.0))
    else:
        retry_delay = max(0.0, float(getattr(settings, "QDRANT_CONNECT_RETRY_DELAY_SECONDS", 1.0)))

    embedded_path = (
        os.getenv("QDRANT_EMBEDDED_PATH")
        or getattr(settings, "QDRANT_EMBEDDED_PATH", "./qdrant_storage")
    ).strip()

    return {
        "mode": mode,
        "url": qdrant_url,
        "api_key": api_key,
        "timeout": timeout,
        "retries": retries,
        "retry_delay": retry_delay,
        "embedded_path": embedded_path,
    }


def _is_qdrant_auth_error(exc: Exception) -> bool:
    """Detect HTTP 401/403 authentication errors from Qdrant client exceptions."""
    status_code = getattr(exc, "status_code", None)
    if status_code is None:
        status_code = getattr(getattr(exc, "response", None), "status_code", None)
    if status_code in (401, 403):
        return True
    msg = str(exc).lower()
    return any(
        token in msg
        for token in ("401", "403", "unauthorized", "forbidden", "invalid api key", "wrong api key")
    )


def _acquire_embedded_storage_lock(storage_path: Path) -> int:
    """Acquire a non-blocking cross-process advisory lock to prevent embedded DB corruption."""
    lock_file = storage_path / ".embedded.lock"
    fd = os.open(lock_file, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        if os.fstat(fd).st_size == 0:
            os.write(fd, b"\0")
        os.lseek(fd, 0, os.SEEK_SET)
        if sys.platform == "win32":
            import msvcrt
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fd
    except OSError as exc:
        try:
            os.close(fd)
        except OSError:
            pass
        raise QdrantEmbeddedLockError(
            f"Embedded Qdrant storage at '{storage_path}' is already locked by another process. "
            "Concurrent embedded access risks index corruption; use QDRANT_MODE=server with Docker Qdrant instead."
        ) from exc


def _release_embedded_storage_lock_unlocked() -> None:
    global _EMBEDDED_LOCK_FD, _EMBEDDED_LOCK_PATH
    if _EMBEDDED_LOCK_FD is not None:
        try:
            os.lseek(_EMBEDDED_LOCK_FD, 0, os.SEEK_SET)
            if sys.platform == "win32":
                import msvcrt
                msvcrt.locking(_EMBEDDED_LOCK_FD, msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(_EMBEDDED_LOCK_FD, fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            os.close(_EMBEDDED_LOCK_FD)
        except OSError:
            pass
        _EMBEDDED_LOCK_FD = None
        _EMBEDDED_LOCK_PATH = None


def _reset_qdrant_client_unlocked() -> None:
    global _QDRANT_CLIENT, _QDRANT_CLIENT_CONFIG
    if _QDRANT_CLIENT is not None:
        close_fn = getattr(_QDRANT_CLIENT, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass
        _QDRANT_CLIENT = None
        _QDRANT_CLIENT_CONFIG = None
    _release_embedded_storage_lock_unlocked()


def reset_qdrant_client() -> None:
    """Close any cached Qdrant client and release embedded storage locks."""
    with _QDRANT_CLIENT_GUARD:
        _reset_qdrant_client_unlocked()


atexit.register(reset_qdrant_client)


def get_qdrant_client() -> QdrantClient:
    """Return a validated QdrantClient according to explicit QDRANT_MODE ('server' or 'embedded')."""
    global _QDRANT_CLIENT, _QDRANT_CLIENT_CONFIG, _QDRANT_OFFLINE, _EMBEDDED_LOCK_FD, _EMBEDDED_LOCK_PATH
    cfg = resolve_qdrant_connection_config()
    mode = cfg["mode"]
    qdrant_url = cfg["url"]
    api_key = cfg["api_key"]
    timeout = cfg["timeout"]
    retries = cfg["retries"]
    retry_delay = cfg["retry_delay"]
    embedded_path = cfg["embedded_path"]

    resolved_embedded = str(Path(embedded_path).resolve()) if mode == "embedded" else ""
    api_key_digest = hashlib.sha256((api_key or "").encode("utf-8")).hexdigest()
    config_sig = (mode, qdrant_url if mode == "server" else "", api_key_digest, timeout, resolved_embedded)

    with _QDRANT_CLIENT_GUARD:
        if _QDRANT_CLIENT is not None and _QDRANT_CLIENT_CONFIG == config_sig:
            return _QDRANT_CLIENT

        if _QDRANT_CLIENT is not None:
            _reset_qdrant_client_unlocked()

        if mode == "server":
            parsed = urlparse(qdrant_url)
            if parsed.scheme not in {"http", "https"} or not parsed.hostname:
                raise QdrantConnectionError(
                    f"Invalid QDRANT_URL '{_sanitize_qdrant_url(qdrant_url)}' for QDRANT_MODE=server."
                )

            safe_url = _sanitize_qdrant_url(qdrant_url)
            last_exc: Optional[Exception] = None
            for attempt in range(1, retries + 1):
                client: Optional[QdrantClient] = None
                try:
                    client = QdrantClient(
                        url=qdrant_url,
                        api_key=api_key,
                        timeout=timeout,
                        check_compatibility=False,
                    )
                    client.get_collections()
                    _QDRANT_CLIENT = client
                    _QDRANT_CLIENT_CONFIG = config_sig
                    _QDRANT_OFFLINE = False
                    logger.info("Connected to Qdrant server at %s (timeout=%.1fs)", safe_url, timeout)
                    return _QDRANT_CLIENT
                except Exception as exc:
                    if client is not None:
                        try:
                            client.close()
                        except Exception:
                            pass
                    if _is_qdrant_auth_error(exc):
                        raise QdrantAuthenticationError(
                            f"Qdrant server at {safe_url} rejected authentication credentials. "
                            "Verify QDRANT_API_KEY matches your Qdrant configuration."
                        ) from exc
                    last_exc = exc
                    logger.warning(
                        "Qdrant server connection attempt %d/%d to %s failed: %s",
                        attempt,
                        retries,
                        safe_url,
                        exc,
                    )
                    if attempt < retries and retry_delay > 0.0:
                        time.sleep(retry_delay)

            raise QdrantConnectionError(
                f"Failed to connect to Qdrant server at {safe_url} after {retries} attempt(s): {last_exc}. "
                "Start local Docker Qdrant (`docker compose up -d qdrant`) or verify QDRANT_URL. "
                "Silent fallback to embedded ./qdrant_storage is disabled when QDRANT_MODE=server."
            ) from last_exc

        # Explicit QDRANT_MODE=embedded for local single-process development/testing
        storage_path = Path(resolved_embedded)
        storage_path.mkdir(parents=True, exist_ok=True)
        lock_fd = _acquire_embedded_storage_lock(storage_path)
        _EMBEDDED_LOCK_FD = lock_fd
        _EMBEDDED_LOCK_PATH = str(storage_path)
        try:
            client = QdrantClient(path=str(storage_path), check_compatibility=False)
        except Exception as exc:
            _release_embedded_storage_lock_unlocked()
            raise QdrantEmbeddedLockError(
                f"Failed to open embedded Qdrant storage at '{storage_path}': {exc}. "
                "Ensure no other process is accessing this directory or switch to QDRANT_MODE=server."
            ) from exc

        _QDRANT_CLIENT = client
        _QDRANT_CLIENT_CONFIG = config_sig
        _QDRANT_OFFLINE = False
        logger.warning("Qdrant initialized in explicit embedded mode at %s", storage_path)
        return _QDRANT_CLIENT


def _ensure_valid_point_id(raw_id: Any) -> Any:
    """Ensure point ID is a valid integer or UUID string for Qdrant compatibility."""
    if isinstance(raw_id, int):
        return raw_id
    id_str = str(raw_id)
    try:
        _ = uuid.UUID(id_str)
        return id_str
    except Exception:
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, id_str))


class RBIHybridVectorStore:
    def __init__(
        self,
        collection_name: Optional[str] = None,
        client: Optional[QdrantClient] = None,
        docstore_path: str = "data/parent_docstore.json",
    ):
        configured_collection = collection_name or settings.QDRANT_COLLECTION
        self.client = client or get_qdrant_client()
        self._production_collection = configured_collection
        self._active_alias = f"{configured_collection}_active"
        self.collection_name = self._active_alias if self._alias_target(self._active_alias) else configured_collection
        self.dense_model = get_dense_model()
        self.sparse_model = get_sparse_model()
        self.docstore = get_parent_docstore(docstore_path)
        try:
            _ = list(self.dense_model.embed(["warmup"]))
            _ = list(self.sparse_model.embed(["warmup"]))
            from src.retrieval.reranker import get_ranker
            _ = get_ranker()
        except Exception:
            pass

    def _list_aliases(self):
        """List all collection aliases using qdrant-client's 0-arg get_aliases() when present."""
        if callable(getattr(self.client, "get_aliases", None)):
            return self.client.get_aliases().aliases
        return self.client.get_collection_aliases().aliases

    def _alias_target(self, alias_name: str) -> Optional[str]:
        try:
            aliases = self._list_aliases()
            return next((a.collection_name for a in aliases if a.alias_name == alias_name), None)
        except Exception:
            return None

    def refresh_active_collection(self) -> str:
        """Resolve the production alias on every operation without stale fallback.

        If alias listing fails, use the alias name itself. Qdrant will resolve it
        server-side or fail; silently selecting the old physical collection could
        serve stale data after an external promotion.
        """
        try:
            aliases = self._list_aliases()
        except Exception as exc:
            logger.warning("Could not list Qdrant aliases; retaining alias name for server-side resolution: %s", exc)
            self.collection_name = self._active_alias
            return self.collection_name
        active_target = next((a.collection_name for a in aliases if a.alias_name == self._active_alias), None)
        self.collection_name = self._active_alias if active_target else self._production_collection
        return self.collection_name

    def init_collection(self, collection_name: Optional[str] = None, recreate: bool = False):
        """Create collection with dual named vector spaces and payload indexes.

        effective_date is indexed as DATETIME (not KEYWORD) so that DatetimeRange
        queries used in hybrid_search can perform point-in-time filtering correctly.
        All other metadata fields remain KEYWORD indexes for exact-match lookups.
        """
        col = collection_name or self.collection_name
        exists = self.client.collection_exists(col)
        if exists and recreate:
            self.client.delete_collection(col)
            exists = False

        if not exists:
            self.client.create_collection(
                collection_name=col,
                vectors_config={
                    "dense": models.VectorParams(size=384, distance=models.Distance.COSINE)
                },
                sparse_vectors_config={
                    "bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)
                }
            )
            # Keyword payload indexes for exact-match metadata filtering
            for field in [
                "doc_category",
                "circular_name",
                "parent_id",
                "document_id",
                "document_status",
            ]:
                self.client.create_payload_index(
                    collection_name=col,
                    field_name=field,
                    field_schema=models.PayloadSchemaType.KEYWORD
                )

            # DATETIME index for effective_date — required for DatetimeRange range queries.
            # Falls back to KEYWORD on older Qdrant versions that lack datetime indexes.
            try:
                self.client.create_payload_index(
                    collection_name=col,
                    field_name="effective_date",
                    field_schema=models.PayloadSchemaType.DATETIME
                )
                logger.info(f"Created DATETIME payload index for 'effective_date' on '{col}'.")
            except Exception as dt_err:
                logger.warning(
                    f"DATETIME index for 'effective_date' unavailable ({dt_err}). "
                    f"Falling back to KEYWORD index — date-range filtering will use post-query filtering."
                )
                try:
                    self.client.create_payload_index(
                        collection_name=col,
                        field_name="effective_date",
                        field_schema=models.PayloadSchemaType.KEYWORD
                    )
                except Exception:
                    pass  # Collection proceeds without effective_date index

            print(f"[SUCCESS] Initialized hybrid collection '{col}' with dual vector spaces.")

    def embed_texts(self, texts: List[str], batch_size: int = 64) -> Tuple[List[List[float]], List[models.SparseVector]]:
        """Generate dense and sparse embeddings on CPU."""
        dense_generator = self.dense_model.embed(texts, batch_size=batch_size)
        dense_vectors = [vec.tolist() for vec in dense_generator]

        sparse_generator = self.sparse_model.embed(texts, batch_size=batch_size)
        sparse_vectors = [
            models.SparseVector(indices=sv.indices.tolist(), values=sv.values.tolist())
            for sv in sparse_generator
        ]
        return dense_vectors, sparse_vectors

    def _count_points_exact(self, collection_name: str) -> int:
        """Return a verified exact count; never substitute a stale estimate."""
        try:
            result = self.client.count(collection_name=collection_name, exact=True)
            return result.count
        except Exception as exc:
            raise RuntimeError(
                f"Could not verify exact Qdrant point count for '{collection_name}'."
            ) from exc

    def index_child_chunks(
        self,
        child_chunks: List[Dict[str, Any]],
        batch_size: int = 64,
        target_collection: Optional[str] = None
    ):
        """Idempotently index child chunks into specified or default hybrid collection."""
        col = target_collection or self.collection_name
        self.init_collection(collection_name=col, recreate=False)
        total_chunks = len(child_chunks)
        print(f"Indexing {total_chunks} child chunks into '{col}'...")

        for i in range(0, total_chunks, batch_size):
            batch = child_chunks[i:i + batch_size]
            texts = [c["text"] for c in batch]
            dense_vectors, sparse_vectors = self.embed_texts(texts, batch_size=batch_size)

            points = []
            for j, c in enumerate(batch):
                points.append(
                    models.PointStruct(
                        id=_ensure_valid_point_id(c["child_id"]),
                        vector={
                            "dense": dense_vectors[j],
                            "bm25": sparse_vectors[j],
                        },
                        payload={
                            "child_id": c["child_id"],
                            "parent_id": c["parent_id"],
                            "document_id": c.get("document_id", ""),
                            "text": c["text"],
                            "circular_name": c.get("circular_name", ""),
                            "circular_number": c.get("circular_number", ""),
                            "doc_category": c.get("doc_category", ""),
                            "section_clause": c.get("section_clause", ""),
                            "source_location": c.get("source_location", ""),
                            "page_number": c.get("page_number"),
                            "document_status": c.get("document_status", "ACTIVE"),
                            # Qdrant's DATETIME index must receive an ISO date or
                            # null; an empty string is malformed metadata.
                            "effective_date": c.get("effective_date") or None,
                            "document_version": c.get("document_version", "1.0"),
                            "has_table": c.get("has_table", False),
                            "child_index": c.get("child_index", 0),
                        }
                    )
                )

            self.client.upsert(collection_name=col, points=points, wait=True)
            print(f"Upserted points {i + 1} to {min(i + batch_size, total_chunks)} / {total_chunks}")

        print(f"[SUCCESS] Completed indexing of {total_chunks} chunks into '{col}'.")

    def atomic_reindex(
        self,
        child_chunks: List[Dict[str, Any]],
        batch_size: int = 64,
        target_collection: Optional[str] = None,
        on_success: Optional[callable] = None,
        on_rollback: Optional[callable] = None,
    ) -> bool:
        """Serialize reindex calls targeting the same production alias in-process."""
        requested_collection = target_collection or self._production_collection
        base_collection = (
            self._production_collection
            if requested_collection in {self._production_collection, self._active_alias}
            else requested_collection
        )
        alias_name = f"{base_collection}_active"
        with _ATOMIC_REINDEX_LOCKS_GUARD:
            lock = _ATOMIC_REINDEX_LOCKS.setdefault(alias_name, threading.Lock())
        with lock:
            with _cross_process_reindex_lock(alias_name):
                return self._atomic_reindex_locked(
                    child_chunks=child_chunks,
                    batch_size=batch_size,
                    target_collection=target_collection,
                    on_success=on_success,
                    on_rollback=on_rollback,
                )

    def _atomic_reindex_locked(
        self,
        child_chunks: List[Dict[str, Any]],
        batch_size: int = 64,
        target_collection: Optional[str] = None,
        on_success: Optional[callable] = None,
        on_rollback: Optional[callable] = None,
    ) -> bool:
        """Genuinely atomic re-indexing with rollback protection.

        **Two-phase commit guarantee** — the production collection is never modified
        until the staging collection has been fully indexed AND independently
        verified with an exact point count.  Only after verification does the method
        promote staging → production via a Qdrant alias swap (single atomic
        operation on the Qdrant server).  If *any* step fails before the swap the
        production collection is left completely intact.

        Phases
        ------
        1. Create an isolated uniquely named staging collection.
        2. Embed and index all child chunks into staging in batches.
        3. Verify staging point count with ``exact=True`` (not the eventually-
           consistent ``points_count`` estimate).  Raise if count mismatches.
        4. **Atomic alias swap**: update the configured active alias to point at
           the verified staging collection, retaining the previous target for rollback.
        5. Call the optional ``on_success`` callback (e.g. persist the docstore).
        6. Clean up only this run's staging collection after confirming it is not
           an active alias target. Unknown staging collections are not swept,
           because they may belong to a concurrent or recoverable index run.

        Parameters
        ----------
        child_chunks:
            All child chunk dicts to index.
        batch_size:
            Embedding and upsert batch size.
        target_collection:
            Override the production collection namespace. A configured physical
            name or its active alias resolves to the configured production alias.
        on_success:
            Zero-argument callable executed **only** after the index swap is
            confirmed.  Use this to persist the parent docstore so the disk
            file and Qdrant are always in sync.
        on_rollback:
            Compensation for persistence that partially committed before raising.
            If it is absent or fails, the promoted collection is retained for
            recovery rather than switching to an unknown docstore state.
        """
        import uuid
        requested_collection = target_collection or self._production_collection
        # Callers historically pass either the configured physical collection
        # or its active alias. Normalize those to one namespace; a custom target
        # gets its own alias so test/maintenance reindexes cannot promote into
        # the configured production alias accidentally.
        production_collection = (
            self._production_collection
            if requested_collection in {self._production_collection, self._active_alias}
            else requested_collection
        )
        alias_name = f"{production_collection}_active"
        staging_col = f"{production_collection}_staging_{int(time.time())}_{uuid.uuid4().hex}"
        original_collection_name = self.collection_name
        update_instance_alias = production_collection == self._production_collection
        staging_created = False
        expected_count = len(child_chunks)
        if expected_count == 0:
            raise ValueError("Refusing to promote an empty Qdrant corpus.")
        # For destructive alias actions, distinguish an absent alias from an
        # unreadable alias registry. An unreadable registry must stop promotion.
        aliases_before = self._list_aliases()
        previous_alias_target = next(
            (a.collection_name for a in aliases_before if a.alias_name == alias_name), None
        )
        previous_target = previous_alias_target
        if previous_target is None and self.client.collection_exists(production_collection):
            previous_target = production_collection

        def restore_previous_alias():
            current_aliases = self._list_aliases()
            current_target = next(
                (a.collection_name for a in current_aliases if a.alias_name == alias_name), None
            )
            restore_actions = []
            if current_target is not None:
                restore_actions.append(models.DeleteAliasOperation(
                    delete_alias=models.DeleteAlias(alias_name=alias_name)
                ))
            if previous_alias_target is not None:
                restore_actions.append(models.CreateAliasOperation(
                    create_alias=models.CreateAlias(
                        collection_name=previous_alias_target, alias_name=alias_name
                    )
                ))
            elif previous_target is not None:
                # Migrate an existing physical production collection to the
                # active alias when rolling back the first-ever promotion.
                restore_actions.append(models.CreateAliasOperation(
                    create_alias=models.CreateAlias(
                        collection_name=previous_target, alias_name=alias_name
                    )
                ))
            if restore_actions:
                self.client.update_collection_aliases(change_aliases_operations=restore_actions)
            self.collection_name = (
                alias_name if update_instance_alias and previous_target
                else production_collection if update_instance_alias
                else original_collection_name
            )

        try:
            # ── Phase 1: create staging ──────────────────────────────────────
            print(f"[ATOMIC INDEXING] Creating isolated staging collection '{staging_col}'...")
            # Mark it before initialization because collection creation may
            # succeed and a later payload-index step may fail.
            staging_created = True
            self.init_collection(collection_name=staging_col, recreate=True)

            # ── Phase 2: index into staging ──────────────────────────────────
            self.index_child_chunks(
                child_chunks=child_chunks,
                batch_size=batch_size,
                target_collection=staging_col,
            )

            # ── Phase 3: exact verification ───────────────────────────────────
            # Qdrant's points_count is an approximate/stale estimate; use the
            # count API with exact=True to get a guaranteed accurate number.
            actual_count = self._count_points_exact(staging_col)
            if actual_count != expected_count:
                raise RuntimeError(
                    f"[ATOMIC INDEXING] Staging verification FAILED: "
                    f"expected {expected_count} points, found {actual_count}. "
                    f"Production collection '{production_collection}' is preserved intact."
                )
            print(
                f"[ATOMIC INDEXING] Staging verified: {actual_count}/{expected_count} "
                f"points confirmed in '{staging_col}'."
            )

            # Detect a promotion by another process while this corpus was being
            # indexed. Never roll its completed promotion back to our stale view.
            aliases_now = self._list_aliases()
            current_alias_target = next(
                (a.collection_name for a in aliases_now if a.alias_name == alias_name), None
            )
            if current_alias_target != previous_alias_target:
                raise RuntimeError(
                    f"Active alias '{alias_name}' changed during staging; refusing to overwrite "
                    "the concurrent promotion."
                )

            # Qdrant updates aliases atomically server-side. Keep the old concrete
            # collection intact; never recreate or copy over production in place.
            alias_actions = []
            if current_alias_target is not None:
                alias_actions.append(models.DeleteAliasOperation(
                    delete_alias=models.DeleteAlias(alias_name=alias_name)
                ))
            alias_actions.append(models.CreateAliasOperation(
                create_alias=models.CreateAlias(
                    collection_name=staging_col, alias_name=alias_name
                )
            ))
            try:
                self.client.update_collection_aliases(change_aliases_operations=alias_actions)
                if update_instance_alias:
                    self.collection_name = alias_name
                promoted_count = self._count_points_exact(alias_name)
                if promoted_count != expected_count:
                    raise RuntimeError(
                        f"Promoted alias point count mismatch: expected {expected_count}, found {promoted_count}"
                    )
            except Exception as promotion_err:
                try:
                    restore_previous_alias()
                except Exception as rollback_err:
                    # Never delete staging while its alias target is uncertain.
                    logger.critical(
                        "Alias promotion failed and rollback could not be confirmed; "
                        "production/staging collections are retained: %s",
                        rollback_err,
                    )
                    raise RuntimeError(
                        f"Promotion failed ({promotion_err}); rollback also failed ({rollback_err}); "
                        "all collections retained for recovery."
                    ) from promotion_err
                raise RuntimeError(f"Promotion failed; prior alias target restored: {promotion_err}") from promotion_err

            # ── Phase 5: post-success callback (e.g. persist docstore) ───────
            if on_success is not None:
                try:
                    on_success()
                except Exception as cb_err:
                    compensation_succeeded = False
                    if on_rollback is not None:
                        try:
                            on_rollback()
                            compensation_succeeded = True
                        except Exception as compensation_err:
                            logger.critical(
                                "Parent docstore compensation failed after persistence error: %s",
                                compensation_err,
                            )
                    if not compensation_succeeded:
                        # The disk docstore may now be partially written. Keep
                        # the newly promoted corpus and both physical collections
                        # available for recovery; switching back to the old alias
                        # could pair it with an unknown docstore state.
                        raise RuntimeError(
                            f"Docstore persistence failed ({cb_err}) and compensation "
                            "was unavailable or failed; promoted collection retained for recovery."
                        ) from cb_err
                    try:
                        restore_previous_alias()
                    except Exception as rollback_err:
                        logger.critical(
                            "Docstore persistence failed and alias rollback could not be confirmed; "
                            "all collections retained: %s", rollback_err,
                        )
                        raise RuntimeError(
                            f"Docstore persistence failed ({cb_err}); alias rollback also failed "
                            f"({rollback_err}); manual recovery is required."
                        ) from cb_err
                    raise RuntimeError(f"Docstore persistence failed; alias promotion rolled back: {cb_err}") from cb_err

            print(
                f"[ATOMIC INDEXING SUCCESS] {expected_count} chunks live in production '{production_collection}'."
            )
            # The cross-process lock means no cooperating indexer is currently
            # using this namespace. Prune only explicitly timestamped staging
            # collections older than the recovery grace period, and never the
            # alias target. Unknown/legacy names are left untouched.
            try:
                collections = self.client.get_collections().collections
                aliases = self._list_aliases()
                active_target = next(
                    (item.collection_name for item in aliases if item.alias_name == alias_name), None
                )
                stale_before = int(time.time()) - _STALE_STAGING_GRACE_SECONDS
                staging_prefix = f"{production_collection}_staging_"
                for collection in collections:
                    name = collection.name
                    if not name.startswith(staging_prefix) or name == active_target:
                        continue
                    timestamp_token = name[len(staging_prefix):].split("_", 1)[0]
                    if timestamp_token.isdecimal() and int(timestamp_token) < stale_before:
                        self.client.delete_collection(name)
            except Exception as cleanup_err:
                logger.warning("Could not prune confirmed stale staging collections: %s", cleanup_err)
            return True

        except Exception as e:
            logger.error(
                f"[ATOMIC INDEXING FAILED] {e}. "
                f"Production collection '{production_collection}' preserved (staging cleanup follows)."
            )
            raise

        finally:
            # Clean up staging.  At this point either:
            # - success: the active alias points at this staging collection.
            # - failure before swap: production was never modified.
            # - failure during swap: logged above with recovery instructions.
            if staging_created:
                try:
                    # Alias lookup failure is not evidence that the collection is
                    # inactive. Retain staging unless Qdrant confirms it is not live.
                    aliases = self._list_aliases()
                    active_target = next((a.collection_name for a in aliases if a.alias_name == alias_name), None)
                    if active_target != staging_col and self.client.collection_exists(staging_col):
                        self.client.delete_collection(staging_col)
                        logger.debug(f"[ATOMIC INDEXING] Staging collection '{staging_col}' cleaned up.")
                    elif active_target == staging_col:
                        logger.info("Retaining active promoted collection '%s'.", staging_col)
                except Exception as del_err:
                    logger.warning(
                        f"[ATOMIC INDEXING] Could not confirm staging collection "
                        f"'{staging_col}' is inactive; retaining it: {del_err}."
                    )


    def _search_docstore(
        self,
        query: str,
        doc_category: Optional[str] = None,
        document_status: Optional[str] = None,
        historical_mode: bool = False,
        regulator: Optional[str] = None,
        entity_type: Optional[str] = None,
        effective_date: Optional[str] = None,
        top_k: int = 15,
        reg_map: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """Fallback in-memory scoring over parent docstore when Qdrant is offline or yields 0 hits."""
        if reg_map is None:
            reg_map = get_regulatory_registry_map()
        historical_mode = resolve_historical_mode(query, historical_mode)
        try:
            parsed_as_of = parse_effective_date(effective_date)
        except ValueError:
            logger.warning("Rejecting invalid point-in-time date %r", effective_date)
            return []
        effective_date = parsed_as_of.isoformat() if parsed_as_of else None

        stopwords = {
            'what', 'is', 'the', 'in', 'a', 'under', 'for', 'and', 'are', 'with', 'that',
            'from', 'this', 'these', 'those', 'have', 'has', 'had', 'how', 'many',
            'must', 'shall', 'does', 'can', 'may', 'who', 'whom', 'which', 'into',
            'about', 'all', 'any', 'not', 'out', 'between', 'allowed', 'requirements'
        }
        domain_weights = {
            'cooling-off': 15.0, 'cooling': 12.0, 'kfs': 15.0, 'v-cip': 18.0, 'vcip': 18.0,
            'cert-in': 18.0, 'dla': 12.0, 'dlas': 12.0, 'lsp': 10.0, 'dlg': 10.0, 'fldg': 10.0,
            'digital': 6.0, 'lending': 6.0, 'cyber': 6.0, 'resilience': 6.0, 'kyc': 8.0,
            'incident': 10.0, 'reporting': 6.0, 'encryption': 8.0, 'geo-tagging': 10.0,
            'contacts': 25.0, 'contact': 25.0, 'gallery': 25.0, 'photo': 20.0, 'camera': 15.0,
            'mobile': 12.0, 'phone': 12.0, 'phonebooks': 25.0, 'phonebook': 25.0,
            'media': 15.0, 'storage': 10.0, 'prohibition': 15.0, 'prohibited': 15.0,
            'updation': 10.0, 'periodic': 8.0, 'schedule': 6.0
        }
        synonyms = {
            'contacts': ['contact', 'phonebook', 'phonebooks', 'call'],
            'contact': ['contacts', 'phonebook', 'phonebooks'],
            'gallery': ['media', 'storage', 'file', 'photo', 'camera', 'pictures'],
            'photo': ['camera', 'media', 'storage', 'pictures', 'image'],
            'apps': ['app', 'applications', 'dla', 'dlas'],
            'dlas': ['dla', 'digital lending app'],
            'dla': ['dlas', 'digital lending app'],
            'cooling-off': ['look-up', 'cooling', 'tenor'],
            'kfs': ['key fact statement'],
            'v-cip': ['vcip', 'video customer identification process', 'video'],
            'cert-in': ['incident', 'cyber security incident']
        }

        q_lower = query.lower()
        is_dl_q = any(k in q_lower for k in ["digital lending", "dla", "dlas", "kfs", "cooling-off", "look-up", "fldg", "lsp"])
        is_kyc_q = any(k in q_lower for k in ["kyc", "v-cip", "vcip", "cdd", "politically exposed", "periodic updation", "re-kyc"])
        is_cyber_q = any(k in q_lower for k in ["cyber", "cert-in", "incident", "csirt", "soc", "ransomware", "iso 27001"])
        is_hist_q = any(k in q_lower for k in ["2022", "repealed", "historical", "prior", "september 2022", "former"])

        tokens = [t.lower() for t in re.findall(r"[a-zA-Z0-9\-_]+", query) if len(t) > 2 and t.lower() not in stopwords]
        scored_parents = []
        for p_id, p_doc in self.docstore.items():
            doc_id = p_doc.get("document_id", "")
            doc_meta = reg_map.get(doc_id, {})
            doc_regulator = doc_meta.get("regulator", "Reserve Bank of India")
            doc_entities = doc_meta.get("regulated_entity_types", [])

            if not historical_mode:
                if p_doc.get("document_status") in ["SUPERSEDED", "REPEALED"]:
                    continue
            elif document_status and p_doc.get("document_status") != document_status:
                continue

            if doc_category and p_doc.get("doc_category") != doc_category:
                continue

            # Filter by regulator
            if regulator and doc_regulator.lower() != regulator.lower():
                continue

            # Filter by entity type
            if entity_type and not entity_type_matches(entity_type, doc_entities):
                continue

            # Filter by effective date (point-in-time)
            doc_eff_date = p_doc.get("effective_date") or doc_meta.get("effective_date")
            if not _effective_date_allows(doc_eff_date, effective_date):
                continue

            doc_text = p_doc.get("text", "").lower()
            doc_clause = p_doc.get("section_clause", "").lower()
            cat = p_doc.get("doc_category", "").lower()

            score = 0.0
            if is_dl_q:
                score += 150.0 if cat == "digital_lending" else -50.0
            elif is_kyc_q:
                score += 150.0 if cat == "kyc" else -50.0
            elif is_cyber_q:
                score += 150.0 if cat == "cyber_resilience" else -50.0

            # Prioritize repealed 2022 guidelines when queried in historical mode
            if historical_mode and is_hist_q and p_doc.get("document_id") == "RBI_DL_2022":
                score += 300.0

            for t in tokens:
                w = domain_weights.get(t, 1.0)
                variants = [t, t.rstrip('s')] + synonyms.get(t, [])
                matched_variants = sum(min(doc_text.count(v), 3) for v in set(variants) if v in doc_text)
                if matched_variants > 0:
                    score += matched_variants * w
                if any(v in doc_clause for v in set(variants)):
                    score += 15.0 * w

            if score > 0:
                doc_copy = dict(p_doc)
                doc_copy["page_number"] = _verified_page_number(
                    doc_id, p_doc.get("page_number"), p_doc.get("text", "")
                )
                doc_copy["rrf_score"] = float(score)
                scored_parents.append(doc_copy)

        scored_parents.sort(key=lambda x: x["rrf_score"], reverse=True)
        return scored_parents[:top_k]

    def hybrid_search(
        self,
        query: str,
        doc_category: Optional[str] = None,
        document_status: Optional[str] = None,
        historical_mode: bool = False,
        regulator: Optional[str] = None,
        entity_type: Optional[str] = None,
        effective_date: Optional[str] = None,
        top_k: int = 15
    ) -> List[Dict[str, Any]]:
        """
        Execute single-roundtrip hybrid prefetch via Qdrant's Reciprocal Rank Fusion (RRF),
        followed by child-to-parent resolution, deduplication, and strict multi-parameter metadata filtering:
        - doc_category: filter by regulatory category (e.g. KYC, DIGITAL_LENDING, CYBER_RESILIENCE)
        - document_status: filter by ACTIVE, REPEALED, etc.
        - historical_mode: whether to permit superseded/repealed regulations
        - regulator: filter by governing regulator authority (e.g. Reserve Bank of India)
        - entity_type: filter by applicable regulated entity type (e.g. Commercial Banks, NBFCs, PSOs, LSPs)
        - effective_date: point-in-time applicability filter (regulation effective_date <= query effective_date)
        """
        global _QDRANT_OFFLINE, _QDRANT_DATETIME_INDEX_SUPPORTED
        historical_mode = resolve_historical_mode(query, historical_mode)
        try:
            parsed_as_of = parse_effective_date(effective_date)
        except ValueError:
            logger.warning("Rejecting invalid point-in-time date %r", effective_date)
            return []
        effective_date = parsed_as_of.isoformat() if parsed_as_of else None

        reg_map = get_regulatory_registry_map()
        if effective_date and (
            _QDRANT_DATETIME_INDEX_SUPPORTED is False
            or not hasattr(models, "DatetimeRange")
        ):
            self.docstore = get_parent_docstore()
            return self._search_docstore(
                query=query,
                doc_category=doc_category,
                document_status=document_status,
                historical_mode=historical_mode,
                regulator=regulator,
                entity_type=entity_type,
                effective_date=effective_date,
                top_k=top_k,
                reg_map=reg_map,
            )

        self.refresh_active_collection()
        dense_vec, sparse_vec = self.embed_texts([query])
        self.docstore = get_parent_docstore()
        dense_q = dense_vec[0]
        sparse_q = sparse_vec[0]

        filter_conditions = []
        if doc_category:
            filter_conditions.append(
                models.FieldCondition(
                    key="doc_category",
                    match=models.MatchValue(value=doc_category)
                )
            )

        # Enforce regulatory status isolation
        if not historical_mode:
            filter_conditions.append(
                models.FieldCondition(
                    key="document_status",
                    match=models.MatchValue(value="ACTIVE")
                )
            )
        elif document_status:
            filter_conditions.append(
                models.FieldCondition(
                    key="document_status",
                    match=models.MatchValue(value=document_status)
                )
            )

        # Document ID pre-filtering from regulatory metadata
        matching_doc_ids = None
        if regulator:
            matching_for_reg = [did for did, m in reg_map.items() if m.get("regulator", "").lower() == regulator.lower()]
            if not matching_for_reg:
                return []
            matching_doc_ids = set(matching_for_reg)

        if entity_type:
            matching_for_ent = [did for did, m in reg_map.items() if entity_type_matches(entity_type, m.get("regulated_entity_types", []))]
            if not matching_for_ent:
                return []
            if matching_doc_ids is None:
                matching_doc_ids = set(matching_for_ent)
            else:
                matching_doc_ids = matching_doc_ids.intersection(set(matching_for_ent))
                if not matching_doc_ids:
                    return []

        if matching_doc_ids is not None:
            filter_conditions.append(
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchAny(any=list(matching_doc_ids))
                )
            )

        # Qdrant-level effective_date filtering (DATETIME index). On first use
        # the result is probed; an unsupported range falls back to a full
        # docstore scan rather than filtering a truncated unfiltered top-k set.
        _effective_date_filter_added = False
        if effective_date and _QDRANT_DATETIME_INDEX_SUPPORTED is not False:
            try:
                from datetime import datetime, timezone
                dt = datetime.fromisoformat(effective_date)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                if hasattr(models, "DatetimeRange"):
                    filter_conditions.append(
                        models.FieldCondition(
                            key="effective_date",
                            range=models.DatetimeRange(lte=dt)
                        )
                    )
                    _effective_date_filter_added = True
            except Exception as _dte:
                logger.debug(f"Could not build DatetimeRange filter: {_dte}; will rely on post-query filtering.")

        query_filter = models.Filter(must=filter_conditions) if filter_conditions else None

        results = None
        if not _QDRANT_OFFLINE:
            try:
                results = self.client.query_points(
                    collection_name=self.collection_name,
                    prefetch=[
                        models.Prefetch(query=dense_q, using="dense", limit=top_k, filter=query_filter),
                        models.Prefetch(query=sparse_q, using="bm25", limit=top_k, filter=query_filter),
                    ],
                    query=models.FusionQuery(fusion=models.Fusion.RRF),
                    limit=top_k,
                    with_payload=True
                )
                # If we successfully ran a query with DatetimeRange, mark it as supported.
                if _effective_date_filter_added and _QDRANT_DATETIME_INDEX_SUPPORTED is None:
                    _QDRANT_DATETIME_INDEX_SUPPORTED = True
            except Exception as e:
                err_str = str(e).lower()
                # Distinguish: DatetimeRange rejected on KEYWORD index vs genuine connectivity failure
                if _effective_date_filter_added and (
                    "wrong tag" in err_str or "datetime" in err_str or "field type" in err_str
                    or "index" in err_str or "keyword" in err_str
                ):
                    logger.warning(
                        "Qdrant rejected DatetimeRange filter — effective_date index is KEYWORD. "
                        "Disabling Qdrant date filtering; using a full docstore applicability scan."
                    )
                    _QDRANT_DATETIME_INDEX_SUPPORTED = False
                    return self._search_docstore(
                        query=query,
                        doc_category=doc_category,
                        document_status=document_status,
                        historical_mode=historical_mode,
                        regulator=regulator,
                        entity_type=entity_type,
                        effective_date=effective_date,
                        top_k=top_k,
                        reg_map=reg_map,
                    )
                else:
                    _QDRANT_OFFLINE = True
                    logger.warning(f"Qdrant query_points unavailable: {e}. Executing fallback search on parent docstore.")

        if results is None or not results.points:
            return self._search_docstore(
                query=query,
                doc_category=doc_category,
                document_status=document_status,
                historical_mode=historical_mode,
                regulator=regulator,
                entity_type=entity_type,
                effective_date=effective_date,
                top_k=top_k,
                reg_map=reg_map
            )

        # Child-to-Parent resolution and deduplication
        deduped_parents: Dict[str, Dict[str, Any]] = {}
        matched_scores: Dict[str, float] = {}

        for hit in results.points:
            payload = hit.payload or {}
            parent_id = payload.get("parent_id")
            score = hit.score or 0.0

            if not parent_id:
                continue

            parent_entry = self.docstore.get(parent_id)
            doc_id = payload.get("document_id", "") or (parent_entry.get("document_id", "") if parent_entry else "")
            if not doc_id:
                circ = (payload.get("circular_name") or "").lower()
                pid = parent_id.upper()
                if "2022" in circ or pid.startswith("DL_") or "DL_2022" in pid:
                    doc_id = "RBI_DL_2022"
                elif "2025" in circ or "DL_2025" in pid:
                    doc_id = "RBI_DL_2025"
                elif "kyc" in circ or pid.startswith("KYC_") or "KYC_2016" in pid:
                    doc_id = "RBI_KYC_2016"
                elif "cyber" in circ or pid.startswith("CYB_") or "CYBER_2024" in pid:
                    doc_id = "RBI_CYBER_2024"

            doc_meta = reg_map.get(doc_id, {})
            doc_regulator = doc_meta.get("regulator", "Reserve Bank of India")
            doc_entities = doc_meta.get("regulated_entity_types", [])

            # Post-filter on resolved parent metadata for entity_type, regulator, effective_date
            if regulator and doc_regulator.lower() != regulator.lower():
                continue
            if entity_type and not entity_type_matches(entity_type, doc_entities):
                continue
            doc_eff_date = payload.get("effective_date") or doc_meta.get("effective_date")
            if not _effective_date_allows(doc_eff_date, effective_date):
                continue

            if parent_id not in matched_scores or score > matched_scores[parent_id]:
                matched_scores[parent_id] = score

            if parent_id not in deduped_parents:
                if parent_entry:
                    doc_copy = dict(parent_entry)
                    doc_copy["page_number"] = _verified_page_number(
                        doc_id, doc_copy.get("page_number"), doc_copy.get("text", "")
                    )
                    doc_copy["rrf_score"] = score
                    doc_copy["matched_child_id"] = payload.get("child_id")
                    if not doc_copy.get("document_id") and doc_id:
                        doc_copy["document_id"] = doc_id
                    deduped_parents[parent_id] = doc_copy
                else:
                    deduped_parents[parent_id] = {
                        "parent_id": parent_id,
                        "document_id": doc_id,
                        "text": payload.get("text", ""),
                        "circular_name": payload.get("circular_name", ""),
                        "circular_number": payload.get("circular_number", ""),
                        "doc_category": payload.get("doc_category", ""),
                        "section_clause": payload.get("section_clause", ""),
                        "source_location": payload.get("source_location", ""),
                        "page_number": _verified_page_number(
                            doc_id, payload.get("page_number"), payload.get("text", "")
                        ),
                        "document_status": payload.get("document_status", "ACTIVE"),
                        "effective_date": payload.get("effective_date", ""),
                        "has_table": payload.get("has_table", False),
                        "rrf_score": score
                    }

        parent_list = []
        q_lower = query.lower()
        is_hist_q = any(k in q_lower for k in ["2022", "repealed", "historical", "prior", "september 2022", "former"])
        for p_id, p_doc in deduped_parents.items():
            base_score = matched_scores[p_id]
            if historical_mode and is_hist_q and p_doc.get("document_id") == "RBI_DL_2022":
                base_score += 10.0
            p_doc["rrf_score"] = base_score
            parent_list.append(p_doc)

        parent_list.sort(key=lambda x: x["rrf_score"], reverse=True)

        if not parent_list:
            return self._search_docstore(
                query=query,
                doc_category=doc_category,
                document_status=document_status,
                historical_mode=historical_mode,
                regulator=regulator,
                entity_type=entity_type,
                effective_date=effective_date,
                top_k=top_k,
                reg_map=reg_map
            )

        return parent_list

    def hybrid_search_and_rerank(
        self,
        query: str,
        doc_category: Optional[str] = None,
        document_status: Optional[str] = None,
        historical_mode: bool = False,
        regulator: Optional[str] = None,
        entity_type: Optional[str] = None,
        effective_date: Optional[str] = None,
        prefetch_limit: Optional[int] = None,
        top_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Execute full two-tier hybrid retrieval:
        1. Dense + BM25 RRF prefetch with status, category, regulator, entity_type, and point-in-time effective_date filtering
        2. Child-to-Parent deduplication
        3. FlashRank Cross-Encoder reranking preserving all provenance metadata
        """
        limit = prefetch_limit or settings.RRF_PREFETCH_LIMIT
        deduped_parents = self.hybrid_search(
            query=query,
            doc_category=doc_category,
            document_status=document_status,
            historical_mode=historical_mode,
            regulator=regulator,
            entity_type=entity_type,
            effective_date=effective_date,
            top_k=limit
        )
        reranker = FlashRankReranker(top_k=top_k)
        return reranker.rerank(query=query, parent_documents=deduped_parents, top_k=top_k)

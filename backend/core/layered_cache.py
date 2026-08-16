"""Small layered cache primitives for Modular RAG.

The cache deliberately uses JSON values so entries remain portable between
processes and can be inspected or migrated without importing application
classes.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


_SHARED_CACHES: dict[str, "LayeredCache"] = {}


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    l1_hits: int = 0
    l2_hits: int = 0


class LayeredCache:
    """L1 process memory plus L2 SQLite cache with expiry and invalidation."""

    def __init__(self, config: dict | None = None):
        config = config or {}
        self.enabled = bool(config.get("enabled", True))
        self.default_ttl = int(config.get("ttl_seconds", 3600))
        self._memory: dict[str, tuple[float, Any]] = {}
        self._lock = threading.RLock()
        self.stats = CacheStats()
        self._db: sqlite3.Connection | None = None
        self._invalidators: list[Any] = []

        backend = config.get("backend", "both")
        if self.enabled and backend in {"disk", "both"}:
            path = Path(config.get("db_path", "data/rag_cache.db"))
            path.parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(str(path), check_same_thread=False)
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS rag_cache "
                "(cache_key TEXT PRIMARY KEY, namespace TEXT NOT NULL, "
                "payload TEXT NOT NULL, expires_at REAL NOT NULL)"
            )
            self._db.execute("CREATE INDEX IF NOT EXISTS ix_rag_cache_namespace ON rag_cache(namespace)")
            self._db.commit()

    def get(self, key: str) -> Any | None:
        if not self.enabled:
            return None
        now = time.time()
        with self._lock:
            entry = self._memory.get(key)
            if entry:
                expires_at, value = entry
                if expires_at > now:
                    self.stats.hits += 1
                    self.stats.l1_hits += 1
                    return value
                self._memory.pop(key, None)

            if self._db is not None:
                row = self._db.execute(
                    "SELECT payload, expires_at FROM rag_cache WHERE cache_key=?", (key,)
                ).fetchone()
                if row:
                    if row[1] > now:
                        value = json.loads(row[0])
                        self._memory[key] = (row[1], value)
                        self.stats.hits += 1
                        self.stats.l2_hits += 1
                        return value
                    self._db.execute("DELETE FROM rag_cache WHERE cache_key=?", (key,))
                    self._db.commit()

            self.stats.misses += 1
            return None

    def set(self, key: str, value: Any, namespace: str, ttl_seconds: int | None = None) -> None:
        if not self.enabled:
            return
        expires_at = time.time() + max(1, ttl_seconds or self.default_ttl)
        payload = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        with self._lock:
            self._memory[key] = (expires_at, value)
            if self._db is not None:
                self._db.execute(
                    "INSERT OR REPLACE INTO rag_cache "
                    "(cache_key, namespace, payload, expires_at) VALUES (?,?,?,?)",
                    (key, namespace, payload, expires_at),
                )
                self._db.commit()

    def invalidate_namespace(self, namespace: str) -> int:
        """Remove a namespace and all caller-scoped child namespaces."""
        with self._lock:
            if self._db is None:
                removed = 0
            else:
                cursor = self._db.execute(
                    "DELETE FROM rag_cache WHERE namespace=? OR namespace LIKE ?",
                    (namespace, namespace + ":%"),
                )
                self._db.commit()
                removed = cursor.rowcount
            prefix = namespace + ":"
            for key in list(self._memory):
                if key.startswith(prefix):
                    self._memory.pop(key, None)
                    removed += 1
            for invalidator in self._invalidators:
                removed += int(invalidator(namespace) or 0)
            return removed

    def register_invalidator(self, invalidator) -> None:
        with self._lock:
            if invalidator not in self._invalidators:
                self._invalidators.append(invalidator)

    def close(self) -> None:
        with self._lock:
            if self._db is not None:
                self._db.close()
                self._db = None


def get_shared_cache(config: dict | None = None) -> LayeredCache:
    """Return one cache per backing database inside the current process."""
    config = config or {}
    path = str(config.get("db_path", "data/rag_cache.db"))
    if path not in _SHARED_CACHES:
        _SHARED_CACHES[path] = LayeredCache(config)
    return _SHARED_CACHES[path]


def cache_key(namespace: str, *parts: Any) -> str:
    """Create a stable opaque key while retaining a readable namespace."""
    encoded = json.dumps(parts, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()
    return f"{namespace}:{digest}"

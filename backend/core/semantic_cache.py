"""Embedding-based answer cache with caller-scoped persistence."""

from __future__ import annotations

import json
import math
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    return dot / (left_norm * right_norm) if left_norm and right_norm else 0.0


class SemanticAnswerCache:
    """Stores validated answer payloads and matches semantically equivalent queries."""

    def __init__(self, embedding_service, config: dict | None = None):
        config = config or {}
        self.enabled = bool(config.get("enabled", False))
        self.threshold = float(config.get("threshold", 0.92))
        self.ttl_seconds = int(config.get("ttl_seconds", 3600))
        self.max_candidates = int(config.get("max_candidates", 500))
        self._embedding_service = embedding_service
        self._lock = threading.RLock()
        self._db: sqlite3.Connection | None = None
        if self.enabled:
            path = Path(config.get("db_path", "data/semantic_cache.db"))
            path.parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(str(path), check_same_thread=False)
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS semantic_answer_cache ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, namespace TEXT NOT NULL, signature TEXT NOT NULL, "
                "query TEXT NOT NULL, embedding TEXT NOT NULL, payload TEXT NOT NULL, "
                "created_at REAL NOT NULL, expires_at REAL NOT NULL)"
            )
            self._db.execute(
                "CREATE INDEX IF NOT EXISTS ix_semantic_cache_scope "
                "ON semantic_answer_cache(namespace, signature, expires_at)"
            )
            self._db.commit()

    async def get(self, namespace: str, signature: str, query: str) -> dict[str, Any] | None:
        if not self.enabled or self._db is None or not query.strip():
            return None
        query_embedding = await self._embedding_service.embed_query(query)
        now = time.time()
        with self._lock:
            self._db.execute("DELETE FROM semantic_answer_cache WHERE expires_at<=?", (now,))
            rows = self._db.execute(
                "SELECT query, embedding, payload FROM semantic_answer_cache "
                "WHERE namespace=? AND signature=? AND expires_at>? "
                "ORDER BY created_at DESC LIMIT ?",
                (namespace, signature, now, self.max_candidates),
            ).fetchall()
            self._db.commit()
        best_score = self.threshold
        best_payload = None
        for _, raw_embedding, raw_payload in rows:
            score = cosine_similarity(query_embedding, json.loads(raw_embedding))
            if score >= best_score:
                best_score = score
                best_payload = json.loads(raw_payload)
        if best_payload is not None:
            best_payload["semantic_cache_score"] = round(best_score, 6)
        return best_payload

    async def set(self, namespace: str, signature: str, query: str, payload: dict[str, Any]) -> None:
        if not self.enabled or self._db is None or not query.strip():
            return
        embedding = await self._embedding_service.embed_query(query)
        now = time.time()
        expires_at = now + max(1, self.ttl_seconds)
        serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        with self._lock:
            self._db.execute(
                "DELETE FROM semantic_answer_cache WHERE namespace=? AND signature=? AND query=?",
                (namespace, signature, query),
            )
            self._db.execute(
                "INSERT INTO semantic_answer_cache "
                "(namespace, signature, query, embedding, payload, created_at, expires_at) "
                "VALUES (?,?,?,?,?,?,?)",
                (namespace, signature, query, json.dumps(embedding), serialized, now, expires_at),
            )
            self._db.commit()

    def invalidate_namespace(self, namespace: str) -> int:
        if self._db is None:
            return 0
        with self._lock:
            cursor = self._db.execute(
                "DELETE FROM semantic_answer_cache WHERE namespace=? OR namespace LIKE ?",
                (namespace, namespace + ":%"),
            )
            self._db.commit()
            return cursor.rowcount

    def close(self) -> None:
        with self._lock:
            if self._db is not None:
                self._db.close()
                self._db = None

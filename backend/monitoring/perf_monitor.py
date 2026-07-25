"""
性能监控层 — RAG 管线实时性能指标采集与告警。

指标体系：
  rag_retrieval_latency_seconds  检索耗时（P99 < 500ms）
  rag_recall_rate                实时召回率（用户反馈 / 轻量 Classifier 估算）
  llm_cost_usd                   Token 成本（按模型/租户拆分）
  embedding_errors_total         嵌入服务错误率
  rag_rerank_latency_seconds     重排序耗时
  rag_generation_latency_seconds 生成耗时
  rag_total_latency_seconds      端到端耗时
  rag_requests_total             请求总数
  rag_errors_total               错误总数

存储：进程内滚动窗口（24h）+ SQLite 持久化
"""

from __future__ import annotations

import sqlite3
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from backend.utils.logger import get_logger

_logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# 指标数据结构
# ---------------------------------------------------------------------------

@dataclass
class LatencyRecord:
    """单次请求延迟记录。"""
    timestamp: float
    retrieval_ms: float
    rerank_ms: float
    generation_ms: float
    total_ms: float
    user_id: int | None = None
    kb_id: int | None = None


@dataclass
class CostRecord:
    """Token 成本记录。"""
    timestamp: float
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_usd: float
    user_id: int | None = None
    kb_id: int | None = None


@dataclass
class ErrorRecord:
    """错误记录。"""
    timestamp: float
    error_type: str         # retrieval / rerank / generation / embedding
    error_message: str
    model: str = ""


@dataclass
class RecallRecord:
    """召回率记录（来自用户反馈）。"""
    timestamp: float
    question: str
    retrieved_chunk_ids: list[str]
    relevant_chunk_ids: list[str]   # 用户标记为相关的 chunk
    recall: float                   # 计算得到的召回率
    user_id: int | None = None


# ---------------------------------------------------------------------------
# Token 成本计算
# ---------------------------------------------------------------------------

# 每 1M token 的价格（USD）
TOKEN_PRICING: dict[str, dict[str, float]] = {
    "mimo-v2.5-pro":        {"input": 0.5,  "output": 1.5},
    "mimo-chat":            {"input": 0.3,  "output": 0.9},
    "deepseek-chat":        {"input": 0.14, "output": 0.28},
    "deepseek-reasoner":    {"input": 0.55, "output": 2.19},
    "gpt-4o":               {"input": 2.5,  "output": 10.0},
    "gpt-4o-mini":          {"input": 0.15, "output": 0.6},
    "gpt-3.5-turbo":        {"input": 0.5,  "output": 1.5},
    "claude-3-5-sonnet":    {"input": 3.0,  "output": 15.0},
    "claude-3-haiku":       {"input": 0.25, "output": 1.25},
}

# 默认价格（未知模型）
DEFAULT_PRICING = {"input": 1.0, "output": 3.0}


def calculate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """计算 Token 成本（USD）。"""
    pricing = TOKEN_PRICING.get(model, DEFAULT_PRICING)
    cost = (prompt_tokens * pricing["input"] + completion_tokens * pricing["output"]) / 1_000_000
    return round(cost, 6)


# ---------------------------------------------------------------------------
# 性能监控器
# ---------------------------------------------------------------------------

class PerfMonitor:
    """性能监控器。"""

    def __init__(self, db_path: str | None = None, max_window: int = 100_000):
        self._latencies: deque[LatencyRecord] = deque(maxlen=max_window)
        self._costs: deque[CostRecord] = deque(maxlen=max_window)
        self._errors: deque[ErrorRecord] = deque(maxlen=max_window)
        self._recalls: deque[RecallRecord] = deque(maxlen=max_window)
        self._lock = threading.Lock()

        # SQLite 持久化
        self._db_path = db_path or "data/perf_metrics.db"
        self._init_db()

    def _init_db(self):
        Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self._db_path, check_same_thread=False)
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS latencies (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL, retrieval_ms REAL, rerank_ms REAL,
                generation_ms REAL, total_ms REAL,
                user_id INTEGER, kb_id INTEGER
            );
            CREATE TABLE IF NOT EXISTS costs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL, model TEXT,
                prompt_tokens INTEGER, completion_tokens INTEGER,
                total_tokens INTEGER, cost_usd REAL,
                user_id INTEGER, kb_id INTEGER
            );
            CREATE TABLE IF NOT EXISTS errors (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL, error_type TEXT, error_message TEXT, model TEXT
            );
            CREATE TABLE IF NOT EXISTS recalls (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL, question TEXT,
                retrieved_ids TEXT, relevant_ids TEXT,
                recall REAL, user_id INTEGER
            );
            CREATE INDEX IF NOT EXISTS idx_lat_ts ON latencies(timestamp);
            CREATE INDEX IF NOT EXISTS idx_cost_ts ON costs(timestamp);
            CREATE INDEX IF NOT EXISTS idx_cost_model ON costs(model);
            CREATE INDEX IF NOT EXISTS idx_err_ts ON errors(timestamp);
        """)
        conn.commit()
        conn.close()

    # -- 记录接口 -----------------------------------------------------------

    def record_latency(
        self,
        retrieval_ms: float,
        rerank_ms: float,
        generation_ms: float,
        user_id: int | None = None,
        kb_id: int | None = None,
    ):
        """记录一次请求的延迟。"""
        total_ms = retrieval_ms + rerank_ms + generation_ms
        rec = LatencyRecord(
            timestamp=time.time(),
            retrieval_ms=retrieval_ms,
            rerank_ms=rerank_ms,
            generation_ms=generation_ms,
            total_ms=total_ms,
            user_id=user_id,
            kb_id=kb_id,
        )
        with self._lock:
            self._latencies.append(rec)
        self._persist_latency(rec)

    def record_cost(
        self,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        user_id: int | None = None,
        kb_id: int | None = None,
    ):
        """记录一次 Token 消耗。"""
        total = prompt_tokens + completion_tokens
        cost = calculate_cost(model, prompt_tokens, completion_tokens)
        rec = CostRecord(
            timestamp=time.time(),
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total,
            cost_usd=cost,
            user_id=user_id,
            kb_id=kb_id,
        )
        with self._lock:
            self._costs.append(rec)
        self._persist_cost(rec)

    def record_error(self, error_type: str, error_message: str, model: str = ""):
        """记录一次错误。"""
        rec = ErrorRecord(
            timestamp=time.time(),
            error_type=error_type,
            error_message=error_message,
            model=model,
        )
        with self._lock:
            self._errors.append(rec)
        self._persist_error(rec)

    def record_recall(
        self,
        question: str,
        retrieved_chunk_ids: list[str],
        relevant_chunk_ids: list[str],
        user_id: int | None = None,
    ):
        """记录一次召回率（来自用户反馈）。"""
        if not retrieved_chunk_ids:
            recall = 0.0
        else:
            retrieved_set = set(retrieved_chunk_ids)
            relevant_set = set(relevant_chunk_ids)
            recall = len(retrieved_set & relevant_set) / len(relevant_set) if relevant_set else 0.0

        rec = RecallRecord(
            timestamp=time.time(),
            question=question,
            retrieved_chunk_ids=retrieved_chunk_ids,
            relevant_chunk_ids=relevant_chunk_ids,
            recall=recall,
            user_id=user_id,
        )
        with self._lock:
            self._recalls.append(rec)
        self._persist_recall(rec)

    # -- 查询接口 -----------------------------------------------------------

    def get_latency_stats(self, since_hours: int = 1) -> dict:
        """获取延迟统计。"""
        cutoff = time.time() - since_hours * 3600
        with self._lock:
            records = [r for r in self._latencies if r.timestamp >= cutoff]

        if not records:
            return {"count": 0}

        retrieval_vals = sorted(r.retrieval_ms for r in records)
        rerank_vals = sorted(r.rerank_ms for r in records)
        gen_vals = sorted(r.generation_ms for r in records)
        total_vals = sorted(r.total_ms for r in records)

        def percentile(vals, p):
            idx = int(len(vals) * p)
            return vals[min(idx, len(vals) - 1)]

        return {
            "count": len(records),
            "retrieval_p50_ms": percentile(retrieval_vals, 0.5),
            "retrieval_p95_ms": percentile(retrieval_vals, 0.95),
            "retrieval_p99_ms": percentile(retrieval_vals, 0.99),
            "rerank_p50_ms": percentile(rerank_vals, 0.5),
            "rerank_p95_ms": percentile(rerank_vals, 0.95),
            "generation_p50_ms": percentile(gen_vals, 0.5),
            "generation_p95_ms": percentile(gen_vals, 0.95),
            "total_p50_ms": percentile(total_vals, 0.5),
            "total_p95_ms": percentile(total_vals, 0.95),
            "total_p99_ms": percentile(total_vals, 0.99),
        }

    def get_cost_stats(self, since_hours: int = 24) -> dict:
        """获取 Token 成本统计。"""
        cutoff = time.time() - since_hours * 3600
        with self._lock:
            records = [r for r in self._costs if r.timestamp >= cutoff]

        if not records:
            return {"count": 0, "total_cost_usd": 0.0}

        # 按模型拆分
        by_model: dict[str, dict] = {}
        for r in records:
            if r.model not in by_model:
                by_model[r.model] = {"count": 0, "tokens": 0, "cost_usd": 0.0}
            by_model[r.model]["count"] += 1
            by_model[r.model]["tokens"] += r.total_tokens
            by_model[r.model]["cost_usd"] += r.cost_usd

        # 按租户拆分
        by_user: dict[int, dict] = {}
        for r in records:
            uid = r.user_id or 0
            if uid not in by_user:
                by_user[uid] = {"count": 0, "tokens": 0, "cost_usd": 0.0}
            by_user[uid]["count"] += 1
            by_user[uid]["tokens"] += r.total_tokens
            by_user[uid]["cost_usd"] += r.cost_usd

        total_cost = sum(r.cost_usd for r in records)
        total_tokens = sum(r.total_tokens for r in records)

        return {
            "count": len(records),
            "total_cost_usd": round(total_cost, 4),
            "total_tokens": total_tokens,
            "by_model": {k: {kk: round(vv, 6) if isinstance(vv, float) else vv for kk, vv in v.items()} for k, v in by_model.items()},
            "by_user": {str(k): {kk: round(vv, 6) if isinstance(vv, float) else vv for kk, vv in v.items()} for k, v in by_user.items()},
        }

    def get_error_stats(self, since_hours: int = 24) -> dict:
        """获取错误统计。"""
        cutoff = time.time() - since_hours * 3600
        with self._lock:
            records = [r for r in self._errors if r.timestamp >= cutoff]

        by_type: dict[str, int] = {}
        for r in records:
            by_type[r.error_type] = by_type.get(r.error_type, 0) + 1

        return {
            "total": len(records),
            "by_type": by_type,
            "embedding_errors": by_type.get("embedding", 0),
        }

    def get_recall_stats(self, since_hours: int = 24) -> dict:
        """获取召回率统计。"""
        cutoff = time.time() - since_hours * 3600
        with self._lock:
            records = [r for r in self._recalls if r.timestamp >= cutoff]

        if not records:
            return {"count": 0, "avg_recall": 0.0}

        recalls = [r.recall for r in records]
        return {
            "count": len(records),
            "avg_recall": sum(recalls) / len(recalls),
            "min_recall": min(recalls),
            "max_recall": max(recalls),
        }

    def get_dashboard(self, since_hours: int = 24) -> dict:
        """获取完整性能仪表盘数据。"""
        return {
            "timestamp": datetime.now().isoformat(),
            "period_hours": since_hours,
            "latency": self.get_latency_stats(since_hours),
            "cost": self.get_cost_stats(since_hours),
            "errors": self.get_error_stats(since_hours),
            "recall": self.get_recall_stats(since_hours),
        }

    # -- 持久化 -------------------------------------------------------------

    def _persist_latency(self, rec: LatencyRecord):
        try:
            conn = sqlite3.connect(self._db_path)
            conn.execute(
                "INSERT INTO latencies (timestamp,retrieval_ms,rerank_ms,generation_ms,total_ms,user_id,kb_id) VALUES (?,?,?,?,?,?,?)",
                (rec.timestamp, rec.retrieval_ms, rec.rerank_ms, rec.generation_ms, rec.total_ms, rec.user_id, rec.kb_id),
            )
            conn.commit()
            conn.close()
        except Exception as e:
            _logger.debug("延迟数据持久化失败: %s", e)

    def _persist_cost(self, rec: CostRecord):
        try:
            conn = sqlite3.connect(self._db_path)
            conn.execute(
                "INSERT INTO costs (timestamp,model,prompt_tokens,completion_tokens,total_tokens,cost_usd,user_id,kb_id) VALUES (?,?,?,?,?,?,?,?)",
                (rec.timestamp, rec.model, rec.prompt_tokens, rec.completion_tokens, rec.total_tokens, rec.cost_usd, rec.user_id, rec.kb_id),
            )
            conn.commit()
            conn.close()
        except Exception as e:
            _logger.debug("Token 成本数据持久化失败: %s", e)

    def _persist_error(self, rec: ErrorRecord):
        try:
            conn = sqlite3.connect(self._db_path)
            conn.execute(
                "INSERT INTO errors (timestamp,error_type,error_message,model) VALUES (?,?,?,?)",
                (rec.timestamp, rec.error_type, rec.error_message, rec.model),
            )
            conn.commit()
            conn.close()
        except Exception as e:
            _logger.debug("错误数据持久化失败: %s", e)

    def _persist_recall(self, rec: RecallRecord):
        try:
            conn = sqlite3.connect(self._db_path)
            conn.execute(
                "INSERT INTO recalls (timestamp,question,retrieved_ids,relevant_ids,recall,user_id) VALUES (?,?,?,?,?,?)",
                (rec.timestamp, rec.question, json.dumps(rec.retrieved_chunk_ids), json.dumps(rec.relevant_chunk_ids), rec.recall, rec.user_id),
            )
            conn.commit()
            conn.close()
        except Exception as e:
            _logger.debug("召回率数据持久化失败: %s", e)


# ---------------------------------------------------------------------------
# 全局单例
# ---------------------------------------------------------------------------

import json

_perf_monitor: PerfMonitor | None = None


def get_perf_monitor() -> PerfMonitor:
    global _perf_monitor
    if _perf_monitor is None:
        _perf_monitor = PerfMonitor()
    return _perf_monitor

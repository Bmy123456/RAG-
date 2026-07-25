"""
Langfuse 追踪器 — RAG 全链路 Trace 记录。

追踪链路：Query → Rewrite → Filter → Retrieve → Rerank → Generate
自动记录：Query、Retrieved Chunks、LLM Input/Output、Latency、Token Cost

支持两种模式：
- Langfuse 云端/自部署：通过 langfuse SDK 上报
- 本地模式：写入 SQLite（无外部依赖）
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from backend.utils.logger import get_logger

_logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Trace 数据结构
# ---------------------------------------------------------------------------

@dataclass
class SpanData:
    """单个 Span（链路中的一步）。"""
    name: str                           # rewrite / retrieve / rerank / generate / log
    start_time: float
    end_time: float = 0.0
    input_data: dict = field(default_factory=dict)
    output_data: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)
    level: str = "DEFAULT"              # DEFAULT / ERROR
    status_message: str = ""

    @property
    def latency_ms(self) -> float:
        return (self.end_time - self.start_time) * 1000


@dataclass
class TraceRecord:
    """完整 Trace 记录。"""
    trace_id: str
    session_id: str | None
    user_id: int | None
    kb_id: int | None
    question: str
    answer: str = ""
    spans: list[SpanData] = field(default_factory=list)
    scores: dict = field(default_factory=dict)     # {"faithfulness": 0.8, "user_feedback": 1, ...}
    metadata: dict = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    created_at: str = ""
    total_latency_ms: float = 0.0
    total_tokens: int = 0
    model: str = ""
    error: str | None = None

    def to_dict(self) -> dict:
        return {
            "trace_id": self.trace_id,
            "session_id": self.session_id,
            "user_id": self.user_id,
            "kb_id": self.kb_id,
            "question": self.question,
            "answer": self.answer,
            "spans": [
                {
                    "name": s.name,
                    "latency_ms": round(s.latency_ms, 1),
                    "input_data": s.input_data,
                    "output_data": s.output_data,
                    "metadata": s.metadata,
                    "level": s.level,
                    "status_message": s.status_message,
                }
                for s in self.spans
            ],
            "scores": self.scores,
            "metadata": self.metadata,
            "tags": self.tags,
            "created_at": self.created_at,
            "total_latency_ms": round(self.total_latency_ms, 1),
            "total_tokens": self.total_tokens,
            "model": self.model,
            "error": self.error,
        }


# ---------------------------------------------------------------------------
# Langfuse 追踪器
# ---------------------------------------------------------------------------

class LangfuseTracer:
    """Langfuse 追踪管理器。

    支持：
    - Langfuse SDK 上报（需配置 LANGFUSE_PUBLIC_KEY/SECRET_KEY/HOST）
    - 本地 SQLite 存储（无外部依赖）
    """

    def __init__(self, config: dict | None = None):
        cfg = config or {}
        self._enabled = cfg.get("enabled", True)
        self._mode = cfg.get("mode", "local")  # "langfuse" / "local"

        # Langfuse 客户端（延迟初始化）
        self._langfuse = None
        self._langfuse_enabled = False

        # 本地存储
        self._traces: dict[str, TraceRecord] = {}
        self._db_path = cfg.get("db_path", "data/langfuse_traces.db")
        self._init_local_db()

        # 尝试初始化 Langfuse
        if self._mode == "langfuse":
            self._init_langfuse(cfg)

    def _init_local_db(self):
        """初始化本地 SQLite 存储。"""
        import sqlite3
        from pathlib import Path

        Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._db_conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._db_conn.row_factory = sqlite3.Row
        self._db_conn.executescript("""
            CREATE TABLE IF NOT EXISTS traces (
                trace_id TEXT PRIMARY KEY,
                session_id TEXT,
                user_id INTEGER,
                kb_id INTEGER,
                question TEXT NOT NULL,
                answer TEXT,
                spans_json TEXT,
                scores_json TEXT,
                metadata_json TEXT,
                tags_json TEXT,
                created_at TEXT NOT NULL,
                total_latency_ms REAL,
                total_tokens INTEGER,
                model TEXT,
                error TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_traces_created ON traces(created_at);
            CREATE INDEX IF NOT EXISTS idx_traces_user ON traces(user_id);
            CREATE INDEX IF NOT EXISTS idx_traces_session ON traces(session_id);
        """)
        self._db_conn.commit()

    def _init_langfuse(self, cfg: dict):
        """初始化 Langfuse SDK。"""
        try:
            from langfuse import Langfuse

            self._langfuse = Langfuse(
                public_key=cfg.get("public_key", ""),
                secret_key=cfg.get("secret_key", ""),
                host=cfg.get("host", "https://cloud.langfuse.com"),
            )
            self._langfuse_enabled = True
        except Exception as e:
            _logger.warning("Langfuse SDK 初始化失败，回退到本地 SQLite 模式: %s", e)
            self._langfuse_enabled = False

    # -- Trace 生命周期 --------------------------------------------------------

    def start_trace(
        self,
        question: str,
        session_id: str | None = None,
        user_id: int | None = None,
        kb_id: int | None = None,
        metadata: dict | None = None,
        tags: list[str] | None = None,
    ) -> str:
        """开始新 Trace，返回 trace_id。"""
        trace_id = str(uuid.uuid4())
        trace = TraceRecord(
            trace_id=trace_id,
            session_id=session_id,
            user_id=user_id,
            kb_id=kb_id,
            question=question,
            metadata=metadata or {},
            tags=tags or [],
            created_at=datetime.now().isoformat(),
        )
        self._traces[trace_id] = trace

        # Langfuse 上报
        if self._langfuse_enabled:
            try:
                self._langfuse.trace(
                    id=trace_id,
                    name="rag_query",
                    input=question,
                    session_id=session_id,
                    user_id=str(user_id) if user_id else None,
                    metadata=metadata,
                    tags=tags,
                )
            except Exception as e:
                _logger.debug("Langfuse start_trace 上报失败: %s", e)

        return trace_id

    def end_trace(
        self,
        trace_id: str,
        answer: str = "",
        model: str = "",
        total_tokens: int = 0,
        error: str | None = None,
    ):
        """结束 Trace。"""
        trace = self._traces.get(trace_id)
        if not trace:
            return

        trace.answer = answer
        trace.model = model
        trace.total_tokens = total_tokens
        trace.error = error
        trace.total_latency_ms = sum(s.latency_ms for s in trace.spans)

        # 保存到本地 SQLite
        self._save_to_db(trace)

        # Langfuse 上报
        if self._langfuse_enabled:
            try:
                self._langfuse.trace(
                    id=trace_id,
                    output=answer,
                    metadata={"model": model, "total_tokens": total_tokens, "error": error},
                )
            except Exception as e:
                _logger.debug("Langfuse end_trace 上报失败: %s", e)

    # -- Span 记录 -------------------------------------------------------------

    def start_span(
        self,
        trace_id: str,
        name: str,
        input_data: dict | None = None,
        metadata: dict | None = None,
    ) -> str:
        """开始 Span，返回 span_id。"""
        span_id = str(uuid.uuid4())
        trace = self._traces.get(trace_id)
        if trace:
            span = SpanData(
                name=name,
                start_time=time.time(),
                input_data=input_data or {},
                metadata=metadata or {},
            )
            trace.spans.append(span)

        # Langfuse 上报
        if self._langfuse_enabled:
            try:
                self._langfuse.span(
                    id=span_id,
                    trace_id=trace_id,
                    name=name,
                    input=input_data,
                    metadata=metadata,
                )
            except Exception as e:
                _logger.debug("Langfuse start_span 上报失败: %s", e)

        return span_id

    def end_span(
        self,
        trace_id: str,
        span_id: str,
        output_data: dict | None = None,
        metadata: dict | None = None,
        level: str = "DEFAULT",
        status_message: str = "",
    ):
        """结束 Span。"""
        trace = self._traces.get(trace_id)
        if trace and trace.spans:
            # 找到最后一个同名且未结束的 span
            for span in reversed(trace.spans):
                if span.end_time == 0.0:
                    span.end_time = time.time()
                    if output_data:
                        span.output_data = output_data
                    if metadata:
                        span.metadata.update(metadata)
                    span.level = level
                    span.status_message = status_message
                    break

        # Langfuse 上报
        if self._langfuse_enabled:
            try:
                self._langfuse.span(
                    id=span_id,
                    trace_id=trace_id,
                    output=output_data,
                    metadata=metadata,
                    level=level,
                    status_message=status_message,
                )
            except Exception as e:
                _logger.debug("Langfuse end_span 上报失败: %s", e)

    # -- Score 关联 ------------------------------------------------------------

    def add_score(
        self,
        trace_id: str,
        name: str,
        value: float,
        comment: str = "",
    ):
        """为 Trace 添加评分（RAGAS 分数 / 用户反馈）。"""
        trace = self._traces.get(trace_id)
        if trace:
            trace.scores[name] = value

        # Langfuse 上报
        if self._langfuse_enabled:
            try:
                self._langfuse.score(
                    trace_id=trace_id,
                    name=name,
                    value=value,
                    comment=comment,
                )
            except Exception as e:
                _logger.debug("Langfuse add_score 上报失败: %s", e)

        # 本地更新
        self._update_db_scores(trace_id, trace.scores if trace else {})

    # -- 查询接口 -------------------------------------------------------------

    def get_trace(self, trace_id: str) -> TraceRecord | None:
        """获取单个 Trace。"""
        # 先查内存
        if trace_id in self._traces:
            return self._traces[trace_id]

        # 查 SQLite
        row = self._db_conn.execute(
            "SELECT * FROM traces WHERE trace_id=?", (trace_id,)
        ).fetchone()
        if row:
            return self._row_to_trace(row)
        return None

    def query_traces(
        self,
        user_id: int | None = None,
        session_id: str | None = None,
        min_faithfulness: float | None = None,
        max_faithfulness: float | None = None,
        has_negative_feedback: bool = False,
        limit: int = 100,
        offset: int = 0,
    ) -> list[TraceRecord]:
        """查询 Traces（支持过滤）。"""
        conditions = []
        params = []

        if user_id is not None:
            conditions.append("user_id = ?")
            params.append(user_id)
        if session_id:
            conditions.append("session_id = ?")
            params.append(session_id)
        if min_faithfulness is not None:
            conditions.append("json_extract(scores_json, '$.faithfulness') >= ?")
            params.append(min_faithfulness)
        if max_faithfulness is not None:
            conditions.append("json_extract(scores_json, '$.faithfulness') <= ?")
            params.append(max_faithfulness)
        if has_negative_feedback:
            conditions.append("json_extract(scores_json, '$.user_feedback') <= 0")

        where = " AND ".join(conditions) if conditions else "1=1"
        query = f"SELECT * FROM traces WHERE {where} ORDER BY created_at DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])

        rows = self._db_conn.execute(query, params).fetchall()
        return [self._row_to_trace(r) for r in rows]

    def get_stats(self, since_hours: int = 24) -> dict:
        """获取统计指标。"""
        from datetime import timedelta
        cutoff = (datetime.now() - timedelta(hours=since_hours)).isoformat()

        rows = self._db_conn.execute(
            "SELECT * FROM traces WHERE created_at >= ?", (cutoff,)
        ).fetchall()

        if not rows:
            return {"total": 0}

        traces = [self._row_to_trace(r) for r in rows]
        latencies = [t.total_latency_ms for t in traces if t.total_latency_ms > 0]
        tokens = [t.total_tokens for t in traces if t.total_tokens > 0]
        faithfulness_scores = [t.scores.get("faithfulness", 0) for t in traces if "faithfulness" in t.scores]

        return {
            "total_queries": len(traces),
            "avg_latency_ms": sum(latencies) / len(latencies) if latencies else 0,
            "p95_latency_ms": sorted(latencies)[int(len(latencies) * 0.95)] if latencies else 0,
            "p99_latency_ms": sorted(latencies)[int(len(latencies) * 0.99)] if latencies else 0,
            "total_tokens": sum(tokens),
            "avg_tokens": sum(tokens) / len(tokens) if tokens else 0,
            "avg_faithfulness": sum(faithfulness_scores) / len(faithfulness_scores) if faithfulness_scores else 0,
            "error_count": sum(1 for t in traces if t.error),
            "error_rate": sum(1 for t in traces if t.error) / len(traces) if traces else 0,
        }

    # -- Bad Case 挖掘 --------------------------------------------------------

    def get_bad_cases(
        self,
        faithfulness_threshold: float = 0.6,
        limit: int = 100,
    ) -> list[TraceRecord]:
        """获取 Bad Cases：faithfulness < 阈值 或 用户反馈为负。"""
        rows = self._db_conn.execute(
            """SELECT * FROM traces WHERE
               (json_extract(scores_json, '$.faithfulness') < ? AND json_extract(scores_json, '$.faithfulness') IS NOT NULL)
               OR (json_extract(scores_json, '$.user_feedback') <= 0)
               ORDER BY created_at DESC LIMIT ?""",
            (faithfulness_threshold, limit),
        ).fetchall()
        return [self._row_to_trace(r) for r in rows]

    def export_bad_cases_csv(self, output_path: str, faithfulness_threshold: float = 0.6) -> int:
        """导出 Bad Cases 为 CSV。"""
        import csv

        bad_cases = self.get_bad_cases(faithfulness_threshold)
        if not bad_cases:
            return 0

        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "trace_id", "question", "answer", "faithfulness", "user_feedback",
                "total_latency_ms", "model", "error",
                "rewrite_ms", "retrieve_ms", "rerank_ms", "generate_ms",
                "retrieved_chunks", "error_step",
            ])

            for t in bad_cases:
                # 找出失败步骤
                error_step = ""
                for s in t.spans:
                    if s.level == "ERROR":
                        error_step = s.name
                        break

                # 各步骤延迟
                span_latencies = {s.name: s.latency_ms for s in t.spans}

                writer.writerow([
                    t.trace_id, t.question, t.answer[:200],
                    t.scores.get("faithfulness", ""), t.scores.get("user_feedback", ""),
                    t.total_latency_ms, t.model, t.error or "",
                    span_latencies.get("rewrite", 0),
                    span_latencies.get("retrieve", 0),
                    span_latencies.get("rerank", 0),
                    span_latencies.get("generate", 0),
                    len([s for s in t.spans if s.name == "retrieve"]),
                    error_step,
                ])

        return len(bad_cases)

    # -- 内部方法 -------------------------------------------------------------

    def _save_to_db(self, trace: TraceRecord):
        """保存 Trace 到 SQLite。"""
        self._db_conn.execute(
            """INSERT OR REPLACE INTO traces
               (trace_id, session_id, user_id, kb_id, question, answer,
                spans_json, scores_json, metadata_json, tags_json,
                created_at, total_latency_ms, total_tokens, model, error)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                trace.trace_id, trace.session_id, trace.user_id, trace.kb_id,
                trace.question, trace.answer,
                json.dumps([s.__dict__ for s in trace.spans], ensure_ascii=False, default=str),
                json.dumps(trace.scores, ensure_ascii=False),
                json.dumps(trace.metadata, ensure_ascii=False),
                json.dumps(trace.tags, ensure_ascii=False),
                trace.created_at, trace.total_latency_ms, trace.total_tokens,
                trace.model, trace.error,
            ),
        )
        self._db_conn.commit()

    def _update_db_scores(self, trace_id: str, scores: dict):
        """更新 Trace 的评分。"""
        self._db_conn.execute(
            "UPDATE traces SET scores_json = ? WHERE trace_id = ?",
            (json.dumps(scores, ensure_ascii=False), trace_id),
        )
        self._db_conn.commit()

    def _row_to_trace(self, row) -> TraceRecord:
        """将数据库行转为 TraceRecord。"""
        spans_data = json.loads(row["spans_json"]) if row["spans_json"] else []
        spans = [
            SpanData(
                name=s["name"],
                start_time=s.get("start_time", 0),
                end_time=s.get("end_time", 0),
                input_data=s.get("input_data", {}),
                output_data=s.get("output_data", {}),
                metadata=s.get("metadata", {}),
                level=s.get("level", "DEFAULT"),
                status_message=s.get("status_message", ""),
            )
            for s in spans_data
        ]

        return TraceRecord(
            trace_id=row["trace_id"],
            session_id=row["session_id"],
            user_id=row["user_id"],
            kb_id=row["kb_id"],
            question=row["question"],
            answer=row["answer"] or "",
            spans=spans,
            scores=json.loads(row["scores_json"]) if row["scores_json"] else {},
            metadata=json.loads(row["metadata_json"]) if row["metadata_json"] else {},
            tags=json.loads(row["tags_json"]) if row["tags_json"] else [],
            created_at=row["created_at"],
            total_latency_ms=row["total_latency_ms"] or 0,
            total_tokens=row["total_tokens"] or 0,
            model=row["model"] or "",
            error=row["error"],
        )


# ---------------------------------------------------------------------------
# 全局单例
# ---------------------------------------------------------------------------

_tracer: LangfuseTracer | None = None


def get_tracer() -> LangfuseTracer:
    """获取全局 Tracer 单例。"""
    global _tracer
    if _tracer is None:
        from backend.config.settings import LANGFUSE_CONFIG
        _tracer = LangfuseTracer(LANGFUSE_CONFIG)
    return _tracer

"""
Langfuse 追踪器 — RAG 全链路 Trace 记录。

追踪链路：Query → Rewrite → Filter → Retrieve → Rerank → Generate
自动记录：Query、Retrieved Chunks、LLM Input/Output、Latency、Token Cost

Langfuse 可用时通过 SDK 上报；业务摘要统一写入 PostgreSQL 可观测表。
"""

from __future__ import annotations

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

    Langfuse SDK provider integration. Local state only exists for the lifetime of
    an in-flight request; PostgreSQL is the authoritative business trace summary.
    """

    def __init__(self, config: dict | None = None):
        cfg = config or {}
        self._enabled = cfg.get("enabled", True)

        # Langfuse 客户端（延迟初始化）
        self._langfuse = None
        self._langfuse_enabled = False

        # 仅保存进行中的 Trace，不作为查询或持久化数据源。
        self._traces: dict[str, TraceRecord] = {}
        if self._enabled:
            self._init_langfuse(cfg)

    def _init_langfuse(self, cfg: dict):
        """初始化 Langfuse SDK。"""
        public_key = cfg.get("public_key", "")
        secret_key = cfg.get("secret_key", "")
        if not public_key or not secret_key:
            _logger.info("Langfuse 凭证未配置，Provider 上报已禁用")
            return
        try:
            from langfuse import Langfuse

            self._langfuse = Langfuse(
                public_key=public_key,
                secret_key=secret_key,
                host=cfg.get("host", "https://cloud.langfuse.com"),
            )
            self._langfuse_enabled = True
        except Exception as e:
            _logger.warning("Langfuse SDK 初始化失败，Provider 上报已禁用: %s", e)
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
        trace_id: str | None = None,
    ) -> str:
        """开始新 Trace，返回 trace_id。"""
        trace_id = trace_id or str(uuid.uuid4())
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
        self._traces.pop(trace_id, None)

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

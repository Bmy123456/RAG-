"""
监控 API — Trace 查询、Bad Case 导出、告警查看、Dashboard 数据。

所有接口需要管理员权限。
"""

from __future__ import annotations

import json
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from backend.api.auth import require_admin
from backend.db.session import get_db
from backend.models.user import User

router = APIRouter(prefix="/api/monitoring", tags=["monitoring"])


# ---------------------------------------------------------------------------
# 请求/响应模型
# ---------------------------------------------------------------------------

class TraceQueryRequest(BaseModel):
    user_id: int | None = None
    session_id: str | None = None
    min_faithfulness: float | None = None
    max_faithfulness: float | None = None
    has_negative_feedback: bool = False
    limit: int = 50
    offset: int = 0


class ScoreRequest(BaseModel):
    trace_id: str
    name: str
    value: float
    comment: str = ""


class AlertCheckRequest(BaseModel):
    faithfulness: float | None = None
    context_recall: float | None = None
    latency_p99_ms: float | None = None
    tokens_used: int | None = None
    error_rate: float | None = None
    empty_retrieval_rate: float | None = None


# ---------------------------------------------------------------------------
# Trace 查询
# ---------------------------------------------------------------------------

@router.post("/traces/query")
async def query_traces(
    req: TraceQueryRequest,
    user: User = Depends(require_admin),
):
    """查询 Traces（支持多维过滤）。"""
    from backend.monitoring.langfuse_tracer import get_tracer

    tracer = get_tracer()
    traces = tracer.query_traces(
        user_id=req.user_id,
        session_id=req.session_id,
        min_faithfulness=req.min_faithfulness,
        max_faithfulness=req.max_faithfulness,
        has_negative_feedback=req.has_negative_feedback,
        limit=req.limit,
        offset=req.offset,
    )

    return {
        "total": len(traces),
        "traces": [t.to_dict() for t in traces],
    }


@router.get("/traces/{trace_id}")
async def get_trace(
    trace_id: str,
    user: User = Depends(require_admin),
):
    """获取单个 Trace 详情（含完整链路）。"""
    from backend.monitoring.langfuse_tracer import get_tracer

    tracer = get_tracer()
    trace = tracer.get_trace(trace_id)
    if not trace:
        raise HTTPException(status_code=404, detail="Trace 不存在")

    return trace.to_dict()


# ---------------------------------------------------------------------------
# Score 关联
# ---------------------------------------------------------------------------

@router.post("/traces/score")
async def add_score(
    req: ScoreRequest,
    user: User = Depends(require_admin),
):
    """为 Trace 添加评分（RAGAS 分数 / 用户反馈）。"""
    from backend.monitoring.langfuse_tracer import get_tracer

    tracer = get_tracer()
    tracer.add_score(
        trace_id=req.trace_id,
        name=req.name,
        value=req.value,
        comment=req.comment,
    )

    return {"ok": True, "trace_id": req.trace_id, "name": req.name, "value": req.value}


# ---------------------------------------------------------------------------
# Bad Case 挖掘
# ---------------------------------------------------------------------------

@router.get("/bad-cases")
async def get_bad_cases(
    faithfulness_threshold: float = Query(default=0.6, description="Faithfulness 阈值"),
    limit: int = Query(default=100),
    user: User = Depends(require_admin),
):
    """获取 Bad Cases：faithfulness < 阈值 或 用户反馈为负。"""
    from backend.monitoring.langfuse_tracer import get_tracer

    tracer = get_tracer()
    bad_cases = tracer.get_bad_cases(faithfulness_threshold, limit)

    return {
        "total": len(bad_cases),
        "thresholds": {"faithfulness": faithfulness_threshold},
        "cases": [t.to_dict() for t in bad_cases],
    }


@router.get("/bad-cases/export")
async def export_bad_cases(
    faithfulness_threshold: float = Query(default=0.6),
    user: User = Depends(require_admin),
):
    """导出 Bad Cases 为 CSV（供人工分析）。"""
    from backend.monitoring.langfuse_tracer import get_tracer
    import io
    import csv

    tracer = get_tracer()
    bad_cases = tracer.get_bad_cases(faithfulness_threshold)

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "trace_id", "question", "answer", "faithfulness", "user_feedback",
        "total_latency_ms", "model", "error",
        "rewrite_ms", "retrieve_ms", "rerank_ms", "generate_ms",
        "error_step",
    ])

    for t in bad_cases:
        error_step = ""
        for s in t.spans:
            if s.level == "ERROR":
                error_step = s.name
                break

        span_latencies = {s.name: s.latency_ms for s in t.spans}

        writer.writerow([
            t.trace_id, t.question, t.answer[:200],
            t.scores.get("faithfulness", ""), t.scores.get("user_feedback", ""),
            t.total_latency_ms, t.model, t.error or "",
            span_latencies.get("rewrite", 0),
            span_latencies.get("retrieve", 0),
            span_latencies.get("rerank", 0),
            span_latencies.get("generate", 0),
            error_step,
        ])

    output.seek(0)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=bad_cases_{timestamp}.csv"},
    )


# ---------------------------------------------------------------------------
# 告警系统
# ---------------------------------------------------------------------------

@router.get("/alerts")
async def get_alerts(
    hours: int = Query(default=24),
    level: str | None = Query(default=None, description="P0/P1/P2/P3"),
    user: User = Depends(require_admin),
):
    """获取最近告警。"""
    from backend.monitoring.alerting import get_alerting_engine, AlertLevel

    engine = get_alerting_engine()
    alert_level = None
    if level:
        alert_level = AlertLevel[level]

    alerts = engine.get_recent_alerts(hours, alert_level)

    return {
        "total": len(alerts),
        "summary": engine.get_alert_summary(),
        "alerts": [
            {
                "level": a.level.name,
                "name": a.name,
                "message": a.message,
                "metric_value": a.metric_value,
                "threshold": a.threshold,
                "action": a.action,
                "timestamp": a.timestamp,
                "resolved": a.resolved,
            }
            for a in alerts
        ],
    }


@router.post("/alerts/check")
async def check_alerts(
    req: AlertCheckRequest,
    user: User = Depends(require_admin),
):
    """手动触发告警检查。"""
    from backend.monitoring.alerting import get_alerting_engine

    engine = get_alerting_engine()
    metrics = {}
    if req.faithfulness is not None:
        metrics["faithfulness"] = req.faithfulness
    if req.context_recall is not None:
        metrics["context_recall"] = req.context_recall
    if req.latency_p99_ms is not None:
        metrics["latency_p99_ms"] = req.latency_p99_ms
    if req.tokens_used is not None:
        metrics["tokens_used"] = req.tokens_used
    if req.error_rate is not None:
        metrics["error_rate"] = req.error_rate
    if req.empty_retrieval_rate is not None:
        metrics["empty_retrieval_rate"] = req.empty_retrieval_rate

    alerts = engine.check_all(metrics)

    return {
        "triggered": len(alerts),
        "degraded_mode": engine.is_degraded,
        "alerts": [
            {
                "level": a.level.name,
                "name": a.name,
                "message": a.message,
                "action": a.action,
            }
            for a in alerts
        ],
    }


@router.post("/alerts/reset")
async def reset_degraded_mode(
    user: User = Depends(require_admin),
):
    """手动退出降级模式。"""
    from backend.monitoring.alerting import get_alerting_engine

    engine = get_alerting_engine()
    engine.reset_degraded_mode()

    return {"ok": True, "degraded_mode": False}


# ---------------------------------------------------------------------------
# Dashboard 统计
# ---------------------------------------------------------------------------

@router.get("/stats")
async def get_monitoring_stats(
    hours: int = Query(default=24),
    user: User = Depends(require_admin),
):
    """获取监控统计概览。"""
    from backend.monitoring.langfuse_tracer import get_tracer
    from backend.monitoring.alerting import get_alerting_engine

    tracer = get_tracer()
    engine = get_alerting_engine()

    stats = tracer.get_stats(hours)
    alert_summary = engine.get_alert_summary()

    return {
        "period_hours": hours,
        "queries": stats,
        "alerts": alert_summary,
    }


# ---------------------------------------------------------------------------
# 性能监控
# ---------------------------------------------------------------------------

@router.get("/perf")
async def get_perf_dashboard(
    hours: int = Query(default=24),
    user: User = Depends(require_admin),
):
    """获取性能监控仪表盘。"""
    from backend.monitoring.perf_monitor import get_perf_monitor

    pm = get_perf_monitor()
    return pm.get_dashboard(hours)


@router.get("/perf/latency")
async def get_perf_latency(
    hours: int = Query(default=1),
    user: User = Depends(require_admin),
):
    """获取延迟统计。"""
    from backend.monitoring.perf_monitor import get_perf_monitor

    pm = get_perf_monitor()
    return pm.get_latency_stats(hours)


@router.get("/perf/cost")
async def get_perf_cost(
    hours: int = Query(default=24),
    user: User = Depends(require_admin),
):
    """获取 Token 成本统计（按模型/租户拆分）。"""
    from backend.monitoring.perf_monitor import get_perf_monitor

    pm = get_perf_monitor()
    return pm.get_cost_stats(hours)


@router.get("/perf/errors")
async def get_perf_errors(
    hours: int = Query(default=24),
    user: User = Depends(require_admin),
):
    """获取错误统计（含 embedding_errors_total）。"""
    from backend.monitoring.perf_monitor import get_perf_monitor

    pm = get_perf_monitor()
    return pm.get_error_stats(hours)


@router.get("/perf/recall")
async def get_perf_recall(
    hours: int = Query(default=24),
    user: User = Depends(require_admin),
):
    """获取实时召回率统计。"""
    from backend.monitoring.perf_monitor import get_perf_monitor

    pm = get_perf_monitor()
    return pm.get_recall_stats(hours)


class RecallFeedbackRequest(BaseModel):
    question: str
    retrieved_chunk_ids: list[str]
    relevant_chunk_ids: list[str]


@router.post("/perf/recall/feedback")
async def submit_recall_feedback(
    req: RecallFeedbackRequest,
    user: User = Depends(require_admin),
):
    """提交召回率反馈（用户标记哪些 chunk 是相关的）。"""
    from backend.monitoring.perf_monitor import get_perf_monitor

    pm = get_perf_monitor()
    pm.record_recall(
        question=req.question,
        retrieved_chunk_ids=req.retrieved_chunk_ids,
        relevant_chunk_ids=req.relevant_chunk_ids,
        user_id=user.id,
    )
    return {"ok": True}

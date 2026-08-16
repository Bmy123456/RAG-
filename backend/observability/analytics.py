from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta
from typing import Iterable

from sqlalchemy import func
from sqlalchemy.orm import Session

from backend.config.settings import OBSERVABILITY_ALERT_THRESHOLDS
from backend.models.feedback import Feedback
from backend.models.observability import (
    IngestionRun,
    RAGEvaluation,
    RAGQueryRun,
    RAGRetrievalResult,
)


def _percentile(values: Iterable[float | int | None], percentile: int) -> float:
    sorted_values = sorted(float(value) for value in values if value is not None)
    if not sorted_values:
        return 0.0
    position = (len(sorted_values) - 1) * percentile / 100
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    return sorted_values[lower] + (position - lower) * (
        sorted_values[upper] - sorted_values[lower]
    )


def _hour_key(value: datetime) -> str:
    return value.replace(minute=0, second=0, microsecond=0).isoformat()


def _average(values: Iterable[float | int | None]) -> float:
    present = [float(value) for value in values if value is not None]
    return sum(present) / len(present) if present else 0.0


def build_dashboard_analytics(
    db: Session,
    tenant_id: int,
    hours: int = 24,
    expensive_limit: int = 10,
    now: datetime | None = None,
) -> dict:
    """Build the tenant-scoped business monitoring view from PostgreSQL summaries.

    Prometheus remains the runtime metrics source and Langfuse remains the LLM trace
    provider. This view deliberately uses only the authoritative observability tables
    and user feedback, so it works consistently across workers and API replicas.
    """
    current = now or datetime.utcnow()
    since = current - timedelta(hours=hours)
    runs = db.query(RAGQueryRun).filter(
        RAGQueryRun.tenant_id == tenant_id,
        RAGQueryRun.started_at >= since,
    ).order_by(RAGQueryRun.started_at.asc()).all()
    run_ids = [run.id for run in runs]

    retrieval_rows = []
    evaluation_rows = []
    if run_ids:
        retrieval_rows = db.query(RAGRetrievalResult).filter(
            RAGRetrievalResult.tenant_id == tenant_id,
            RAGRetrievalResult.query_run_id.in_(run_ids),
        ).all()
        evaluation_rows = db.query(RAGEvaluation).filter(
            RAGEvaluation.tenant_id == tenant_id,
            RAGEvaluation.query_run_id.in_(run_ids),
        ).all()

    feedback_rows = db.query(Feedback).filter(
        Feedback.tenant_id == tenant_id,
        Feedback.created_at >= since,
        Feedback.feedback_type.in_(("useful", "useless")),
    ).all()
    ingestion_query = db.query(IngestionRun).filter(
        IngestionRun.tenant_id == tenant_id,
        IngestionRun.started_at >= since,
    )
    ingestion_total = ingestion_query.count()
    ingestion_success = ingestion_query.filter(
        IngestionRun.status.in_(("completed", "unchanged"))
    ).count()

    retrieval_by_run: dict[int, list[RAGRetrievalResult]] = defaultdict(list)
    for result in retrieval_rows:
        retrieval_by_run[result.query_run_id].append(result)
    evaluations_by_run: dict[int, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    all_quality: dict[str, list[float]] = defaultdict(list)
    for evaluation in evaluation_rows:
        if evaluation.score is None:
            continue
        evaluations_by_run[evaluation.query_run_id][evaluation.metric_name].append(
            float(evaluation.score)
        )
        all_quality[evaluation.metric_name].append(float(evaluation.score))

    total = len(runs)
    successful = sum(run.status == "completed" for run in runs)
    failed = sum(run.status in {"failed", "error", "timeout"} for run in runs)
    useful = sum(row.feedback_type == "useful" for row in feedback_rows)
    useless = sum(row.feedback_type == "useless" for row in feedback_rows)
    empty_runs = [run for run in runs if not retrieval_by_run.get(run.id)]
    unique_documents = {
        result.document_id for result in retrieval_rows if result.document_id is not None
    }
    top_scores = []
    for results in retrieval_by_run.values():
        scores = [
            result.rerank_score
            if result.rerank_score is not None
            else result.fusion_score
            for result in results
            if result.rerank_score is not None or result.fusion_score is not None
        ]
        if scores:
            top_scores.append(max(scores))

    overview = {
        "period_hours": hours,
        "requests": total,
        "success_rate": successful / total if total else 1.0,
        "error_rate": failed / total if total else 0.0,
        "avg_latency_ms": round(_average(run.total_duration_ms for run in runs), 2),
        "p95_latency_ms": round(_percentile((run.total_duration_ms for run in runs), 95), 2),
        "avg_ttft_ms": round(_average(run.ttft_ms for run in runs), 2),
        "total_tokens": sum(run.total_tokens or 0 for run in runs),
        "cost_usd": round(sum(run.cost_usd or 0 for run in runs), 6),
        "satisfaction_rate": useful / (useful + useless) if useful + useless else 1.0,
        "abstention_rate": sum(bool(run.abstained) for run in runs) / total if total else 0.0,
        "quality": {
            name: round(_average(scores), 4) for name, scores in all_quality.items()
        },
        "ingestion_success_rate": (
            ingestion_success / ingestion_total if ingestion_total else 1.0
        ),
    }

    bucket_start = current.replace(minute=0, second=0, microsecond=0)
    bucket_keys = [
        _hour_key(bucket_start - timedelta(hours=offset))
        for offset in range(hours - 1, -1, -1)
    ]
    runs_by_hour: dict[str, list[RAGQueryRun]] = defaultdict(list)
    for run in runs:
        runs_by_hour[_hour_key(run.started_at)].append(run)
    trends = []
    for key in bucket_keys:
        bucket_runs = runs_by_hour.get(key, [])
        bucket_empty = sum(not retrieval_by_run.get(run.id) for run in bucket_runs)
        metric_values: dict[str, list[float]] = defaultdict(list)
        for run in bucket_runs:
            for metric_name, scores in evaluations_by_run.get(run.id, {}).items():
                metric_values[metric_name].extend(scores)
        trends.append({
            "hour": key,
            "requests": len(bucket_runs),
            "errors": sum(
                run.status in {"failed", "error", "timeout"} for run in bucket_runs
            ),
            "avg_latency_ms": round(
                _average(run.total_duration_ms for run in bucket_runs), 2
            ),
            "p95_latency_ms": round(
                _percentile((run.total_duration_ms for run in bucket_runs), 95), 2
            ),
            "avg_ttft_ms": round(_average(run.ttft_ms for run in bucket_runs), 2),
            "total_tokens": sum(run.total_tokens or 0 for run in bucket_runs),
            "cost_usd": round(sum(run.cost_usd or 0 for run in bucket_runs), 6),
            "empty_retrieval_rate": (
                bucket_empty / len(bucket_runs) if bucket_runs else 0.0
            ),
            "faithfulness": round(_average(metric_values.get("faithfulness", [])), 4),
            "citation_coverage": round(
                _average(metric_values.get("citation_coverage", [])), 4
            ),
        })

    retrieval = {
        "total_queries": total,
        "empty_queries": len(empty_runs),
        "empty_rate": len(empty_runs) / total if total else 0.0,
        "retrieved_chunks": len(retrieval_rows),
        "unique_documents": len(unique_documents),
        "avg_top_score": round(_average(top_scores), 4),
    }
    expensive_queries = [
        {
            "trace_id": run.trace_id,
            "question": run.question_redacted or "",
            "total_tokens": run.total_tokens,
            "cost_usd": run.cost_usd,
            "model": run.model,
            "duration_ms": run.total_duration_ms,
            "started_at": run.started_at.isoformat() if run.started_at else None,
        }
        for run in sorted(
            runs,
            key=lambda item: (item.cost_usd or 0, item.total_tokens or 0),
            reverse=True,
        )[:expensive_limit]
    ]

    pending_feedback = db.query(func.count(Feedback.id)).filter(
        Feedback.tenant_id == tenant_id,
        Feedback.status == "pending",
    ).scalar() or 0
    today_start = current.replace(hour=0, minute=0, second=0, microsecond=0)
    today_tokens = db.query(func.sum(RAGQueryRun.total_tokens)).filter(
        RAGQueryRun.tenant_id == tenant_id,
        RAGQueryRun.started_at >= today_start,
    ).scalar() or 0
    alerts = _build_alerts(
        overview=overview,
        retrieval=retrieval,
        feedback_count=useful + useless,
        pending_feedback=int(pending_feedback),
        today_tokens=int(today_tokens),
        now=current,
    )
    return {
        "overview": overview,
        "trends": trends,
        "retrieval": retrieval,
        "expensive_queries": expensive_queries,
        "alerts": alerts,
    }


def _build_alerts(
    *,
    overview: dict,
    retrieval: dict,
    feedback_count: int,
    pending_feedback: int,
    today_tokens: int,
    now: datetime,
) -> list[dict]:
    thresholds = OBSERVABILITY_ALERT_THRESHOLDS
    alerts: list[dict] = []

    def add(level: str, code: str, message: str) -> None:
        alerts.append({
            "level": level,
            "code": code,
            "message": message,
            "timestamp": now.isoformat(),
        })

    if overview["requests"] and overview["error_rate"] > thresholds.error_rate:
        add("critical", "query_error_rate", f"查询错误率 {overview['error_rate']:.1%} 超过阈值")
    faithfulness = overview["quality"].get("faithfulness")
    if faithfulness is not None and faithfulness < thresholds.faithfulness_critical:
        add("critical", "faithfulness", f"忠实度 {faithfulness:.1%} 低于临界值")
    elif faithfulness is not None and faithfulness < thresholds.faithfulness_warning:
        add("warning", "faithfulness", f"忠实度 {faithfulness:.1%} 低于预警值")
    if overview["p95_latency_ms"] > thresholds.p95_latency_ms:
        add("warning", "p95_latency", f"P95 延迟 {overview['p95_latency_ms']:.0f}ms 超过阈值")
    if retrieval["total_queries"] and retrieval["empty_rate"] > thresholds.empty_retrieval_rate:
        add("warning", "empty_retrieval", f"空召回率 {retrieval['empty_rate']:.1%} 超过阈值")
    if feedback_count >= thresholds.minimum_feedback_count:
        dislike_rate = 1 - overview["satisfaction_rate"]
        if dislike_rate > thresholds.dislike_rate:
            add("warning", "dislike_rate", f"用户点踩率 {dislike_rate:.1%} 超过阈值")
    if pending_feedback > thresholds.pending_feedback:
        add("warning", "pending_feedback", f"当前有 {pending_feedback} 条反馈待处理")
    if today_tokens > thresholds.daily_token_budget:
        add("critical", "daily_token_budget", f"今日 Token {today_tokens:,} 已超过预算")
    elif today_tokens > thresholds.daily_token_budget * thresholds.token_warning_ratio:
        add("warning", "daily_token_budget", f"今日 Token 已使用预算的 {today_tokens / thresholds.daily_token_budget:.0%}")
    return alerts

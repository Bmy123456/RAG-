from __future__ import annotations

import json
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import func
from sqlalchemy.orm import Session

from backend.api.auth import require_admin
from backend.config.settings import LANGFUSE_CONFIG, OBSERVABILITY_CONFIG
from backend.db.session import get_db
from backend.models.observability import (
    EvaluationRun,
    EvaluationDataset,
    EvaluationDatasetItem,
    EvaluationVariant,
    IngestionAttempt,
    IngestionRun,
    RAGEvaluation,
    RAGQueryRun,
    RAGRetrievalResult,
)
from backend.models.user import User
from backend.observability.links import observability_links
from backend.observability.analytics import build_dashboard_analytics

router = APIRouter(prefix="/api/observability", tags=["observability"])


class EvaluationDatasetCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    description: str = ""
    kb_id: int | None = None


class EvaluationItemCreate(BaseModel):
    question: str = Field(min_length=1)
    reference_answer: str | None = None
    relevant_document_ids: list[int] = Field(default_factory=list)
    relevant_chunk_ids: list[str] = Field(default_factory=list)
    metadata: dict = Field(default_factory=dict)


class EvaluationRunCreate(BaseModel):
    dataset_id: int
    name: str = Field(min_length=1, max_length=200)
    variants: list[dict] = Field(default_factory=list)
    pipeline_fingerprint: str | None = None


def _parse_json(value: str | None, default):
    try:
        return json.loads(value) if value else default
    except (TypeError, json.JSONDecodeError):
        return default


def _run_summary(row: RAGQueryRun) -> dict:
    return {
        "id": row.id,
        "trace_id": row.trace_id,
        "request_id": row.request_id,
        "conversation_id": row.conversation_id,
        "kb_id": row.kb_id,
        "rag_mode": row.rag_mode,
        "retrieval_strategy": row.retrieval_strategy,
        "retrieval_backend": row.retrieval_backend,
        "pipeline_fingerprint": row.pipeline_fingerprint,
        "model": row.model,
        "status": row.status,
        "error_type": row.error_type,
        "duration_ms": row.total_duration_ms,
        "ttft_ms": row.ttft_ms,
        "total_tokens": row.total_tokens,
        "cost_usd": row.cost_usd,
        "claim_count": row.claim_count,
        "citation_count": row.citation_count,
        "unsupported_claim_count": row.unsupported_claim_count,
        "abstained": row.abstained,
        "cache_type": row.cache_type,
        "question": row.question_redacted,
        "answer": row.answer_redacted,
        "metadata": _parse_json(row.metadata_json, {}),
        "started_at": row.started_at.isoformat() if row.started_at else None,
        "completed_at": row.completed_at.isoformat() if row.completed_at else None,
        "links": observability_links(
            row.trace_id,
            grafana_url=OBSERVABILITY_CONFIG.grafana_url,
            langfuse_url=LANGFUSE_CONFIG.host if LANGFUSE_CONFIG.enabled else "",
        ),
    }


@router.get("/overview")
def overview(
    hours: int = Query(24, ge=1, le=24 * 30),
    user: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    return build_dashboard_analytics(db, user.tenant_id, hours=hours)["overview"]


@router.get("/dashboard")
def dashboard(
    hours: int = Query(24, ge=1, le=24 * 30),
    expensive_limit: int = Query(10, ge=1, le=50),
    user: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    """Unified tenant-scoped business monitoring data for the admin UI."""
    return build_dashboard_analytics(
        db,
        user.tenant_id,
        hours=hours,
        expensive_limit=expensive_limit,
    )


@router.get("/traces")
def list_traces(
    trace_id: str | None = None,
    kb_id: int | None = None,
    model: str | None = None,
    strategy: str | None = None,
    status: str | None = None,
    low_quality_below: float | None = Query(None, ge=0, le=1),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    user: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    query = db.query(RAGQueryRun).filter(RAGQueryRun.tenant_id == user.tenant_id)
    if trace_id:
        query = query.filter(RAGQueryRun.trace_id == trace_id)
    if kb_id is not None:
        query = query.filter(RAGQueryRun.kb_id == kb_id)
    if model:
        query = query.filter(RAGQueryRun.model == model)
    if strategy:
        query = query.filter(RAGQueryRun.retrieval_strategy == strategy)
    if status:
        query = query.filter(RAGQueryRun.status == status)
    if low_quality_below is not None:
        low_ids = db.query(RAGEvaluation.query_run_id).filter(
            RAGEvaluation.tenant_id == user.tenant_id,
            RAGEvaluation.metric_name.in_(("faithfulness", "citation_coverage")),
            RAGEvaluation.score < low_quality_below,
        )
        query = query.filter(RAGQueryRun.id.in_(low_ids))
    total = query.count()
    rows = query.order_by(RAGQueryRun.started_at.desc()).offset(offset).limit(limit).all()
    return {"total": total, "items": [_run_summary(row) for row in rows]}


@router.get("/traces/{trace_id}")
def trace_detail(
    trace_id: str,
    user: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    row = db.query(RAGQueryRun).filter(
        RAGQueryRun.trace_id == trace_id,
        RAGQueryRun.tenant_id == user.tenant_id,
    ).first()
    if row is None:
        raise HTTPException(status_code=404, detail="Trace 不存在")
    retrieval = db.query(RAGRetrievalResult).filter(
        RAGRetrievalResult.query_run_id == row.id,
        RAGRetrievalResult.tenant_id == user.tenant_id,
    ).order_by(RAGRetrievalResult.rank).all()
    evaluations = db.query(RAGEvaluation).filter(
        RAGEvaluation.query_run_id == row.id,
        RAGEvaluation.tenant_id == user.tenant_id,
    ).all()
    return {
        **_run_summary(row),
        "retrieval_results": [{
            "rank": item.rank,
            "document_id": item.document_id,
            "document_version": item.document_version,
            "chunk_id": item.chunk_id,
            "dense_rank": item.dense_rank,
            "dense_score": item.dense_score,
            "sparse_rank": item.sparse_rank,
            "sparse_score": item.sparse_score,
            "fusion_rank": item.fusion_rank,
            "fusion_score": item.fusion_score,
            "rerank_rank": item.rerank_rank,
            "rerank_score": item.rerank_score,
            "included_in_context": item.included_in_context,
            "cited": item.cited,
            "neighbor": item.neighbor,
            "start_char": item.start_char,
            "end_char": item.end_char,
            "metadata": _parse_json(item.metadata_json, {}),
        } for item in retrieval],
        "evaluations": [{
            "metric": item.metric_name,
            "score": item.score,
            "passed": item.passed,
            "evaluator": item.evaluator,
            "created_at": item.created_at.isoformat(),
        } for item in evaluations],
    }


@router.get("/ingestion-runs")
def list_ingestion_runs(
    kb_id: int | None = None,
    document_id: int | None = None,
    status: str | None = None,
    limit: int = Query(50, ge=1, le=200),
    user: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    query = db.query(IngestionRun).filter(IngestionRun.tenant_id == user.tenant_id)
    if kb_id is not None:
        query = query.filter(IngestionRun.kb_id == kb_id)
    if document_id is not None:
        query = query.filter(IngestionRun.document_id == document_id)
    if status:
        query = query.filter(IngestionRun.status == status)
    rows = query.order_by(IngestionRun.started_at.desc()).limit(limit).all()
    return [{
        "id": row.id, "trace_id": row.trace_id, "request_id": row.request_id,
        "kb_id": row.kb_id, "document_id": row.document_id, "trigger": row.trigger,
        "status": row.status, "failed_stage": row.failed_stage, "duration_ms": row.duration_ms,
        "added_chunks": row.added_chunks, "modified_chunks": row.modified_chunks,
        "deleted_chunks": row.deleted_chunks, "reused_chunks": row.reused_chunks,
        "total_chunks": row.total_chunks, "embedding_cache_hits": row.embedding_cache_hits,
        "actual_embedding_count": row.actual_embedding_count,
        "started_at": row.started_at.isoformat(),
        "completed_at": row.completed_at.isoformat() if row.completed_at else None,
    } for row in rows]


@router.get("/ingestion-runs/{run_id}")
def ingestion_detail(
    run_id: int,
    user: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    row = db.query(IngestionRun).filter(
        IngestionRun.id == run_id, IngestionRun.tenant_id == user.tenant_id,
    ).first()
    if row is None:
        raise HTTPException(status_code=404, detail="文档处理记录不存在")
    attempts = db.query(IngestionAttempt).filter(IngestionAttempt.ingestion_run_id == row.id).all()
    return {
        "run": {column.name: getattr(row, column.name) for column in row.__table__.columns},
        "attempts": [{column.name: getattr(item, column.name) for column in item.__table__.columns} for item in attempts],
    }


@router.get("/experiments/{run_id}")
def experiment_comparison(
    run_id: int,
    user: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    run = db.query(EvaluationRun).filter(
        EvaluationRun.id == run_id, EvaluationRun.tenant_id == user.tenant_id,
    ).first()
    if run is None:
        raise HTTPException(status_code=404, detail="评估运行不存在")
    variants = db.query(EvaluationVariant).filter(EvaluationVariant.evaluation_run_id == run.id).all()
    return {
        "run": {"id": run.id, "name": run.name, "status": run.status, "summary": _parse_json(run.summary_json, {})},
        "variants": [{
            "id": item.id, "name": item.name, "strategy": item.strategy,
            "configuration": _parse_json(item.configuration_json, {}),
            "metrics": _parse_json(item.metrics_json, {}),
            "latency_ms": item.latency_ms, "cost_usd": item.cost_usd,
        } for item in variants],
    }


@router.get("/evaluation-datasets")
def list_evaluation_datasets(
    user: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    rows = db.query(EvaluationDataset).filter(EvaluationDataset.tenant_id == user.tenant_id).order_by(EvaluationDataset.updated_at.desc()).all()
    return [{
        "id": row.id, "kb_id": row.kb_id, "name": row.name, "description": row.description,
        "version": row.version, "is_active": row.is_active,
        "item_count": db.query(EvaluationDatasetItem).filter(EvaluationDatasetItem.dataset_id == row.id).count(),
    } for row in rows]


@router.post("/evaluation-datasets")
def create_evaluation_dataset(
    payload: EvaluationDatasetCreate,
    user: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    if payload.kb_id is not None:
        from backend.models.document import KnowledgeBase
        exists = db.query(KnowledgeBase.id).filter(
            KnowledgeBase.id == payload.kb_id,
            KnowledgeBase.tenant_id == user.tenant_id,
        ).first()
        if exists is None:
            raise HTTPException(status_code=404, detail="知识库不存在")
    latest = db.query(func.max(EvaluationDataset.version)).filter(
        EvaluationDataset.tenant_id == user.tenant_id,
        EvaluationDataset.name == payload.name,
    ).scalar() or 0
    row = EvaluationDataset(
        tenant_id=user.tenant_id, kb_id=payload.kb_id, name=payload.name,
        description=payload.description, version=latest + 1, created_by=user.id,
    )
    db.add(row); db.commit(); db.refresh(row)
    return {"id": row.id, "version": row.version}


@router.post("/evaluation-datasets/{dataset_id}/items")
def add_evaluation_item(
    dataset_id: int,
    payload: EvaluationItemCreate,
    user: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    dataset = db.query(EvaluationDataset).filter(
        EvaluationDataset.id == dataset_id,
        EvaluationDataset.tenant_id == user.tenant_id,
    ).first()
    if dataset is None:
        raise HTTPException(status_code=404, detail="评估集不存在")
    row = EvaluationDatasetItem(
        dataset_id=dataset.id, question=payload.question,
        reference_answer=payload.reference_answer,
        relevant_document_ids_json=json.dumps(payload.relevant_document_ids),
        relevant_chunk_ids_json=json.dumps(payload.relevant_chunk_ids),
        metadata_json=json.dumps(payload.metadata, ensure_ascii=False),
    )
    db.add(row); dataset.updated_at = datetime.utcnow(); db.commit(); db.refresh(row)
    return {"id": row.id}


@router.post("/evaluation-runs", status_code=202)
def start_evaluation_run(
    payload: EvaluationRunCreate,
    user: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    dataset = db.query(EvaluationDataset).filter(
        EvaluationDataset.id == payload.dataset_id,
        EvaluationDataset.tenant_id == user.tenant_id,
    ).first()
    if dataset is None:
        raise HTTPException(status_code=404, detail="评估集不存在")
    variants = payload.variants or [
        {"name": "Dense", "strategy": "dense"},
        {"name": "BM25", "strategy": "sparse"},
        {"name": "Hybrid", "strategy": "hybrid"},
    ]
    run = EvaluationRun(
        tenant_id=user.tenant_id, dataset_id=dataset.id, name=payload.name,
        status="pending", started_by=user.id, pipeline_fingerprint=payload.pipeline_fingerprint,
        configuration_json=json.dumps({"variants": variants}, ensure_ascii=False),
    )
    db.add(run); db.commit(); db.refresh(run)
    from backend.config.settings import TASK_CONFIG
    if TASK_CONFIG.enabled:
        from backend.tasks.evaluation import run_offline_evaluation
        run_offline_evaluation.apply_async(
            kwargs={"evaluation_run_id": run.id, "headers": {"tenant_id": user.tenant_id, "user_id_hash": ""}},
            queue=TASK_CONFIG.evaluation_queue,
        )
    elif TASK_CONFIG.always_eager:
        from backend.tasks.evaluation import run_offline_evaluation
        run_offline_evaluation.run(run.id, {"tenant_id": user.tenant_id})
    return {"id": run.id, "status": run.status}

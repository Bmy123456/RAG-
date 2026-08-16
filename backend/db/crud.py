"""
CRUD 操作：知识库和文档的增删改查。
"""

from __future__ import annotations

import json

from sqlalchemy.orm import Session

from backend.core.access_control import accessible_kb_ids
from backend.models.document import (
    KnowledgeBase, KnowledgeBaseMember, Document, DocumentVersion, DocumentSource, DocumentSyncJob,
)
from backend.models.feedback import Feedback, QueryLog


# ===========================================================================
# 知识库 CRUD
# ===========================================================================

def create_kb(
    db: Session,
    name: str,
    description: str = "",
    user_id: int | None = None,
    is_public: bool = False,
    tenant_id: int = 1,
    retrieval_backend: str = "retrieval-pipeline",
) -> KnowledgeBase:
    """创建知识库"""
    kb = KnowledgeBase(
        tenant_id=tenant_id,
        name=name,
        description=description,
        user_id=user_id,
        is_public=is_public,
        retrieval_backend=retrieval_backend,
    )
    db.add(kb)
    db.flush()
    if user_id is not None:
        db.add(KnowledgeBaseMember(
            tenant_id=tenant_id,
            kb_id=kb.id,
            user_id=user_id,
            role="owner",
        ))
    db.commit()
    db.refresh(kb)
    return kb


def list_kbs(db: Session, user, include_public: bool = True) -> list[KnowledgeBase]:
    """列出知识库。

    结果始终限制在调用者租户内。普通用户可见自己拥有、成员授权以及
    （启用时）同租户公共知识库；租户管理员可见本租户全部知识库。
    """
    allowed_ids = accessible_kb_ids(db, user)
    if not allowed_ids:
        return []
    query = db.query(KnowledgeBase).filter(
        KnowledgeBase.tenant_id == user.tenant_id,
        KnowledgeBase.id.in_(allowed_ids),
    )
    if not include_public and user.role != "admin":
        member_ids = db.query(KnowledgeBaseMember.kb_id).filter(
            KnowledgeBaseMember.tenant_id == user.tenant_id,
            KnowledgeBaseMember.user_id == user.id,
        )
        query = query.filter(
            (KnowledgeBase.user_id == user.id) | (KnowledgeBase.id.in_(member_ids))
        )
    return query.order_by(KnowledgeBase.created_at.desc()).all()


def get_kb(db: Session, kb_id: int) -> KnowledgeBase | None:
    """获取知识库"""
    return db.query(KnowledgeBase).filter(KnowledgeBase.id == kb_id).first()


def update_kb(
    db: Session, kb_id: int, name: str | None = None,
    description: str | None = None, retrieval_backend: str | None = None,
) -> KnowledgeBase | None:
    """更新知识库"""
    kb = get_kb(db, kb_id)
    if not kb:
        return None
    if name is not None:
        kb.name = name
    if description is not None:
        kb.description = description
    if retrieval_backend is not None:
        kb.retrieval_backend = retrieval_backend
    db.commit()
    db.refresh(kb)
    return kb


def delete_kb(db: Session, kb_id: int) -> bool:
    """删除知识库（级联删除所有文档）"""
    kb = get_kb(db, kb_id)
    if not kb:
        return False
    db.delete(kb)
    db.commit()
    return True


def count_kbs(db: Session) -> int:
    """统计知识库数量"""
    return db.query(KnowledgeBase).count()


# ===========================================================================
# 文档 CRUD
# ===========================================================================

def create_document(
    db: Session,
    kb_id: int,
    filename: str,
    file_type: str = "",
    file_size: int = 0,
    file_path: str = "",
    source_scope: str = "upload",
    source_key: str | None = None,
) -> Document:
    """创建文档记录（初始状态 pending）"""
    kb = db.query(KnowledgeBase).filter(KnowledgeBase.id == kb_id).first()
    if kb is None:
        raise ValueError("knowledge base does not exist")
    doc = Document(
        tenant_id=kb.tenant_id,
        kb_id=kb_id,
        filename=filename,
        file_type=file_type,
        file_size=file_size,
        file_path=file_path,
        status="pending",
        source_scope=source_scope,
        source_key=source_key or filename,
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)
    return doc


def find_document_by_source(db: Session, kb_id: int, source_scope: str, source_key: str) -> Document | None:
    document = db.query(Document).filter(
        Document.kb_id == kb_id,
        Document.source_scope == source_scope,
        Document.source_key == source_key,
    ).first()
    if document or source_scope != "upload":
        return document
    return db.query(Document).filter(
        Document.kb_id == kb_id,
        Document.filename == source_key,
    ).first()


def create_document_version(
    db: Session,
    document_id: int,
    version_no: int,
    content_hash: str,
    processing_fingerprint: str,
    trigger: str,
) -> DocumentVersion:
    version = DocumentVersion(
        document_id=document_id,
        version_no=version_no,
        content_hash=content_hash,
        processing_fingerprint=processing_fingerprint,
        trigger=trigger,
        status="processing",
    )
    db.add(version)
    db.commit()
    db.refresh(version)
    return version


def get_active_document_version(db: Session, document_id: int) -> DocumentVersion | None:
    return db.query(DocumentVersion).filter(
        DocumentVersion.document_id == document_id,
        DocumentVersion.status == "active",
    ).order_by(DocumentVersion.version_no.desc()).first()


def update_document_version(
    db: Session,
    version_id: int,
    status: str,
    chunk_ids: list[str] | None = None,
    error_msg: str | None = None,
) -> DocumentVersion | None:
    version = db.query(DocumentVersion).filter(DocumentVersion.id == version_id).first()
    if not version:
        return None
    version.status = status
    if chunk_ids is not None:
        version.chunk_ids_json = json.dumps(chunk_ids, ensure_ascii=False)
        version.chunk_count = len(chunk_ids)
    if error_msg is not None:
        version.error_msg = error_msg
    if status == "active":
        from datetime import datetime
        version.activated_at = datetime.utcnow()
    db.commit()
    db.refresh(version)
    return version


def create_sync_job(
    db: Session,
    document_id: int | None,
    operation: str,
    trigger: str,
    source_id: int | None = None,
    event_id: str | None = None,
    target_hash: str | None = None,
) -> DocumentSyncJob:
    if event_id:
        existing = db.query(DocumentSyncJob).filter(DocumentSyncJob.event_id == event_id).first()
        if existing:
            return existing
    job = DocumentSyncJob(
        document_id=document_id,
        source_id=source_id,
        operation=operation,
        trigger=trigger,
        event_id=event_id,
        target_hash=target_hash,
    )
    db.add(job)
    db.commit()
    db.refresh(job)
    return job


def update_sync_job(db: Session, job_id: int, status: str, error_msg: str | None = None) -> DocumentSyncJob | None:
    job = db.query(DocumentSyncJob).filter(DocumentSyncJob.id == job_id).first()
    if not job:
        return None
    job.status = status
    if error_msg is not None:
        job.error_msg = error_msg
    if status == "processing":
        job.attempts += 1
    db.commit()
    db.refresh(job)
    return job


def list_documents(
    db: Session,
    kb_id: int,
    status: str | None = None,
) -> list[Document]:
    """列出知识库下的文档"""
    q = db.query(Document).filter(Document.kb_id == kb_id)
    if status:
        q = q.filter(Document.status == status)
    return q.order_by(Document.created_at.desc()).all()


def get_document(db: Session, doc_id: int) -> Document | None:
    """获取文档"""
    return db.query(Document).filter(Document.id == doc_id).first()


def update_document_status(
    db: Session,
    doc_id: int,
    status: str,
    error_msg: str | None = None,
    chunk_count: int | None = None,
    progress: int | None = None,
    progress_msg: str | None = None,
) -> Document | None:
    """更新文档状态和进度"""
    doc = get_document(db, doc_id)
    if not doc:
        return None
    doc.status = status
    if error_msg is not None:
        doc.error_msg = error_msg
    if chunk_count is not None:
        doc.chunk_count = chunk_count
    if progress is not None:
        doc.progress = progress
    if progress_msg is not None:
        doc.progress_msg = progress_msg
    db.commit()
    db.refresh(doc)
    return doc


def delete_document(db: Session, doc_id: int) -> bool:
    """删除文档"""
    doc = get_document(db, doc_id)
    if not doc:
        return False
    db.delete(doc)
    db.commit()
    return True


def count_documents(db: Session, kb_id: int | None = None, status: str | None = None) -> int:
    """统计文档数量"""
    q = db.query(Document)
    if kb_id is not None:
        q = q.filter(Document.kb_id == kb_id)
    if status:
        q = q.filter(Document.status == status)
    return q.count()


def get_all_documents(db: Session, status: str | None = None) -> list[Document]:
    """列出所有文档"""
    q = db.query(Document)
    if status:
        q = q.filter(Document.status == status)
    return q.order_by(Document.created_at.desc()).all()


# ===========================================================================
# 反馈 CRUD
# ===========================================================================

def create_feedback(
    db: Session,
    session_id: str,
    feedback_type: str,
    tenant_id: int = 1,
    message_index: int = 0,
    question: str = "",
    answer: str = "",
    reason: str = "",
    correction: str | None = None,
    user_id: int | None = None,
    kb_id: int | None = None,
    sources_json: str | None = None,
    claims_json: str | None = None,
    citations_json: str | None = None,
    answer_mode: str | None = None,
) -> Feedback:
    """创建反馈"""
    fb = Feedback(
        tenant_id=tenant_id,
        user_id=user_id,
        session_id=session_id,
        message_index=message_index,
        feedback_type=feedback_type,
        question=question,
        answer=answer,
        reason=reason,
        correction=correction,
        kb_id=kb_id,
        sources_json=sources_json,
        claims_json=claims_json,
        citations_json=citations_json,
        answer_mode=answer_mode,
    )
    db.add(fb)
    db.commit()
    db.refresh(fb)
    return fb


def get_feedback(db: Session, feedback_id: int) -> Feedback | None:
    """获取单条反馈"""
    return db.query(Feedback).filter(Feedback.id == feedback_id).first()


def list_feedbacks(
    db: Session,
    session_id: str | None = None,
    feedback_type: str | None = None,
    status: str | None = None,
    limit: int = 100,
    offset: int = 0,
    user_id: int | None = None,
    kb_id: int | None = None,
    created_after: str | None = None,
    tenant_id: int | None = None,
) -> tuple[list[Feedback], int]:
    """列出反馈，返回 (列表, 总数)"""
    q = db.query(Feedback)
    if tenant_id is not None:
        q = q.filter(Feedback.tenant_id == tenant_id)
    if session_id:
        q = q.filter(Feedback.session_id == session_id)
    if feedback_type:
        q = q.filter(Feedback.feedback_type == feedback_type)
    if status:
        q = q.filter(Feedback.status == status)
    if user_id is not None:
        q = q.filter(Feedback.user_id == user_id)
    if kb_id is not None:
        q = q.filter(Feedback.kb_id == kb_id)
    if created_after:
        from datetime import datetime as _dt
        try:
            dt = _dt.fromisoformat(created_after)
            q = q.filter(Feedback.created_at >= dt)
        except ValueError:
            pass
    total = q.count()
    items = q.order_by(Feedback.created_at.desc()).offset(offset).limit(limit).all()
    return items, total


def update_feedback_status(
    db: Session,
    feedback_id: int,
    status: str,
    admin_reply: str = "",
) -> Feedback | None:
    """管理员更新反馈状态"""
    fb = db.query(Feedback).filter(Feedback.id == feedback_id).first()
    if not fb:
        return None
    fb.status = status
    if admin_reply:
        fb.admin_reply = admin_reply
    if status in ("reviewed", "adopted", "dismissed"):
        from datetime import datetime
        fb.reviewed_at = datetime.utcnow()
    db.commit()
    db.refresh(fb)
    return fb


def get_feedback_stats(db: Session, user_id: int | None = None, tenant_id: int | None = None) -> dict:
    """反馈统计"""
    from sqlalchemy import func

    q = db.query(Feedback)
    if tenant_id is not None:
        q = q.filter(Feedback.tenant_id == tenant_id)
    if user_id is not None:
        q = q.filter(Feedback.user_id == user_id)
    total = q.count()
    useful = q.filter(Feedback.feedback_type == "useful").count()
    useless = q.filter(Feedback.feedback_type == "useless").count()
    corrections = q.filter(Feedback.feedback_type == "correction").count()
    return {
        "total": total,
        "useful": useful,
        "useless": useless,
        "corrections": corrections,
        "satisfaction_rate": useful / max(1, useful + useless),
    }


def get_feedback_trend(db: Session, days: int = 7, tenant_id: int | None = None) -> list[dict]:
    """近 N 天每日反馈数趋势"""
    from sqlalchemy import func
    from datetime import timedelta

    start = datetime.utcnow() - timedelta(days=days)
    rows = (
        db.query(
            func.date(Feedback.created_at).label("date"),
            func.count().label("count"),
        )
        .filter(Feedback.created_at >= start)
        .filter(Feedback.tenant_id == tenant_id if tenant_id is not None else True)
        .group_by(func.date(Feedback.created_at))
        .order_by(func.date(Feedback.created_at))
        .all()
    )
    # 补全无数据的日期
    result = []
    from datetime import datetime as _dt
    for i in range(days):
        d = (start + timedelta(days=i)).strftime("%Y-%m-%d")
        count = next((r.count for r in rows if str(r.date) == d), 0)
        result.append({"date": d, "count": count})
    return result

def get_feedback_distribution(db: Session, tenant_id: int | None = None) -> dict:
    """反馈类型分布"""
    from sqlalchemy import func

    q = db.query(Feedback.feedback_type, func.count().label("count"))
    if tenant_id is not None:
        q = q.filter(Feedback.tenant_id == tenant_id)
    rows = (
        q
        .group_by(Feedback.feedback_type)
        .all()
    )
    return {r.feedback_type: r.count for r in rows}


def get_pending_feedback_count(db: Session, tenant_id: int | None = None) -> int:
    """待处理反馈数"""
    q = db.query(Feedback).filter(Feedback.status == "pending")
    if tenant_id is not None:
        q = q.filter(Feedback.tenant_id == tenant_id)
    return q.count()


def get_feedback_export(db: Session, **filters) -> list[dict]:
    """导出反馈数据（返回字典列表）"""
    q = db.query(Feedback)
    if filters.get("tenant_id") is not None:
        q = q.filter(Feedback.tenant_id == filters["tenant_id"])
    if filters.get("feedback_type"):
        q = q.filter(Feedback.feedback_type == filters["feedback_type"])
    if filters.get("status"):
        q = q.filter(Feedback.status == filters["status"])
    if filters.get("kb_id"):
        q = q.filter(Feedback.kb_id == filters["kb_id"])
    if filters.get("created_after"):
        try:
            dt = datetime.fromisoformat(filters["created_after"])
            q = q.filter(Feedback.created_at >= dt)
        except ValueError:
            pass
    items = q.order_by(Feedback.created_at.desc()).all()
    return [f.to_dict() for f in items]


# ===========================================================================
# 查询日志 CRUD
# ===========================================================================

def create_query_log(db: Session, **kwargs) -> QueryLog:
    """创建查询日志"""
    log = QueryLog(**kwargs)
    db.add(log)
    db.commit()
    db.refresh(log)
    return log


def list_query_logs(
    db: Session,
    session_id: str | None = None,
    kb_id: int | None = None,
    limit: int = 100,
    offset: int = 0,
    user_id: int | None = None,
    tenant_id: int | None = None,
) -> list[QueryLog]:
    """列出查询日志"""
    q = db.query(QueryLog)
    if tenant_id is not None:
        q = q.filter(QueryLog.tenant_id == tenant_id)
    if session_id:
        q = q.filter(QueryLog.session_id == session_id)
    if kb_id is not None:
        q = q.filter(QueryLog.kb_id == kb_id)
    if user_id is not None:
        q = q.filter(QueryLog.user_id == user_id)
    return q.order_by(QueryLog.created_at.desc()).offset(offset).limit(limit).all()


def get_query_log_stats(db: Session, user_id: int | None = None, tenant_id: int | None = None) -> dict:
    """查询日志统计；指定 user_id 时仅统计该用户。"""
    from sqlalchemy import func

    base_query = db.query(QueryLog)
    if tenant_id is not None:
        base_query = base_query.filter(QueryLog.tenant_id == tenant_id)
    if user_id is not None:
        base_query = base_query.filter(QueryLog.user_id == user_id)

    total = base_query.count()
    avg_latency = base_query.with_entities(func.avg(QueryLog.latency_ms)).scalar() or 0
    avg_tokens = base_query.with_entities(func.avg(QueryLog.token_total)).scalar() or 0
    avg_retrieval = base_query.with_entities(func.avg(QueryLog.retrieval_count)).scalar() or 0

    return {
        "total": total,
        "avg_latency_ms": round(avg_latency, 1),
        "avg_tokens": round(avg_tokens, 1),
        "avg_retrieval_count": round(avg_retrieval, 1),
    }


def get_recall_evaluation_data(
    db: Session,
    kb_id: int | None = None,
    limit: int = 500,
    tenant_id: int | None = None,
) -> list[dict]:
    """导出召回评估数据：每条记录包含 query、retrieved_ids、reranked_ids、sources。

    返回格式适用于 backend.evaluation.evaluate_retrieval 的离线评估：
    [
        {
            "query": "...",
            "retrieved_doc_ids": ["chunk_id_1", ...],   # 初始召回
            "reranked_doc_ids": ["chunk_id_2", ...],     # 重排序后
            "sources_json": "...",                        # 最终引用
            "kb_id": 1,
            "session_id": "...",
            "created_at": "..."
        }
    ]
    """
    q = db.query(QueryLog).filter(QueryLog.retrieved_chunk_ids.isnot(None))
    if tenant_id is not None:
        q = q.filter(QueryLog.tenant_id == tenant_id)
    if kb_id is not None:
        q = q.filter(QueryLog.kb_id == kb_id)
    logs = q.order_by(QueryLog.created_at.desc()).limit(limit).all()

    result = []
    for log in logs:
        result.append({
            "query": log.question,
            "retrieved_doc_ids": json.loads(log.retrieved_chunk_ids) if log.retrieved_chunk_ids else [],
            "reranked_doc_ids": json.loads(log.reranked_chunk_ids) if log.reranked_chunk_ids else [],
            "sources_json": log.sources_json,
            "kb_id": log.kb_id,
            "session_id": log.session_id,
            "created_at": log.created_at.isoformat() if log.created_at else None,
        })
    return result

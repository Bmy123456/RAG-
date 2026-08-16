from __future__ import annotations

from datetime import datetime

from backend.tasks.celery_app import celery_app


@celery_app.task(name="backend.tasks.retention.cleanup_observability")
def cleanup_observability():
    from backend.db.session import SessionLocal
    from backend.models.observability import IngestionRun, RAGQueryRun
    now = datetime.utcnow()
    with SessionLocal() as db:
        sensitive = db.query(RAGQueryRun).filter(RAGQueryRun.sensitive_expires_at < now).all()
        for row in sensitive:
            row.question_encrypted = None
            row.answer_encrypted = None
        expired_runs = db.query(RAGQueryRun).filter(RAGQueryRun.expires_at < now).delete(synchronize_session=False)
        expired_ingestion = db.query(IngestionRun).filter(IngestionRun.expires_at < now).delete(synchronize_session=False)
        db.commit()
    return {"sensitive_redacted": len(sensitive), "query_runs_deleted": expired_runs, "ingestion_runs_deleted": expired_ingestion}

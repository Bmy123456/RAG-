from __future__ import annotations

import asyncio

from backend.tasks.celery_app import celery_app
from backend.tasks.context import task_context


def _record_ingestion_attempt(task, doc_id: int, result: str | None, error: Exception | None = None) -> None:
    from datetime import datetime
    from backend.db.session import SessionLocal
    from backend.models.observability import IngestionAttempt, IngestionRun

    with SessionLocal() as db:
        run = db.query(IngestionRun).filter(
            IngestionRun.document_id == doc_id,
        ).order_by(IngestionRun.started_at.desc()).first()
        if run is None:
            return
        attempt_no = db.query(IngestionAttempt).filter(
            IngestionAttempt.ingestion_run_id == run.id,
        ).count() + 1
        failed = error is not None or result == "failed"
        db.add(IngestionAttempt(
            ingestion_run_id=run.id,
            attempt_no=attempt_no,
            worker_id=getattr(getattr(task, "request", None), "hostname", None),
            status="failed" if failed else "completed",
            error_type=type(error).__name__ if error is not None else (
                "DocumentProcessingFailed" if result == "failed" else None
            ),
            error_message=str(error)[:1000] if error is not None else None,
            started_at=run.started_at,
            completed_at=datetime.utcnow(),
        ))
        db.commit()


@celery_app.task(bind=True, name="backend.tasks.ingestion.process_document", autoretry_for=(Exception,), retry_backoff=True, max_retries=3)
def process_document(self, doc_id: int, file_path: str, kb_id: int, headers: dict | None = None):
    with task_context(headers):
        from backend.api.knowledge_base import _process_document_background
        result = None
        error = None
        try:
            result = asyncio.run(_process_document_background(doc_id, file_path, kb_id, trigger="celery"))
        except Exception as exc:
            error = exc
        _record_ingestion_attempt(self, doc_id, result, error)
        if error is not None:
            raise error
        if result == "failed":
            raise RuntimeError("document processing failed")
        return result


@celery_app.task(bind=True, name="backend.tasks.ingestion.scan_document_sources", autoretry_for=(Exception,), retry_backoff=True, max_retries=2)
def scan_document_sources(self, source_id: int | None = None, headers: dict | None = None):
    with task_context(headers):
        from backend.api.knowledge_base import _scan_document_source
        from backend.db.session import SessionLocal
        from backend.models.document import DocumentSource
        if source_id is not None:
            return asyncio.run(_scan_document_source(source_id))
        with SessionLocal() as db:
            source_ids = [item.id for item in db.query(DocumentSource).filter(DocumentSource.enabled == True).all()]
        return [asyncio.run(_scan_document_source(item)) for item in source_ids]


@celery_app.task(bind=True, name="backend.tasks.ingestion.process_document_sync_job", autoretry_for=(Exception,), retry_backoff=True, max_retries=3)
def process_document_sync_job(
    self, doc_id: int, operation: str, job_id: int, headers: dict | None = None,
):
    with task_context(headers):
        from backend.api.knowledge_base import _process_sync_job
        return asyncio.run(_process_sync_job(doc_id, operation, job_id))

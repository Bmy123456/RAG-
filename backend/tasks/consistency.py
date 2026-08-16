from __future__ import annotations

from backend.tasks.celery_app import celery_app
from backend.tasks.context import task_context


@celery_app.task(name="backend.tasks.consistency.check_index_consistency")
def check_index_consistency(headers: dict | None = None):
    with task_context(headers):
        from backend.db.session import SessionLocal
        from backend.models.document import Document, DocumentVersion
        inconsistencies = []
        with SessionLocal() as db:
            documents = db.query(Document).filter(Document.status == "completed").all()
            for document in documents:
                active = db.query(DocumentVersion).filter(
                    DocumentVersion.document_id == document.id,
                    DocumentVersion.version_no == document.current_version,
                    DocumentVersion.status == "active",
                ).first()
                if active is None or active.chunk_count != document.chunk_count:
                    inconsistencies.append({"document_id": document.id, "reason": "active_manifest_mismatch"})
        return {"checked": len(documents), "inconsistencies": inconsistencies}

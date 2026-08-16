from __future__ import annotations

from types import SimpleNamespace

from backend.api import knowledge_base
from backend.config import settings


class _BackgroundTasks:
    def __init__(self):
        self.calls = []

    def add_task(self, function, *args, **kwargs):
        self.calls.append((function, args, kwargs))


def test_document_processing_uses_local_background_tasks_when_celery_disabled(monkeypatch):
    monkeypatch.setattr(settings.TASK_CONFIG, "enabled", False)
    background = _BackgroundTasks()

    knowledge_base._schedule_document_processing(background, 3, "doc.txt", 7, 2)

    assert background.calls == [(
        knowledge_base._process_document_background,
        (),
        {"doc_id": 3, "file_path": "doc.txt", "kb_id": 7},
    )]


def test_source_scan_uses_celery_queue_when_enabled(monkeypatch):
    calls = []
    fake_task = SimpleNamespace(apply_async=lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(settings.TASK_CONFIG, "enabled", True)
    monkeypatch.setattr("backend.tasks.ingestion.scan_document_sources", fake_task)
    monkeypatch.setattr(knowledge_base, "_task_headers", lambda **kwargs: {"tenant_id": kwargs["tenant_id"]})

    knowledge_base._schedule_source_scan(_BackgroundTasks(), 11, 2, 7)

    assert calls == [{
        "kwargs": {"source_id": 11, "headers": {"tenant_id": 2}},
        "queue": settings.TASK_CONFIG.ingestion_queue,
    }]


def test_sync_job_uses_celery_queue_when_enabled(monkeypatch):
    calls = []
    fake_task = SimpleNamespace(apply_async=lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(settings.TASK_CONFIG, "enabled", True)
    monkeypatch.setattr("backend.tasks.ingestion.process_document_sync_job", fake_task)
    monkeypatch.setattr(knowledge_base, "_task_headers", lambda **kwargs: {"document_id": kwargs["document_id"]})

    knowledge_base._schedule_sync_job(_BackgroundTasks(), 3, "upsert", 13, 2, 7)

    assert calls == [{
        "kwargs": {
            "doc_id": 3,
            "operation": "upsert",
            "job_id": 13,
            "headers": {"document_id": 3},
        },
        "queue": settings.TASK_CONFIG.ingestion_queue,
    }]

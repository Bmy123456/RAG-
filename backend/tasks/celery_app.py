from __future__ import annotations

from backend.config.settings import TASK_CONFIG

try:
    from celery import Celery
    from celery.schedules import crontab

    celery_app = Celery(
        "rag", broker=TASK_CONFIG.broker_url, backend=TASK_CONFIG.result_backend,
        include=["backend.tasks.ingestion", "backend.tasks.evaluation", "backend.tasks.consistency", "backend.tasks.retention"],
    )
    celery_app.conf.update(
        task_always_eager=TASK_CONFIG.always_eager,
        task_eager_propagates=True,
        task_track_started=True,
        task_acks_late=True,
        worker_prefetch_multiplier=1,
        timezone="Asia/Shanghai",
        enable_utc=True,
        task_routes={
            "backend.tasks.ingestion.*": {"queue": TASK_CONFIG.ingestion_queue},
            "backend.tasks.evaluation.*": {"queue": TASK_CONFIG.evaluation_queue},
            "backend.tasks.consistency.*": {"queue": TASK_CONFIG.maintenance_queue},
            "backend.tasks.retention.*": {"queue": TASK_CONFIG.maintenance_queue},
        },
        beat_schedule={
            "scan-document-sources": {"task": "backend.tasks.ingestion.scan_document_sources", "schedule": 300.0},
            "check-index-consistency": {"task": "backend.tasks.consistency.check_index_consistency", "schedule": crontab(minute="*/30")},
            "observability-retention": {"task": "backend.tasks.retention.cleanup_observability", "schedule": crontab(hour=3, minute=20)},
        },
    )
except ImportError:  # pragma: no cover
    class _UnavailableCelery:
        def task(self, *args, **kwargs):
            def decorator(function):
                function.delay = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("Celery is not installed"))
                return function
            return decorator

    celery_app = _UnavailableCelery()

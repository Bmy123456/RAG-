"""Celery task entrypoints for ingestion, evaluation, and maintenance."""

from backend.tasks.celery_app import celery_app

__all__ = ["celery_app"]

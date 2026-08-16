from __future__ import annotations

from contextlib import contextmanager

from backend.observability.context import bind_context, reset_context


@contextmanager
def task_context(headers: dict | None = None):
    headers = headers or {}
    otel_token = None
    try:
        from opentelemetry.context import attach
        from opentelemetry.propagate import extract
        otel_token = attach(extract(headers))
    except Exception:
        otel_token = None
    token = bind_context(
        request_id=headers.get("request_id", ""), session_id=headers.get("conversation_id", ""),
        conversation_id=headers.get("conversation_id", ""), tenant_id=headers.get("tenant_id"),
        kb_id=headers.get("kb_id"), user_id_hash=headers.get("user_id_hash", ""),
        document_id=headers.get("document_id"),
        trace_id=headers.get("trace_id", ""),
    )
    try:
        yield
    finally:
        reset_context(token)
        if otel_token is not None:
            from opentelemetry.context import detach
            detach(otel_token)

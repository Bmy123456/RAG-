from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

from backend.observability.context import current_context


def _safe_attributes(values: dict[str, Any]) -> dict[str, Any]:
    result = {}
    for key, value in values.items():
        if value is None:
            continue
        if isinstance(value, (str, bool, int, float)):
            result[key] = value if not isinstance(value, str) else value[:1000]
        elif isinstance(value, (list, tuple)):
            result[key] = [item for item in value[:50] if isinstance(item, (str, bool, int, float))]
        else:
            result[key] = str(value)[:1000]
    return result


def set_span_attributes(**attributes: Any) -> None:
    try:
        from opentelemetry import trace
        span = trace.get_current_span()
        for key, value in _safe_attributes(attributes).items():
            span.set_attribute(key, value)
    except Exception:
        return


def current_trace_id() -> str:
    try:
        from opentelemetry import trace
        context = trace.get_current_span().get_span_context()
        if context and context.is_valid:
            return f"{context.trace_id:032x}"
    except Exception:
        pass
    return current_context().trace_id


@contextmanager
def observe_span(name: str, **attributes: Any) -> Iterator[Any]:
    try:
        from opentelemetry import trace
        tracer = trace.get_tracer("rag.observability")
        with tracer.start_as_current_span(name) as span:
            merged = {f"rag.{key}": value for key, value in current_context().to_dict().items()}
            merged.update(attributes)
            for key, value in _safe_attributes(merged).items():
                span.set_attribute(key, value)
            try:
                yield span
            except Exception as exc:
                span.record_exception(exc)
                span.set_attribute("error.type", type(exc).__name__)
                try:
                    from opentelemetry.trace import Status, StatusCode
                    span.set_status(Status(StatusCode.ERROR, str(exc)[:500]))
                except Exception:
                    pass
                raise
        return
    except ImportError:
        pass
    yield None

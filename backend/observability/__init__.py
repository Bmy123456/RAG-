"""RAG observability primitives shared by HTTP, RAG, and worker paths."""

from backend.observability.context import (
    ObservabilityContext,
    bind_context,
    current_context,
    reset_context,
)
from backend.observability.telemetry import initialize_telemetry, shutdown_telemetry
from backend.observability.tracing import observe_span, set_span_attributes

__all__ = [
    "ObservabilityContext",
    "bind_context",
    "current_context",
    "reset_context",
    "initialize_telemetry",
    "shutdown_telemetry",
    "observe_span",
    "set_span_attributes",
]

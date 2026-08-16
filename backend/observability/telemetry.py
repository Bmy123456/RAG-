from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)
_initialized = False
_providers: list[Any] = []


def initialize_telemetry(app=None, *, service_name: str = "rag-api", required: bool = False) -> bool:
    global _initialized
    if _initialized:
        return True
    endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip()
    enabled = os.getenv("OTEL_ENABLED", "true").lower() == "true"
    if not enabled:
        return False
    try:
        from opentelemetry import metrics, trace
        from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
        from opentelemetry.exporter.otlp.proto.grpc._log_exporter import OTLPLogExporter
        from opentelemetry.sdk._logs import LoggerProvider, LoggingHandler
        from opentelemetry.sdk._logs.export import BatchLogRecordProcessor
        from opentelemetry.sdk.metrics import MeterProvider
        from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        resource = Resource.create({
            "service.name": service_name,
            "service.version": os.getenv("APP_VERSION", "1.0.0"),
            "deployment.environment": os.getenv("ENVIRONMENT", "development"),
        })
        trace_provider = TracerProvider(resource=resource)
        if endpoint:
            trace_provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
        trace.set_tracer_provider(trace_provider)
        _providers.append(trace_provider)

        if endpoint:
            metric_reader = PeriodicExportingMetricReader(OTLPMetricExporter(endpoint=endpoint))
            meter_provider = MeterProvider(resource=resource, metric_readers=[metric_reader])
            metrics.set_meter_provider(meter_provider)
            _providers.append(meter_provider)

            logger_provider = LoggerProvider(resource=resource)
            logger_provider.add_log_record_processor(BatchLogRecordProcessor(OTLPLogExporter(endpoint=endpoint)))
            logging.getLogger().addHandler(LoggingHandler(level=logging.INFO, logger_provider=logger_provider))
            _providers.append(logger_provider)

        if app is not None:
            try:
                from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
                FastAPIInstrumentor.instrument_app(app, excluded_urls="/metrics,/api/health")
            except Exception as exc:
                logger.debug("FastAPI OTel instrumentation unavailable: %s", exc)
        for module_name, instrumentor_name in (
            ("opentelemetry.instrumentation.httpx", "HTTPXClientInstrumentor"),
            ("opentelemetry.instrumentation.sqlalchemy", "SQLAlchemyInstrumentor"),
            ("opentelemetry.instrumentation.redis", "RedisInstrumentor"),
        ):
            try:
                module = __import__(module_name, fromlist=[instrumentor_name])
                getattr(module, instrumentor_name)().instrument()
            except Exception:
                continue
        _initialized = True
        return True
    except Exception as exc:
        if required:
            raise RuntimeError("OpenTelemetry initialization failed") from exc
        logger.warning("OpenTelemetry disabled: %s", exc)
        return False


def shutdown_telemetry() -> None:
    global _initialized
    for provider in reversed(_providers):
        try:
            provider.shutdown()
        except Exception:
            pass
    _providers.clear()
    _initialized = False

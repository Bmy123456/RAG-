"""
HTTP 请求级 Prometheus 指标中间件。
"""

from __future__ import annotations

import time
import logging
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from backend.observability.context import bind_context, reset_context, uuid7
from backend.observability.metrics import ACTIVE_REQUESTS, API_DURATION, API_ERRORS, API_REQUESTS
from backend.observability.tracing import current_trace_id, set_span_attributes

logger = logging.getLogger(__name__)


class MetricsMiddleware(BaseHTTPMiddleware):
    """记录每个 HTTP 请求的耗时和状态码。"""

    async def dispatch(self, request: Request, call_next) -> Response:
        start = time.time()
        request_id = request.headers.get("X-Request-ID", "").strip()[:36] or uuid7()
        route = request.scope.get("route")
        route_name = getattr(route, "path", request.url.path)
        token = bind_context(request_id=request_id)
        ACTIVE_REQUESTS.labels(route=route_name).inc()
        try:
            response = await call_next(request)
        except Exception as exc:
            # 未捕获异常也算 5xx
            latency_ms = (time.time() - start) * 1000
            API_REQUESTS.labels(route=route_name, method=request.method, status_class="5xx").inc()
            API_ERRORS.labels(route=route_name, error_type=type(exc).__name__).inc()
            API_DURATION.labels(route=route_name, method=request.method).observe(latency_ms / 1000)
            raise
        else:
            latency_ms = (time.time() - start) * 1000
            route = request.scope.get("route")
            route_name = getattr(route, "path", route_name)
            status_class = f"{response.status_code // 100}xx"
            API_REQUESTS.labels(route=route_name, method=request.method, status_class=status_class).inc()
            API_DURATION.labels(route=route_name, method=request.method).observe(latency_ms / 1000)
            set_span_attributes(**{
                "http.route": route_name,
                "rag.request_id": request_id,
                "http.response.status_code": response.status_code,
            })
            response.headers["X-Request-ID"] = request_id
            trace_id = current_trace_id()
            if trace_id:
                response.headers["X-Trace-ID"] = trace_id
            logger.info(
                "request completed",
                extra={"event": "http.request.completed", "duration_ms": round(latency_ms, 2),
                       "fields": {"route": route_name, "method": request.method, "status": response.status_code}},
            )
            return response
        finally:
            ACTIVE_REQUESTS.labels(route=route_name).dec()
            reset_context(token)

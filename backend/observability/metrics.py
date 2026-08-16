from __future__ import annotations

from contextlib import contextmanager
from time import perf_counter

try:
    from prometheus_client import Counter, Gauge, Histogram
except ImportError:  # pragma: no cover
    Counter = Gauge = Histogram = None


class _Noop:
    def labels(self, **_kwargs): return self
    def inc(self, _amount=1): return None
    def dec(self, _amount=1): return None
    def observe(self, _value): return None
    def set(self, _value): return None


def _metric(factory, name, description, labelnames=(), **kwargs):
    if factory is None:
        return _Noop()
    try:
        return factory(name, description, labelnames=labelnames, **kwargs)
    except ValueError:
        from prometheus_client import REGISTRY
        return REGISTRY._names_to_collectors.get(name, _Noop())


API_REQUESTS = _metric(Counter, "rag_requests_total", "RAG API requests", ("route", "method", "status_class"))
API_DURATION = _metric(Histogram, "rag_request_duration_seconds", "RAG API latency", ("route", "method"), buckets=(.01,.025,.05,.1,.25,.5,1,2.5,5,10,30,60))
API_ERRORS = _metric(Counter, "rag_request_errors_total", "RAG API errors", ("route", "error_type"))
ACTIVE_REQUESTS = _metric(Gauge, "rag_active_requests", "Active RAG API requests", ("route",))
TTFT = _metric(Histogram, "rag_time_to_first_token_seconds", "Time to first token", ("mode", "model"), buckets=(.05,.1,.25,.5,1,2,5,10,30))
STAGE_DURATION = _metric(Histogram, "rag_stage_duration_seconds", "RAG stage latency", ("stage", "strategy", "result"), buckets=(.001,.005,.01,.025,.05,.1,.25,.5,1,2.5,5,10,30,60))
RETRIEVAL_RESULTS = _metric(Histogram, "rag_retrieval_results", "Retrieved result counts", ("stage", "result"), buckets=(0,1,2,3,5,10,20,50,100))
EMPTY_RETRIEVAL = _metric(Counter, "rag_empty_retrieval_total", "Empty retrievals", ("strategy",))
LLM_REQUESTS = _metric(Counter, "llm_requests_total", "LLM calls", ("provider", "model", "result"))
LLM_TOKENS = _metric(Counter, "llm_tokens_total", "LLM tokens", ("provider", "model", "direction"))
LLM_COST = _metric(Counter, "llm_cost_total", "LLM estimated cost", ("provider", "model", "currency"))
CACHE_REQUESTS = _metric(Counter, "rag_cache_requests_total", "Cache lookups", ("cache_type", "result"))
INGESTION_DURATION = _metric(Histogram, "rag_ingestion_duration_seconds", "Document ingestion latency", ("trigger", "result"), buckets=(.1,.5,1,2.5,5,10,30,60,120,300,600))
INGESTION_CHUNKS = _metric(Counter, "rag_ingestion_chunks_total", "Ingestion chunk changes", ("change",))
QUALITY_SCORE = _metric(Histogram, "rag_quality_score", "RAG quality scores", ("metric", "mode"), buckets=(0,.1,.2,.3,.4,.5,.6,.7,.8,.9,1))
CITATION_FAILURES = _metric(Counter, "rag_citation_failures_total", "Citation validation failures", ("reason",))


@contextmanager
def measure_stage(stage: str, strategy: str = "default"):
    started = perf_counter()
    result = "success"
    try:
        yield
    except Exception:
        result = "error"
        raise
    finally:
        STAGE_DURATION.labels(stage=stage, strategy=strategy, result=result).observe(perf_counter() - started)

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Mapping
from typing import Any, Protocol

from evaluation.models import EvaluationCaseResult, GoldenCase


class EvaluationRAGAdapter(Protocol):
    def run_case(self, case: GoldenCase) -> EvaluationCaseResult:
        ...


def _document(item: Any) -> dict[str, Any]:
    if isinstance(item, dict):
        return dict(item)
    metadata = dict(getattr(item, "metadata", {}) or {})
    return {
        "chunk_id": str(getattr(item, "chunk_id", metadata.get("chunk_id", ""))),
        "document_id": metadata.get("document_id", metadata.get("source_doc_id")),
        "content": str(getattr(item, "content", "")),
        "score": float(getattr(item, "score", 0.0) or 0.0),
        "original_score": float(getattr(item, "original_score", 0.0) or 0.0),
        "metadata": metadata,
    }


def _run_async(awaitable):
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(awaitable)
    raise RuntimeError("Synchronous evaluation adapter cannot run inside an active event loop")


class StandardGraphAdapter:
    """Adapter around the production Standard RAG graph.

    Security-sensitive state is provided by ``initial_state_factory``. The
    evaluator never invents tenant, user, KB, or ACL values.
    """

    def __init__(self, graph: Any, initial_state_factory: Callable[[GoldenCase], Mapping[str, Any]]):
        self.graph = graph
        self.initial_state_factory = initial_state_factory

    def run_case(self, case: GoldenCase) -> EvaluationCaseResult:
        state = dict(self.initial_state_factory(case))
        required = ("kb_id", "user_id", "security_context")
        missing = [name for name in required if state.get(name) is None]
        if missing:
            raise ValueError(f"Standard evaluation state missing security fields: {', '.join(missing)}")
        state.update({"question": case.question, "rag_mode": "standard", "stream": False})
        started = time.perf_counter()
        final_state = _run_async(self.graph.ainvoke(state))
        retrieved = [_document(item) for item in final_state.get("retrieved_docs", [])]
        reranked = [_document(item) for item in final_state.get("reranked_docs", [])]
        contexts = [item["content"] for item in reranked if item.get("content")]
        return EvaluationCaseResult(
            id=case.id,
            query=case.question,
            rewritten_query=str(final_state.get("search_query", "")),
            retrieved_chunks=retrieved,
            reranked_chunks=reranked,
            context=contexts,
            answer=str(final_state.get("answer", "")),
            citations=list(final_state.get("citations", [])),
            confidence=dict(final_state.get("confidence", {})),
            latency={
                "query_rewrite_ms": float(final_state.get("rewrite_ms", 0) or 0),
                "retrieval_ms": float(final_state.get("retrieval_ms", 0) or 0),
                "rerank_ms": float(final_state.get("rerank_ms", 0) or 0),
                "generation_ms": float(final_state.get("generation_ms", 0) or 0),
                "end_to_end_ms": (time.perf_counter() - started) * 1000,
            },
            token_usage=dict(final_state.get("token_usage", {})),
            trace={
                "answer_mode": final_state.get("answer_mode", "abstain"),
                "claims": final_state.get("claims", []),
                "sources": final_state.get("sources", []),
                "cache_hit": bool(final_state.get("cache_hit") or final_state.get("semantic_cache_hit")),
            },
        )


class AgenticGraphAdapter:
    """Adapter around the production Agentic RAG graph with server-owned ACL state."""

    def __init__(self, graph: Any, initial_state_factory: Callable[[GoldenCase], Mapping[str, Any]]):
        self.graph = graph
        self.initial_state_factory = initial_state_factory

    def run_case(self, case: GoldenCase) -> EvaluationCaseResult:
        state = dict(self.initial_state_factory(case))
        required = ("session_id", "kb_id", "user_id", "security_context", "retrieval_backend")
        missing = [name for name in required if state.get(name) is None]
        if missing:
            raise ValueError(f"Agentic evaluation state missing security fields: {', '.join(missing)}")
        state.update({"question": case.question, "rag_mode": "agentic"})
        started = time.perf_counter()
        final_state = _run_async(self.graph.ainvoke(state))
        retrieved = [_document(item) for item in final_state.get("retrieved_docs", [])]
        reranked = [_document(item) for item in final_state.get("reranked_docs", [])]
        return EvaluationCaseResult(
            id=case.id,
            query=case.question,
            rewritten_query=str(final_state.get("search_query", "")),
            retrieved_chunks=retrieved,
            reranked_chunks=reranked,
            context=[item["content"] for item in reranked if item.get("content")],
            answer=str(final_state.get("answer", "")),
            citations=list(final_state.get("citations", [])),
            confidence=dict(final_state.get("confidence", {})),
            latency={
                "retrieval_ms": float(final_state.get("retrieval_ms", 0) or 0),
                "rerank_ms": float(final_state.get("rerank_ms", 0) or 0),
                "generation_ms": float(final_state.get("generation_ms", 0) or 0),
                "end_to_end_ms": (time.perf_counter() - started) * 1000,
            },
            token_usage=dict(final_state.get("token_usage", {})),
            trace={
                "answer_mode": final_state.get("answer_mode", "abstain"),
                "claims": final_state.get("claims", []),
                "sources": final_state.get("sources", []),
                "agent_trace": final_state.get("agent_trace", []),
                "agent_metrics": final_state.get("agent_metrics", {}),
            },
        )


class FixtureAdapter:
    """Offline adapter for deterministic standard/agentic smoke evaluations."""

    def __init__(self, fixtures: Mapping[str, Mapping[str, Any]] | None = None):
        self.fixtures = fixtures or {}

    def run_case(self, case: GoldenCase) -> EvaluationCaseResult:
        raw = dict(self.fixtures.get(case.id, {}))
        raw.setdefault("id", case.id)
        raw.setdefault("query", case.question)
        return EvaluationCaseResult(**{key: value for key, value in raw.items() if key in EvaluationCaseResult.__dataclass_fields__})


class AgentFixtureAdapter(FixtureAdapter):
    """Deterministic ReAct simulator for offline Agent evaluation.

    A fixture may contain ``rounds`` with action/observation summaries and a
    ``final`` result. Full observations and chain-of-thought are never copied
    into the resulting trace.
    """

    def run_case(self, case: GoldenCase) -> EvaluationCaseResult:
        fixture = dict(self.fixtures.get(case.id, {}))
        if not fixture.get("rounds"):
            return super().run_case(case)
        seen: set[str] = set()
        documents: dict[str, dict[str, Any]] = {}
        trace = []
        tool_elapsed = 0.0
        for number, round_item in enumerate(fixture.get("rounds", []), 1):
            tool = str(round_item.get("tool", "knowledge_base_search"))
            arguments = dict(round_item.get("arguments", {}))
            call_key = f"{tool}:{repr(sorted(arguments.items()))}"
            if call_key in seen:
                trace.append({"round": number, "tool": tool, "status": "duplicate_skipped", "result_count": 0})
                continue
            seen.add(call_key)
            elapsed = float(round_item.get("elapsed_ms", 0.0) or 0.0)
            tool_elapsed += elapsed
            observed = [_document(item) for item in round_item.get("documents", [])]
            for item in observed:
                previous = documents.get(item["chunk_id"])
                if previous is None or item.get("score", 0.0) > previous.get("score", 0.0):
                    documents[item["chunk_id"]] = item
            trace.append({
                "round": number,
                "tool": tool,
                "query": str(arguments.get("query", ""))[:160],
                "status": str(round_item.get("status", "success")),
                "result_count": len(observed),
                "elapsed_ms": elapsed,
            })
        final = dict(fixture.get("final", {}))
        final.setdefault("retrieved_chunks", list(documents.values()))
        final.setdefault("reranked_chunks", list(documents.values()))
        final.setdefault("context", [item.get("content", "") for item in documents.values() if item.get("content")])
        final.setdefault("answer", "")
        final.setdefault("citations", [])
        final.setdefault("confidence", {})
        final["id"] = case.id
        final["query"] = case.question
        final["trace"] = {
            **dict(final.get("trace", {})),
            "agent_trace": trace,
            "agent_metrics": {"rounds": len(trace), "tool_calls": len(seen), "tool_elapsed_ms": tool_elapsed},
        }
        return EvaluationCaseResult(**{key: value for key, value in final.items() if key in EvaluationCaseResult.__dataclass_fields__})

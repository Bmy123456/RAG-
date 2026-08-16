"""Production graph adapter factory for offline evaluation jobs.

This module is intentionally opt-in. It starts the same FastAPI lifespan used
by the service, then executes graph calls on that lifespan's event loop. ACL
state is rebuilt from the configured evaluation user and knowledge base for
every case.
"""

from __future__ import annotations

import atexit
import asyncio
import os
import threading
import uuid
from typing import Any

from evaluation.models import EvaluationCaseResult, GoldenCase
from evaluation.runners.adapters import _document


class EvaluationRuntime:
    def __init__(self):
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self._run_loop, name="rag-evaluation-runtime", daemon=True)
        self.thread.start()
        self.app = None
        self.context = None
        self._submit(self._start())
        atexit.register(self.close)

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    def _submit(self, awaitable):
        return asyncio.run_coroutine_threadsafe(awaitable, self.loop).result()

    async def _start(self) -> None:
        from backend.main import app

        self.app = app
        self.context = app.router.lifespan_context(app)
        await self.context.__aenter__()

    def close(self) -> None:
        if not self.loop.is_running():
            return
        if self.context is not None:
            try:
                self._submit(self.context.__aexit__(None, None, None))
            except Exception:
                pass
            self.context = None
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(timeout=5)

    def invoke(self, mode: str, case: GoldenCase, config: dict[str, Any]) -> EvaluationCaseResult:
        return self._submit(self._invoke(mode, case, config))

    async def _invoke(self, mode: str, case: GoldenCase, config: dict[str, Any]) -> EvaluationCaseResult:
        from backend.core.access_control import build_security_context
        from backend.db.session import SessionLocal
        from backend.models.user import User

        user_id = int(os.environ.get("RAG_EVAL_USER_ID", config.get("user_id", 0)))
        kb_id = int(os.environ.get("RAG_EVAL_KB_ID", config.get("kb_id", 0)))
        if user_id <= 0 or kb_id <= 0:
            raise RuntimeError("RAG_EVAL_USER_ID and RAG_EVAL_KB_ID must select an existing authorized evaluation identity")
        db = SessionLocal()
        try:
            user = db.query(User).filter(User.id == user_id, User.is_active == True).first()
            if user is None:
                raise PermissionError("evaluation user does not exist or is inactive")
            security_context = build_security_context(db, user, kb_id)
        finally:
            db.close()

        backend = str(config.get("retrieval_backend", "retrieval-pipeline"))
        conversation = await self.app.state.conversation_manager.create_session(
            kb_id, user_id=user_id, rag_mode=mode, retrieval_backend=backend,
        )
        state = {
            "question": case.question,
            "session_id": conversation.session_id,
            "kb_id": kb_id,
            "user_id": user_id,
            "security_context": security_context,
            "strategy": config.get("retriever", {}).get("type", "hybrid"),
            "top_k": config.get("final_top_k", 5),
            "stream": False,
            "trace_id": None,
            "request_id": str(uuid.uuid4()),
            "user_id_hash": "evaluation-user",
            "rag_mode": mode,
            "retrieval_backend": backend,
            "agent_policy_fingerprint": self.app.state.agent_budget.fingerprint if mode == "agentic" else "standard",
            "allowed_tools": [],
        }
        graph = self.app.state.agentic_rag_graph if mode == "agentic" else self.app.state.rag_graph
        final_state = await graph.ainvoke(state)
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

    @property
    def metadata(self) -> dict[str, Any]:
        components = self.app.state.rag_components
        return {
            "pipeline_fingerprint": components.extras.get("cache_signature", "unknown"),
            "embedding_model": getattr(self.app.state.embedding_service, "model_name", "unknown"),
            "reranker_model": getattr(self.app.state.reranker, "model_name", "unknown"),
            "llm_model": getattr(self.app.state.generator, "model_name", "unknown"),
        }


class ProductionEvaluationAdapter:
    def __init__(self, runtime: EvaluationRuntime, mode: str, config: dict[str, Any]):
        self.runtime = runtime
        self.mode = mode
        self.config = config

    def run_case(self, case: GoldenCase) -> EvaluationCaseResult:
        return self.runtime.invoke(self.mode, case, self.config)

    @property
    def metadata(self) -> dict[str, Any]:
        return self.runtime.metadata


_runtime: EvaluationRuntime | None = None
_lock = threading.Lock()


def get_runtime() -> EvaluationRuntime:
    global _runtime
    with _lock:
        if _runtime is None:
            _runtime = EvaluationRuntime()
        return _runtime


def create_adapter(*, mode: str, config: dict[str, Any]):
    return ProductionEvaluationAdapter(get_runtime(), mode, config)


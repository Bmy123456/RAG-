"""
对话 API：发送消息（SSE 流式/非流式）、获取历史、清空会话。

所有接口需要登录。会话与用户绑定，用户只能查看自己的历史。
编排逻辑委托给 LangGraph RAG 工作流图（backend/core/rag_graph.py）。
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import asdict
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.config.settings import OBSERVABILITY_CONFIG, QA_LOGGING_ENABLED
from backend.db.crud import get_kb
from backend.db.session import get_db
from backend.api.auth import require_user
from backend.core.access_control import build_security_context
from backend.models.user import User
from backend.utils.logger import get_logger
from backend.observability.context import bind_context, current_context
from backend.observability.privacy import hash_user_id
from backend.observability.tracing import current_trace_id, set_span_attributes

_logger = get_logger(__name__)

router = APIRouter(prefix="/api/chat", tags=["chat"])


async def _stream_with_observability(event_stream, context_values: dict, otel_context=None):
    from backend.observability.context import bind_context, reset_context
    from backend.observability.tracing import observe_span
    otel_token = None
    if otel_context is not None:
        try:
            from opentelemetry.context import attach
            otel_token = attach(otel_context)
        except Exception:
            otel_token = None
    token = bind_context(**context_values)
    try:
        with observe_span("rag.query", **{
            "rag.mode": context_values.get("rag_mode", "standard"),
            "rag.backend": context_values.get("retrieval_backend", "retrieval-pipeline"),
        }):
            async for event in event_stream:
                yield event
    finally:
        reset_context(token)
        if otel_token is not None:
            from opentelemetry.context import detach
            detach(otel_token)


# ---------------------------------------------------------------------------
# 请求/响应模型
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    question: str
    kb_id: int | None = None
    session_id: str | None = None
    strategy: Literal["auto", "dense", "sparse", "hybrid"] = "auto"
    top_k: int | None = Field(default=None, gt=0)
    stream: bool = True
    rag_mode: Literal["standard", "agentic"] = "standard"
    retrieval_backend: str | None = None
    allowed_tools: list[Literal["web_search", "code_interpreter"]] = Field(default_factory=list, max_length=2)


class SourceResponse(BaseModel):
    index: int
    chunk_id: str
    filename: str
    page: int | None
    snippet: str
    source_type: Literal["kb", "web", "code"] = "kb"
    url: str | None = None
    execution_id: str | None = None
    code_hash: str | None = None
    derived_from: list[str] | None = None


class ClaimResponse(BaseModel):
    claim_id: str
    text: str
    citations: list[str]
    confidence: float


class CitationResponse(BaseModel):
    citation_id: str
    document_id: int | str | None = None
    document_version: int | None = None
    content_hash: str = ""
    chunk_id: str
    filename: str
    page: int | None = None
    start_char: int
    end_char: int
    quote: str
    retrieval_score: float
    rerank_score: float
    section: str | None = None
    neighbor: bool = False
    source_type: Literal["kb", "web", "code"] = "kb"
    url: str | None = None
    title: str | None = None
    retrieved_at: str | None = None
    execution_id: str | None = None
    code_hash: str | None = None
    derived_from: list[str] | None = None


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    sources: list[SourceResponse]
    claims: list[ClaimResponse] = Field(default_factory=list)
    citations: list[CitationResponse] = Field(default_factory=list)
    answer_mode: Literal["faq", "extractive", "structured", "abstain", "conversational"] = "abstain"
    rewritten_query: str | None = None
    model: str
    rag_mode: Literal["standard", "agentic"] = "standard"
    retrieval_backend: str = "retrieval-pipeline"
    agent_trace: list[dict] = Field(default_factory=list)
    agent_metrics: dict = Field(default_factory=dict)


class HistoryResponse(BaseModel):
    session_id: str
    kb_id: int
    rag_mode: Literal["standard", "agentic"] = "standard"
    retrieval_backend: str = "retrieval-pipeline"
    messages: list[dict]


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

def _check_session_owner(session, user: User):
    """校验会话归属：只能操作自己的会话，管理员可操作所有。"""
    if session.user_id and session.user_id != user.id:
        raise HTTPException(status_code=403, detail="无权操作此会话")


def _get_conversation_manager(request: Request):
    """从 app.state 获取 ConversationManager。"""
    return request.app.state.conversation_manager


# ---------------------------------------------------------------------------
# POST /api/chat
# ---------------------------------------------------------------------------

@router.post("")
async def chat(
    data: ChatRequest,
    request: Request,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    """发送消息，返回答案+引用（支持 SSE 流式）。"""

    allowed_tools = list(dict.fromkeys(data.allowed_tools))
    if data.rag_mode == "standard" and allowed_tools:
        raise HTTPException(status_code=400, detail="普通 RAG 不接受外部工具授权")

    # 验证知识库访问权限
    if data.kb_id is None:
        raise HTTPException(status_code=400, detail="必须明确选择知识库")
    try:
        security_context = build_security_context(db, user, data.kb_id)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    kb = get_kb(db, data.kb_id)
    if kb is None:
        raise HTTPException(status_code=404, detail="知识库不存在")
    retrieval_backend = data.retrieval_backend or getattr(kb, "retrieval_backend", "retrieval-pipeline")
    backend_registry = getattr(request.app.state, "knowledge_backend_registry", None)
    if backend_registry is None or retrieval_backend not in backend_registry.names():
        raise HTTPException(status_code=400, detail=f"不支持的检索后端: {retrieval_backend}")
    if data.rag_mode == "agentic" and not getattr(request.app.state, "agentic_rag_enabled", False):
        raise HTTPException(status_code=503, detail="Agentic RAG 当前未启用")

    conv_mgr = _get_conversation_manager(request)

    # 创建或获取会话
    if data.session_id:
        session_obj = await conv_mgr.get_session(data.session_id)
        if not session_obj:
            session_obj = await conv_mgr.create_session(
                data.kb_id or 0, user_id=user.id,
                rag_mode=data.rag_mode, retrieval_backend=retrieval_backend,
            )
        else:
            _check_session_owner(session_obj, user)
            if session_obj.kb_id != data.kb_id:
                raise HTTPException(status_code=409, detail="会话知识库与请求不一致")
            if session_obj.rag_mode != data.rag_mode:
                raise HTTPException(status_code=409, detail="会话 RAG 模式与请求不一致")
            if session_obj.retrieval_backend != retrieval_backend:
                raise HTTPException(status_code=409, detail="会话检索后端与请求不一致")
    else:
        session_obj = await conv_mgr.create_session(
            data.kb_id or 0, user_id=user.id,
            rag_mode=data.rag_mode, retrieval_backend=retrieval_backend,
        )

    session_id = session_obj.session_id
    user_id_hash = hash_user_id(user.tenant_id, user.id, OBSERVABILITY_CONFIG.hash_key)
    bind_context(
        session_id=session_id, conversation_id=session_id, tenant_id=user.tenant_id,
        kb_id=data.kb_id, user_id_hash=user_id_hash,
    )
    otel_trace_id = current_trace_id()
    if not otel_trace_id:
        from backend.observability.context import uuid7
        otel_trace_id = uuid7().replace("-", "")
        bind_context(trace_id=otel_trace_id)
    request_id = current_context().request_id
    set_span_attributes(**{
        "rag.session_id": session_id,
        "rag.tenant_id": user.tenant_id,
        "rag.kb_id": data.kb_id,
        "rag.user_id_hash": user_id_hash,
        "rag.mode": data.rag_mode,
        "rag.retrieval_backend": retrieval_backend,
    })

    # 构建 LangGraph 初始状态
    from backend.core.rag_graph import RAGState

    # 初始化 Trace
    langfuse_trace_id = None
    try:
        from backend.monitoring.langfuse_tracer import get_tracer
        tracer = get_tracer()
        langfuse_trace_id = tracer.start_trace(
            question=data.question,
            session_id=session_id,
            user_id=user.id,
            kb_id=data.kb_id,
            metadata={
                "strategy": data.strategy, "stream": data.stream,
                "rag_mode": data.rag_mode, "retrieval_backend": retrieval_backend,
                "allowed_tools": allowed_tools,
                "request_id": request_id,
                "otel_trace_id": otel_trace_id,
                "conversation_id": session_id,
                "user_id_hash": user_id_hash,
            },
            tags=["chat"],
            trace_id=otel_trace_id,
        )
    except Exception as e:
        _logger.warning("Langfuse Trace 初始化失败: %s", e)

    initial_state: RAGState = {
        "question": data.question,
        "session_id": session_id,
        "kb_id": data.kb_id,
        "user_id": user.id,
        "security_context": security_context,
        "strategy": data.strategy,
        "top_k": data.top_k,
        "stream": data.stream,
        "trace_id": langfuse_trace_id,
        "langfuse_trace_id": langfuse_trace_id,
        "otel_trace_id": otel_trace_id,
        "request_id": request_id,
        "user_id_hash": user_id_hash,
        "rag_mode": data.rag_mode,
        "retrieval_backend": retrieval_backend,
        "agent_policy_fingerprint": (
            request.app.state.agent_budget.fingerprint if data.rag_mode == "agentic" else "standard"
        ),
        "allowed_tools": allowed_tools,
    }

    rag_graph = (
        request.app.state.agentic_rag_graph
        if data.rag_mode == "agentic"
        else request.app.state.rag_graph
    )

    if data.stream:
        if data.rag_mode == "agentic":
            from backend.core.agentic_rag import stream_agentic_rag
            event_stream = stream_agentic_rag(rag_graph, initial_state)
        else:
            from backend.core.rag_graph import stream_from_graph
            event_stream = stream_from_graph(
                rag_graph,
                initial_state,
                request.app.state.rag_components.as_dict()
                if hasattr(request.app.state, "rag_components")
                else {
                    "conversation_manager": conv_mgr,
                    "retriever": request.app.state.retriever,
                    "reranker": request.app.state.reranker,
                    "generator": request.app.state.generator,
                    "pipeline_config": request.app.state.pipeline_config,
                },
            )

        try:
            from opentelemetry.context import get_current as get_otel_context
            stream_otel_context = get_otel_context()
        except Exception:
            stream_otel_context = None
        return StreamingResponse(
            _stream_with_observability(event_stream, {
                "request_id": request_id,
                "trace_id": otel_trace_id,
                "session_id": session_id,
                "conversation_id": session_id,
                "tenant_id": user.tenant_id,
                "kb_id": data.kb_id,
                "user_id_hash": user_id_hash,
            }, stream_otel_context),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Session-Id": session_id,
                "X-Request-ID": request_id,
                "X-Trace-ID": otel_trace_id,
            },
        )
    else:
        # 非流式：执行完整图
        from backend.observability.tracing import observe_span
        with observe_span("rag.query", **{
            "rag.mode": data.rag_mode,
            "rag.backend": retrieval_backend,
        }):
            result_state = await rag_graph.ainvoke(initial_state)

        # 记录监控指标（Trace / 告警 / 性能）
        from backend.core.rag_graph import _finalize_langfuse_trace
        _finalize_langfuse_trace(result_state, langfuse_trace_id)

        return ChatResponse(
            session_id=session_id,
            answer=result_state.get("answer", ""),
            sources=[
                SourceResponse(
                    index=s.get("index", 0),
                    chunk_id=s.get("chunk_id", ""),
                    filename=s.get("filename", ""),
                    page=s.get("page"),
                    snippet=s.get("snippet", ""),
                    source_type=s.get("source_type", "kb"),
                    url=s.get("url"),
                    execution_id=s.get("execution_id"),
                    code_hash=s.get("code_hash"),
                    derived_from=s.get("derived_from"),
                )
                for s in result_state.get("sources", [])
            ],
            claims=[ClaimResponse(**item) for item in result_state.get("claims", [])],
            citations=[CitationResponse(**item) for item in result_state.get("citations", [])],
            answer_mode=result_state.get("answer_mode", "abstain"),
            rewritten_query=result_state.get("search_query") if result_state.get("rewritten") else None,
            model=result_state.get("model", ""),
            rag_mode=data.rag_mode,
            retrieval_backend=retrieval_backend,
            agent_trace=result_state.get("agent_trace", []),
            agent_metrics=result_state.get("agent_metrics", {}),
        )


@router.get("/tools")
async def list_agent_tools(
    request: Request,
    user: User = Depends(require_user),
):
    registry = request.app.state.tool_registry
    return [{
        "name": item.name,
        "description": item.description,
        "enabled": item.enabled,
        "available": item.enabled,
        "requires_authorization": item.name in {"web_search", "code_interpreter"},
        "disabled_reason": item.disabled_reason,
    } for item in registry.definitions()]


# ---------------------------------------------------------------------------
# GET /api/chat/history/{session_id}
# ---------------------------------------------------------------------------

@router.get("/history/{session_id}", response_model=HistoryResponse)
async def get_chat_history(
    session_id: str,
    request: Request,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    """获取会话历史（仅自己的会话）。"""
    conv_mgr = _get_conversation_manager(request)
    session_obj = await conv_mgr.get_session(session_id)
    if not session_obj:
        raise HTTPException(status_code=404, detail="会话不存在")
    _check_session_owner(session_obj, user)

    messages = []
    for msg in session_obj.messages:
        messages.append({
            "role": msg.role,
            "content": msg.content,
            "timestamp": msg.timestamp,
            "metadata": msg.metadata,
        })

    return HistoryResponse(
        session_id=session_id,
        kb_id=session_obj.kb_id,
        rag_mode=session_obj.rag_mode,
        retrieval_backend=session_obj.retrieval_backend,
        messages=messages,
    )


# ---------------------------------------------------------------------------
# DELETE /api/chat/history/{session_id}
# ---------------------------------------------------------------------------

@router.delete("/history/{session_id}")
async def delete_chat_history(
    session_id: str,
    request: Request,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    """清空会话（仅自己的会话）。"""
    conv_mgr = _get_conversation_manager(request)
    session_obj = await conv_mgr.get_session(session_id)
    if not session_obj:
        raise HTTPException(status_code=404, detail="会话不存在")
    _check_session_owner(session_obj, user)

    ok = await conv_mgr.delete_session(session_id)
    return {"ok": ok}


# ---------------------------------------------------------------------------
# GET /api/chat/sessions — 列出会话
# ---------------------------------------------------------------------------

@router.get("/sessions")
async def list_chat_sessions(
    kb_id: int | None = None,
    request: Request = None,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    """列出当前用户的会话（管理员看所有）。"""
    conv_mgr = _get_conversation_manager(request)
    sessions = await conv_mgr.list_sessions(kb_id, user_id=user.id)
    result = []
    for s in sessions:
        # 用第一条用户消息作为会话标题
        title = "新会话"
        for msg in s.messages:
            if msg.role == "user":
                title = msg.content[:30] + ("…" if len(msg.content) > 30 else "")
                break
        result.append({
            "session_id": s.session_id,
            "kb_id": s.kb_id,
            "user_id": s.user_id,
            "message_count": len(s.messages),
            "title": title,
            "created_at": s.created_at,
            "updated_at": s.updated_at,
            "rag_mode": s.rag_mode,
            "retrieval_backend": s.retrieval_backend,
        })
    return result

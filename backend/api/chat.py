"""
对话 API：发送消息（SSE 流式/非流式）、获取历史、清空会话。

所有接口需要登录。会话与用户绑定，用户只能查看自己的历史。
编排逻辑委托给 LangGraph RAG 工作流图（backend/core/rag_graph.py）。
"""

from __future__ import annotations

import json
from dataclasses import asdict

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from backend.config.settings import (
    RETRIEVAL_CONFIG, QA_LOGGING_ENABLED,
)
from backend.db.crud import get_kb
from backend.db.session import get_db
from backend.api.auth import require_user
from backend.models.user import User
from backend.utils.logger import get_logger

_logger = get_logger(__name__)

router = APIRouter(prefix="/api/chat", tags=["chat"])


# ---------------------------------------------------------------------------
# 请求/响应模型
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    question: str
    kb_id: int | None = None
    session_id: str | None = None
    strategy: str = "hybrid"
    top_k: int | None = None
    stream: bool = True


class SourceResponse(BaseModel):
    index: int
    chunk_id: str
    filename: str
    page: int | None
    snippet: str


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    sources: list[SourceResponse]
    rewritten_query: str | None = None
    model: str


class HistoryResponse(BaseModel):
    session_id: str
    kb_id: int
    messages: list[dict]


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

def _check_session_owner(session, user: User):
    """校验会话归属：只能操作自己的会话，管理员可操作所有。"""
    if session.user_id and session.user_id != user.id and user.role != "admin":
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

    # 验证知识库访问权限
    if data.kb_id is not None:
        kb = get_kb(db, data.kb_id)
        if not kb:
            raise HTTPException(status_code=404, detail="知识库不存在")
        if not kb.is_public and kb.user_id != user.id and user.role != "admin":
            raise HTTPException(status_code=403, detail="无权访问此知识库")

    conv_mgr = _get_conversation_manager(request)

    # 创建或获取会话
    if data.session_id:
        session_obj = await conv_mgr.get_session(data.session_id)
        if not session_obj:
            session_obj = await conv_mgr.create_session(data.kb_id or 0, user_id=user.id)
        else:
            _check_session_owner(session_obj, user)
    else:
        session_obj = await conv_mgr.create_session(data.kb_id or 0, user_id=user.id)

    session_id = session_obj.session_id

    # 构建 LangGraph 初始状态
    from backend.core.rag_graph import RAGState

    # 初始化 Trace
    trace_id = None
    try:
        from backend.monitoring.langfuse_tracer import get_tracer
        tracer = get_tracer()
        trace_id = tracer.start_trace(
            question=data.question,
            session_id=session_id,
            user_id=user.id,
            kb_id=data.kb_id,
            metadata={"strategy": data.strategy, "stream": data.stream},
            tags=["chat"],
        )
    except Exception as e:
        _logger.warning("Langfuse Trace 初始化失败: %s", e)

    initial_state: RAGState = {
        "question": data.question,
        "session_id": session_id,
        "kb_id": data.kb_id,
        "user_id": user.id,
        "strategy": data.strategy,
        "top_k": data.top_k or RETRIEVAL_CONFIG.get("final_top_k", 3),
        "stream": data.stream,
        "trace_id": trace_id,
    }

    rag_graph = request.app.state.rag_graph

    if data.stream:
        from backend.core.rag_graph import stream_from_graph

        return StreamingResponse(
            stream_from_graph(rag_graph, initial_state, {
                "conversation_manager": conv_mgr,
                "retriever": request.app.state.retriever,
                "reranker": request.app.state.reranker,
                "generator": request.app.state.generator,
            }),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Session-Id": session_id,
            },
        )
    else:
        # 非流式：执行完整图
        result_state = await rag_graph.ainvoke(initial_state)

        # 结束 Trace + 性能监控
        if trace_id:
            try:
                from backend.monitoring.langfuse_tracer import get_tracer
                tracer = get_tracer()
                tracer.end_trace(
                    trace_id=trace_id,
                    answer=result_state.get("answer", ""),
                    model=result_state.get("model", ""),
                    total_tokens=result_state.get("token_usage", {}).get("total", 0),
                )

                # 告警检查
                from backend.monitoring.alerting import get_alerting_engine
                engine = get_alerting_engine()
                engine.check_faithfulness(result_state.get("faithfulness_score", 1.0) or 1.0)
                engine.check_token_budget(result_state.get("token_usage", {}).get("total", 0))
            except Exception as e:
                _logger.debug("告警检查失败: %s", e)

        # 性能指标记录
        try:
            from backend.monitoring.perf_monitor import get_perf_monitor
            pm = get_perf_monitor()
            pm.record_latency(
                retrieval_ms=result_state.get("retrieval_ms", 0),
                rerank_ms=result_state.get("rerank_ms", 0),
                generation_ms=result_state.get("generation_ms", 0),
                user_id=user.id,
                kb_id=data.kb_id,
            )
            token_usage = result_state.get("token_usage", {})
            if token_usage.get("total", 0) > 0:
                pm.record_cost(
                    model=result_state.get("model", ""),
                    prompt_tokens=token_usage.get("prompt", 0),
                    completion_tokens=token_usage.get("completion", 0),
                    user_id=user.id,
                    kb_id=data.kb_id,
                )
        except Exception as e:
            _logger.debug("性能指标记录失败: %s", e)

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
                )
                for s in result_state.get("sources", [])
            ],
            rewritten_query=result_state.get("search_query") if result_state.get("rewritten") else None,
            model=result_state.get("model", ""),
        )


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
    user_id = None if user.role == "admin" else user.id
    sessions = await conv_mgr.list_sessions(kb_id, user_id=user_id)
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
        })
    return result

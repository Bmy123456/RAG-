"""
LangGraph RAG 工作流图：编排 问题改写 → 检索 → 重排序 → 生成 → 日志记录。

将 chat.py 中的手工线性编排重构为有状态图工作流，
支持流式输出（通过 astream_events 转换为 SSE 格式）。
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict
from typing import Any, AsyncIterator, TypedDict

from langgraph.graph import END, StateGraph

from backend.utils.logger import get_logger

_logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# 状态定义
# ---------------------------------------------------------------------------
# Metadata 预过滤：查询意图分析
# ---------------------------------------------------------------------------

# 查询关键词 → 推荐的 doc_type 过滤
_QUERY_DOC_TYPE_MAP: dict[str, list[str]] = {
    # API/参考类查询
    "api": ["api_reference", "reference"],
    "reference": ["api_reference", "reference"],
    "字段": ["api_reference", "reference"],
    "参数": ["api_reference", "reference"],
    "spec": ["api_reference", "reference"],
    "配置": ["reference"],
    # 操作/任务类查询
    "如何": ["task", "tutorial"],
    "怎么": ["task", "tutorial"],
    "怎样": ["task", "tutorial"],
    "how to": ["task", "tutorial"],
    "how do": ["task", "tutorial"],
    "创建": ["task"],
    "部署": ["task", "tutorial"],
    "配置": ["task"],
    "安装": ["task"],
    "设置": ["task"],
    "实现": ["task"],
    "步骤": ["task"],
    # 概念类查询
    "什么是": ["concept"],
    "是什么": ["concept"],
    "what is": ["concept"],
    "what are": ["concept"],
    "概念": ["concept"],
    "原理": ["concept"],
    "介绍": ["concept"],
    "overview": ["concept"],
    # 工具类查询
    "kubectl": ["tool-reference"],
    "命令": ["tool-reference"],
    "tool": ["tool-reference"],
}


def analyze_query_intent(query: str) -> dict[str, Any]:
    """分析查询意图，返回推荐的过滤条件。

    返回:
        {"doc_types": [...], "confidence": float}
        - doc_types: 推荐的文档类型列表
        - confidence: 意图识别置信度 (0-1)
    """
    query_lower = query.lower()
    matched_types: dict[str, int] = {}  # doc_type → 匹配次数

    for keyword, types in _QUERY_DOC_TYPE_MAP.items():
        if keyword in query_lower:
            for t in types:
                matched_types[t] = matched_types.get(t, 0) + 1

    if not matched_types:
        return {"doc_types": [], "confidence": 0.0}

    # 按匹配次数排序
    sorted_types = sorted(matched_types.items(), key=lambda x: x[1], reverse=True)
    top_count = sorted_types[0][1]

    # 取匹配次数最多的类型
    recommended = [t for t, c in sorted_types if c == top_count]
    confidence = min(1.0, top_count / 3.0)  # 匹配 3 次以上为高置信

    return {"doc_types": recommended, "confidence": confidence}


# ---------------------------------------------------------------------------
# 置信度过滤 + Agent 追问
# ---------------------------------------------------------------------------

# 置信度阈值
CONFIDENCE_THRESHOLD = 0.4

# 追问模板
_FOLLOWUP_TEMPLATES = {
    "no_results": "抱歉，我在知识库中没有找到与您问题相关的内容。请问您能否：\n1. 换一种方式描述您的问题？\n2. 提供更多上下文信息？\n3. 确认您想查询的知识库是否正确？",
    "low_confidence": "我对找到的信息不太确定。为了给您更准确的回答，请问：\n1. 您具体想了解哪个方面？\n2. 您是在使用哪个版本的 Kubernetes？\n3. 能否提供更多细节？",
    "ambiguous": "您的问题可能涉及多个主题，我想确认一下：\n{options}",
}


def build_followup_message(
    question: str,
    reranked_docs: list,
    max_score: float,
) -> str | None:
    """检查置信度，如果过低则生成追问消息。

    返回:
        None: 置信度足够，无需追问
        str: 追问消息文本
    """
    # 无结果
    if not reranked_docs:
        return _FOLLOWUP_TEMPLATES["no_results"]

    # 最高分低于阈值
    if max_score < CONFIDENCE_THRESHOLD:
        return _FOLLOWUP_TEMPLATES["low_confidence"]

    # 检查结果是否过于分散（top3 分数差异过大）
    if len(reranked_docs) >= 3:
        scores = [getattr(r, "score", 0) for r in reranked_docs[:3]]
        if max(scores) - min(scores) > 0.3:
            # 结果分散，可能需要澄清
            topics = set()
            for doc in reranked_docs[:3]:
                meta = getattr(doc, "metadata", {})
                title = meta.get("section_title", "") or meta.get("title", "")
                if title:
                    topics.add(title)
            if len(topics) >= 2:
                options = "\n".join(f"  - {t}" for t in list(topics)[:3])
                return _FOLLOWUP_TEMPLATES["ambiguous"].format(options=options)

    return None


# ---------------------------------------------------------------------------
# RAG 状态定义
# ---------------------------------------------------------------------------

class RAGState(TypedDict, total=False):
    """RAG 工作流状态，在图的所有节点间流转。"""

    # ── 输入 ──────────────────────────────────────────────
    question: str               # 用户原始问题
    session_id: str | None      # 会话 ID
    kb_id: int | None           # 知识库 ID
    user_id: int                # 用户 ID
    strategy: str               # 检索策略: dense / sparse / hybrid
    top_k: int | None           # 重排序后返回数量
    stream: bool                # 是否流式
    trace_id: str | None        # Langfuse Trace ID

    # ── 中间状态 ──────────────────────────────────────────
    search_query: str           # 改写后的检索查询
    rewritten: bool             # 是否经过改写
    retrieved_docs: list        # 检索结果 (RetrievalResult)
    reranked_docs: list         # 重排序结果 (RerankResult)
    history: list[dict]         # 对话历史 [{"role": ..., "content": ...}]

    # ── 输出 ──────────────────────────────────────────────
    answer: str                 # 生成的回答
    sources: list[dict]         # 引用来源
    model: str                  # 使用的模型
    token_usage: dict           # token 用量

    # ── 指标 ──────────────────────────────────────────────
    retrieval_ms: int           # 检索耗时
    rerank_ms: int              # 重排序耗时
    generation_ms: int          # 生成耗时
    faithfulness_score: float | None
    utilization_rate: float | None
    hallucination_rate: float | None

    # ── 置信度 ──────────────────────────────────────────
    max_rerank_score: float     # 重排序最高分
    needs_followup: bool        # 是否需要追问
    followup_message: str       # 追问消息

    # ── 内部标记 ──────────────────────────────────────────
    _log_data: dict             # 传递给日志节点的数据


# ---------------------------------------------------------------------------
# 节点函数
# ---------------------------------------------------------------------------

async def rewrite_node(state: RAGState, *, components: dict) -> dict:
    """节点 1：问题改写 + 获取对话历史。"""
    conv_mgr = components["conversation_manager"]

    search_query, original_query, was_rewritten = await conv_mgr.process_query(
        state["question"], state["session_id"],
    )

    # 获取截断后的历史
    history_msgs = await conv_mgr.get_truncated_history(state["session_id"])
    history = [{"role": m.role, "content": m.content} for m in history_msgs]

    return {
        "search_query": search_query,
        "rewritten": was_rewritten,
        "history": history,
    }


async def retrieve_node(state: RAGState, *, components: dict) -> dict:
    """节点 2：混合检索 + Metadata 预过滤。"""
    from backend.core.vector_store import SearchFilter

    retriever = components["retriever"]

    # Metadata 预过滤：分析查询意图，构建过滤条件
    intent = analyze_query_intent(state["search_query"])

    search_filter = SearchFilter(kb_id=state.get("kb_id"))

    # 如果意图识别有足够置信度，添加 doc_type 过滤
    if intent["confidence"] >= 0.3 and intent["doc_types"]:
        # 取置信度最高的 doc_type（如果多个，取第一个）
        search_filter.doc_type = intent["doc_types"][0]

    retrieval_start = time.time()
    retrieval_results = await retriever.retrieve(
        query=state["search_query"],
        search_filter=search_filter,
        top_k=state.get("top_k"),
        strategy=state.get("strategy", "hybrid"),
    )
    retrieval_ms = int((time.time() - retrieval_start) * 1000)

    return {
        "retrieved_docs": retrieval_results,
        "retrieval_ms": retrieval_ms,
    }


async def rerank_node(state: RAGState, *, components: dict) -> dict:
    """节点 3：重排序 + 置信度检查。"""
    from backend.config.settings import RETRIEVAL_CONFIG

    retrieval_results = state.get("retrieved_docs", [])

    if not retrieval_results:
        followup = build_followup_message(state["search_query"], [], 0.0)
        return {
            "reranked_docs": [],
            "rerank_ms": 0,
            "max_rerank_score": 0.0,
            "needs_followup": followup is not None,
            "followup_message": followup or "",
        }

    reranker = components["reranker"]

    from backend.core.reranker import RerankInput
    rerank_inputs = [RerankInput.from_retrieval_result(r) for r in retrieval_results]

    final_top_k = state.get("top_k") or RETRIEVAL_CONFIG.get("final_top_k", 3)

    rerank_start = time.time()
    rerank_results = await reranker.rerank(state["search_query"], rerank_inputs, top_k=final_top_k)
    rerank_ms = int((time.time() - rerank_start) * 1000)

    # 置信度检查
    max_score = max((r.score for r in rerank_results), default=0.0)
    followup = build_followup_message(state["search_query"], rerank_results, max_score)

    return {
        "reranked_docs": rerank_results,
        "rerank_ms": rerank_ms,
        "max_rerank_score": max_score,
        "needs_followup": followup is not None,
        "followup_message": followup or "",
    }


async def generate_node(state: RAGState, *, components: dict) -> dict:
    """节点 4：生成回答（非流式）。如果置信度过低，返回追问消息。"""

    # 置信度过低：直接返回追问消息，不调用 LLM
    if state.get("needs_followup"):
        return {
            "answer": state.get("followup_message", ""),
            "sources": [],
            "model": "system",
            "token_usage": {"prompt": 0, "completion": 0, "total": 0},
            "generation_ms": 0,
        }

    generator = components["generator"]

    generation_start = time.time()

    result = await generator.generate(
        question=state["question"],
        documents=state.get("reranked_docs", []),
        history=state.get("history"),
    )

    generation_ms = int((time.time() - generation_start) * 1000)

    sources_data = [
        {
            "index": s.index,
            "chunk_id": s.chunk_id,
            "filename": s.filename,
            "page": s.page,
            "snippet": s.snippet,
        }
        for s in result.sources
    ]

    return {
        "answer": result.answer,
        "sources": sources_data,
        "model": result.model,
        "token_usage": result.token_usage,
        "generation_ms": generation_ms,
    }


async def log_node(state: RAGState, *, components: dict) -> dict:
    """节点 5：持久化对话 + 记录查询日志 + 计算质量指标。"""
    from backend.config.settings import QA_LOGGING_ENABLED

    conv_mgr = components["conversation_manager"]
    session_id = state.get("session_id")

    # 保存助手消息
    if session_id:
        await conv_mgr.add_assistant_message(
            session_id, state.get("answer", ""),
            metadata={"sources": state.get("sources", [])},
        )

    # 计算质量指标
    faithfulness_score = 0.0
    utilization_rate = 0.0
    hallucination_rate = 0.0

    reranked_docs = state.get("reranked_docs", [])
    answer = state.get("answer", "")

    if reranked_docs and answer:
        try:
            from backend.evaluation.evaluate_generation import faithfulness as calc_faithfulness
            context = "\n".join(d.content for d in reranked_docs if d.content)
            if context:
                faithfulness_score = round(calc_faithfulness(answer, context), 4)
                hallucination_rate = round(1.0 - faithfulness_score, 4)
            cited_ids = {s.get("chunk_id") for s in state.get("sources", []) if s.get("chunk_id")}
            all_ids = {d.chunk_id for d in reranked_docs}
            utilization_rate = round(len(cited_ids & all_ids) / max(1, len(all_ids)), 4)
        except Exception as e:
            _logger.warning("质量指标计算失败: %s", e)

    # 记录查询日志
    if QA_LOGGING_ENABLED:
        try:
            from backend.api.evaluation import get_query_logger
            from backend.db.session import SessionLocal

            retrieval_ms = state.get("retrieval_ms", 0)
            rerank_ms = state.get("rerank_ms", 0)
            generation_ms = state.get("generation_ms", 0)
            latency_ms = retrieval_ms + rerank_ms + generation_ms

            log_db = SessionLocal()
            try:
                logger = get_query_logger()
                logger.log(log_db, {
                    "session_id": session_id,
                    "user_id": state.get("user_id"),
                    "kb_id": state.get("kb_id"),
                    "question": state.get("question", ""),
                    "rewritten_query": state.get("search_query") if state.get("rewritten") else None,
                    "answer": answer,
                    "sources_json": json.dumps(state.get("sources", []), ensure_ascii=False),
                    "model": state.get("model", ""),
                    "latency_ms": latency_ms,
                    "token_prompt": state.get("token_usage", {}).get("prompt", 0),
                    "token_completion": state.get("token_usage", {}).get("completion", 0),
                    "token_total": state.get("token_usage", {}).get("total", 0),
                    "retrieval_strategy": state.get("strategy", "hybrid"),
                    "retrieval_count": len(state.get("retrieved_docs", [])),
                    "reranked_count": len(reranked_docs),
                    "retrieval_ms": retrieval_ms,
                    "rerank_ms": rerank_ms,
                    "generation_ms": generation_ms,
                    "retrieved_chunk_ids": json.dumps(
                        [r.chunk_id for r in state.get("retrieved_docs", [])], ensure_ascii=False
                    ),
                    "reranked_chunk_ids": json.dumps(
                        [r.chunk_id for r in reranked_docs], ensure_ascii=False
                    ),
                    "faithfulness_score": faithfulness_score,
                    "utilization_rate": utilization_rate,
                    "hallucination_rate": hallucination_rate,
                })
            finally:
                log_db.close()
        except Exception as e:
            _logger.warning("查询日志持久化失败 (user=%s, kb=%s): %s",
                          state.get("user_id"), state.get("kb_id"), e)

    return {
        "faithfulness_score": faithfulness_score,
        "utilization_rate": utilization_rate,
        "hallucination_rate": hallucination_rate,
    }


# ---------------------------------------------------------------------------
# 图构建
# ---------------------------------------------------------------------------

def build_rag_graph(components: dict) -> Any:
    """构建并编译 RAG 工作流图。

    参数:
        components: 已初始化的组件字典
            - conversation_manager: ConversationManager
            - retriever: HybridRetriever
            - reranker: BaseReranker
            - generator: AnswerGenerator

    返回:
        编译后的 LangGraph CompiledGraph
    """
    from functools import partial

    workflow = StateGraph(RAGState)

    # 注册节点（通过 partial 绑定 components 参数）
    workflow.add_node("rewrite", partial(rewrite_node, components=components))
    workflow.add_node("retrieve", partial(retrieve_node, components=components))
    workflow.add_node("rerank", partial(rerank_node, components=components))
    workflow.add_node("generate", partial(generate_node, components=components))
    workflow.add_node("log", partial(log_node, components=components))

    # 定义边
    workflow.set_entry_point("rewrite")
    workflow.add_edge("rewrite", "retrieve")
    workflow.add_edge("retrieve", "rerank")
    workflow.add_edge("rerank", "generate")
    workflow.add_edge("generate", "log")
    workflow.add_edge("log", END)

    return workflow.compile()


# ---------------------------------------------------------------------------
# 监控指标记录（流式和非流式路径共享）
# ---------------------------------------------------------------------------

def _record_monitoring_metrics(state: dict[str, Any], user_id: int,
                                kb_id: int | None, trace_id: str | None) -> None:
    """记录 Trace 结束、告警检查、性能指标。流式/非流式路径共用。"""
    token_usage = state.get("token_usage", {})
    total_tokens = token_usage.get("total", 0)

    # 结束 Langfuse Trace
    if trace_id:
        try:
            from backend.monitoring.langfuse_tracer import get_tracer
            tracer = get_tracer()
            tracer.end_trace(
                trace_id=trace_id,
                answer=state.get("answer", ""),
                model=state.get("model", ""),
                total_tokens=total_tokens,
            )
        except Exception as e:
            _logger.debug("Trace 结束记录失败: %s", e)

    # 告警检查
    try:
        from backend.monitoring.alerting import get_alerting_engine
        engine = get_alerting_engine()
        engine.check_faithfulness(state.get("faithfulness_score", 1.0) or 1.0)
        engine.check_token_budget(total_tokens)
    except Exception as e:
        _logger.debug("告警检查失败: %s", e)

    # 性能指标记录
    try:
        from backend.monitoring.perf_monitor import get_perf_monitor
        pm = get_perf_monitor()
        pm.record_latency(
            retrieval_ms=state.get("retrieval_ms", 0),
            rerank_ms=state.get("rerank_ms", 0),
            generation_ms=state.get("generation_ms", 0),
            user_id=user_id,
            kb_id=kb_id,
        )
        if total_tokens > 0:
            pm.record_cost(
                model=state.get("model", ""),
                prompt_tokens=token_usage.get("prompt", 0),
                completion_tokens=token_usage.get("completion", 0),
                user_id=user_id,
                kb_id=kb_id,
            )
    except Exception as e:
        _logger.debug("性能指标记录失败: %s", e)


# ---------------------------------------------------------------------------
# 流式输出适配（SSE 格式）
# ---------------------------------------------------------------------------

async def stream_from_graph(
    graph: Any,
    initial_state: RAGState,
    components: dict,
) -> AsyncIterator[str]:
    """将 LangGraph 的流式输出转换为 SSE 格式。

    流程：
    1. 先执行 rewrite → retrieve → rerank（非流式节点）
    2. 流式执行 generate 节点，逐 token yield SSE 行
    3. 执行 log 节点
    4. yield [SOURCES] 和 [DONE]

    参数:
        graph:         编译后的 LangGraph
        initial_state: 初始状态
        components:    组件字典

    Yields:
        SSE 格式字符串行
    """
    # 执行前三个节点（非流式）
    state = dict(initial_state)

    # rewrite
    rewrite_result = await rewrite_node(state, components=components)
    state.update(rewrite_result)

    # retrieve
    retrieve_result = await retrieve_node(state, components=components)
    state.update(retrieve_result)

    # rerank（含置信度检查）
    rerank_result = await rerank_node(state, components=components)
    state.update(rerank_result)

    # 置信度过低：直接返回追问消息，不调用 LLM
    if state.get("needs_followup"):
        followup = state.get("followup_message", "")
        yield f"data: {followup}\n\n"
        yield f"data: [SOURCES][]\n\n"
        yield "data: [DONE]\n\n"
        # 记录日志
        state.update({
            "answer": followup,
            "sources": [],
            "model": "system",
            "token_usage": {"prompt": 0, "completion": 0, "total": 0},
            "generation_ms": 0,
        })
        await log_node(state, components=components)
        return

    # generate（流式）
    generator = components["generator"]
    generation_start = time.time()
    full_answer = ""
    sources_data = []

    try:
        async for chunk in generator.generate_stream(
            question=state["question"],
            documents=state.get("reranked_docs", []),
            history=state.get("history"),
        ):
            if chunk.startswith("__SOURCES__"):
                raw = chunk[len("__SOURCES__"):]
                try:
                    sources_data = json.loads(raw)
                except json.JSONDecodeError:
                    sources_data = []
                yield f"data: [SOURCES]{raw}\n\n"
            else:
                full_answer += chunk
                yield f"data: {chunk}\n\n"
    except Exception as e:
        error_msg = f"\n\n⚠️ 生成出错: {type(e).__name__}: {str(e)}"
        full_answer += error_msg
        yield f"data: {error_msg}\n\n"

    generation_ms = int((time.time() - generation_start) * 1000)

    # 更新状态
    state.update({
        "answer": full_answer,
        "sources": sources_data,
        "model": generator.model_name,
        "token_usage": {"prompt": 0, "completion": 0, "total": 0},
        "generation_ms": generation_ms,
    })

    yield "data: [DONE]\n\n"

    # 日志记录 + 监控指标（不阻塞流式输出）
    await log_node(state, components=components)
    _record_monitoring_metrics(
        state, user_id=initial_state.get("user_id", 0),
        kb_id=initial_state.get("kb_id"),
        trace_id=initial_state.get("trace_id"),
    )

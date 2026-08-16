"""
LangGraph RAG 工作流图：编排 问题改写 → 检索 → 重排序 → 生成 → 日志记录。

将 chat.py 中的手工线性编排重构为有状态图工作流，
支持流式输出（通过 astream_events 转换为 SSE 格式）。
"""

from __future__ import annotations

import json
import re
import time
from backend.core.layered_cache import cache_key
from dataclasses import asdict
from typing import Any, AsyncIterator, TypedDict

from langgraph.graph import END, StateGraph

from backend.utils.logger import get_logger
from backend.observability.metrics import (
    CACHE_REQUESTS, EMPTY_RETRIEVAL, LLM_REQUESTS, LLM_TOKENS,
    QUALITY_SCORE, RETRIEVAL_RESULTS, measure_stage,
)
from backend.observability.tracing import observe_span, set_span_attributes

_logger = get_logger(__name__)


def _cache_context(state: RAGState, components: dict) -> tuple[Any, str, str]:
    cache = components.get("cache")
    security_context = state.get("security_context")
    namespace = security_context.cache_scope if security_context is not None else "unauthorized"
    budget = components.get("agent_budget")
    policy_fingerprint = state.get("agent_policy_fingerprint") or getattr(budget, "fingerprint", "standard")
    signature = ":".join([
        components.get("cache_signature", "default"),
        f"mode={state.get('rag_mode', 'standard')}",
        f"backend={state.get('retrieval_backend', 'retrieval-pipeline')}",
        f"agent={policy_fingerprint}",
        f"tools={','.join(sorted(state.get('allowed_tools', [])))}",
    ])
    return cache, namespace, signature


def _result_to_dict(result) -> dict:
    return {
        "chunk_id": result.chunk_id,
        "content": result.content,
        "metadata": result.metadata,
        "score": result.score,
        "source": result.source,
    }


def _dict_to_retrieval_result(data: dict):
    from backend.core.retrieval import RetrievalResult
    return RetrievalResult(**data)


def _rerank_to_dict(result) -> dict:
    return {
        "chunk_id": result.chunk_id,
        "content": result.content,
        "metadata": result.metadata,
        "score": result.score,
        "original_score": result.original_score,
    }


def _dict_to_rerank_result(data: dict):
    from backend.core.reranker import RerankResult
    return RerankResult(**data)


def _answer_cache_key(state: RAGState, components: dict) -> str:
    _, namespace, signature = _cache_context(state, components)
    return cache_key(
        namespace,
        "answer",
        state.get("question", ""),
        state.get("search_query", ""),
        signature,
        state.get("strategy", "auto"),
        state.get("top_k"),
    )


def _semantic_signature(state: RAGState, components: dict) -> tuple[str, str]:
    _, namespace, signature = _cache_context(state, components)
    return namespace, ":".join([
        signature,
        f"strategy={state.get('strategy', 'auto')}",
        f"top_k={state.get('top_k')}",
    ])


async def semantic_cache_lookup_node(state: RAGState, *, components: dict) -> dict:
    semantic_cache = components.get("semantic_cache")
    if semantic_cache is None or state.get("rag_mode", "standard") != "standard":
        return {"semantic_cache_hit": False}
    namespace, signature = _semantic_signature(state, components)
    payload = await semantic_cache.get(
        namespace, signature, state.get("search_query") or state.get("question", ""),
    )
    if payload is None:
        CACHE_REQUESTS.labels(cache_type="semantic", result="miss").inc()
        return {"semantic_cache_hit": False}
    CACHE_REQUESTS.labels(cache_type="semantic", result="hit").inc()
    return {
        **payload,
        "semantic_cache_hit": True,
        "cache_hit": True,
        "retrieval_ms": 0,
        "rerank_ms": 0,
        "generation_ms": 0,
    }


async def _store_answer_caches(
    state: RAGState,
    components: dict,
    key: str,
    namespace: str,
    payload: dict,
) -> None:
    cache = components.get("cache")
    ttl = components.get("cache_ttls", {}).get("answer", 3600)
    if cache is not None:
        cache.set(key, payload, namespace, ttl_seconds=ttl)
    semantic_cache = components.get("semantic_cache")
    if (
        semantic_cache is not None
        and state.get("rag_mode", "standard") == "standard"
        and payload.get("answer_mode") != "abstain"
        and payload.get("citations")
    ):
        semantic_namespace, signature = _semantic_signature(state, components)
        await semantic_cache.set(
            semantic_namespace,
            signature,
            state.get("search_query") or state.get("question", ""),
            payload,
        )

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
    strategy_plan: dict         # 路由器产出的策略计划（Modular RAG）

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
    cache, namespace, signature = _cache_context(state, components)
    key = cache_key(namespace, "rewrite", state["question"], state.get("session_id"), signature)
    if cache is not None:
        cached = cache.get(key)
        if cached is not None:
            await conv_mgr.add_user_message(state["session_id"], state["question"])
            history_msgs = await conv_mgr.get_truncated_history(state["session_id"])
            return {
                **cached,
                "history": [{"role": m.role, "content": m.content} for m in history_msgs],
            }

    rewriter = components.get("rewriter")

    pipeline_config = components.get("pipeline_config")
    rewrite_enabled = (
        pipeline_config is None
        or (
            pipeline_config.rewriter.enabled
            and pipeline_config.rewriter.strategy == "llm"
        )
    )
    if rewriter is not None:
        history_messages = await conv_mgr.get_truncated_history(state["session_id"])
        history = [{"role": m.role, "content": m.content} for m in history_messages]
        search_query, was_rewritten = await rewriter.rewrite(state["question"], history)
        await conv_mgr.add_user_message(state["session_id"], state["question"])
    else:
        search_query, original_query, was_rewritten = await conv_mgr.process_query(
            state["question"], state["session_id"], rewrite_enabled=rewrite_enabled,
        )

    # 获取截断后的历史
    history_msgs = await conv_mgr.get_truncated_history(state["session_id"])
    history = [{"role": m.role, "content": m.content} for m in history_msgs]

    result = {
        "search_query": search_query,
        "rewritten": was_rewritten,
        "history": history,
    }
    if cache is not None:
        cache.set(key, result, namespace, ttl_seconds=components.get("cache_ttls", {}).get("rewrite", 900))
    return result


async def retrieve_node(state: RAGState, *, components: dict) -> dict:
    security_context = state.get("security_context")
    if security_context is None or not security_context.can_access_kb(state.get("kb_id")):
        raise PermissionError("retrieval security context is required")
    analyzer = components.get("query_analyzer")
    advanced = components.get("advanced_retriever")
    if analyzer is not None and advanced is not None:
        analysis = await analyzer.analyze(
            state["search_query"], state.get("kb_id"),
            "\n".join(item.get("content", "") for item in state.get("history", [])[-4:]),
            cache_namespace=security_context.cache_scope,
        )
        faq = advanced.match_faq(security_context, state.get("kb_id"), analysis.corrected_query)
        if faq is not None:
            return {"query_analysis": analysis.to_dict(), "faq_match": faq,
                    "retrieved_docs": faq.evidence, "retrieval_ms": 0}
        started = time.time()
        results = await advanced.retrieve(
            analysis, security_context, state.get("kb_id"),
            top_k=(components.get("pipeline_config").retrieval.initial_top_k if components.get("pipeline_config") else 20),
        )
        RETRIEVAL_RESULTS.labels(stage="chunk_level", result="success").observe(len(results))
        if not results:
            EMPTY_RETRIEVAL.labels(strategy=state.get("strategy", "hybrid")).inc()
        return {"query_analysis": analysis.to_dict(), "retrieved_docs": results,
                "retrieval_ms": int((time.time() - started) * 1000)}
    """节点 2：混合检索 + Metadata 预过滤。"""
    from backend.core.vector_store import SearchFilter

    cache, namespace, signature = _cache_context(state, components)
    pipeline_config = components.get("pipeline_config")
    plan = state.get("strategy_plan", {})

    # Metadata 预过滤：分析查询意图，构建过滤条件
    intent = analyze_query_intent(state["search_query"])

    search_filter = SearchFilter.from_security_context(security_context, kb_id=state.get("kb_id"))

    # 如果意图识别有足够置信度，添加 doc_type 过滤
    if intent["confidence"] >= 0.3 and intent["doc_types"]:
        # 取置信度最高的 doc_type（如果多个，取第一个）
        search_filter.doc_type = intent["doc_types"][0]

    retrieval_start = time.time()
    strategy = plan.get("retrieval") or state.get("strategy", "hybrid")
    if strategy == "auto":
        strategy = (
            pipeline_config.router.default_strategies["retrieval"]
            if pipeline_config is not None else "hybrid"
        )
    retrieval_top_k = plan.get("retrieval_top_k")
    if retrieval_top_k is None:
        retrieval_top_k = (
            pipeline_config.retrieval.initial_top_k
            if pipeline_config is not None else state.get("top_k")
        )
    use_parent_child = bool(
        plan.get(
            "parent_child",
            pipeline_config.retrieval.parent_child_enabled if pipeline_config is not None else False,
        )
    )

    key = cache_key(namespace, "retrieval", state["search_query"], strategy, retrieval_top_k,
                    use_parent_child, getattr(search_filter, "__dict__", {}), signature)
    if cache is not None:
        cached = cache.get(key)
        if cached is not None:
            return {"retrieved_docs": [_dict_to_retrieval_result(item) for item in cached], "retrieval_ms": 0}

    retriever = components["retriever"]
    retrieval_results = await retriever.retrieve(
        query=state["search_query"],
        search_filter=search_filter,
        top_k=retrieval_top_k,
        strategy=strategy,
        use_parent_child=use_parent_child,
    )
    retrieval_ms = int((time.time() - retrieval_start) * 1000)
    RETRIEVAL_RESULTS.labels(stage="chunk_level", result="success").observe(len(retrieval_results))
    if not retrieval_results:
        EMPTY_RETRIEVAL.labels(strategy=strategy).inc()

    result = {
        "retrieved_docs": retrieval_results,
        "retrieval_ms": retrieval_ms,
    }
    if cache is not None:
        cache.set(key, [_result_to_dict(item) for item in retrieval_results], namespace,
                  ttl_seconds=components.get("cache_ttls", {}).get("retrieval", 900))
    return result


async def rerank_node(state: RAGState, *, components: dict) -> dict:
    """节点 3：重排序 + 置信度检查。"""
    from backend.config.settings import RETRIEVAL_CONFIG

    retrieval_results = state.get("retrieved_docs", [])

    if state.get("faq_match") is not None:
        from backend.core.reranker import RerankResult
        results = [RerankResult(item.chunk_id, item.content, item.metadata, 1.0, 1.0) for item in retrieval_results]
        return {"reranked_docs": results, "rerank_ms": 0, "max_rerank_score": 1.0,
                "needs_followup": False, "followup_message": ""}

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

    plan = state.get("strategy_plan", {})
    pipeline_config = components.get("pipeline_config")
    final_top_k = (
        state.get("top_k")
        or plan.get("top_k")
        or (pipeline_config.reranker.top_k if pipeline_config is not None else None)
        or RETRIEVAL_CONFIG.get("final_top_k", 3)
    )

    rerank_start = time.time()
    cache, namespace, signature = _cache_context(state, components)
    key = cache_key(namespace, "rerank", state.get("search_query", ""),
                    [_result_to_dict(item) for item in retrieval_results], final_top_k, signature)
    if cache is not None:
        cached = cache.get(key)
        if cached is not None:
            rerank_results = [_dict_to_rerank_result(item) for item in cached]
            max_score = max((r.score for r in rerank_results), default=0.0)
            followup = build_followup_message(state["search_query"], rerank_results, max_score)
            return {"reranked_docs": rerank_results, "rerank_ms": 0,
                    "max_rerank_score": max_score, "needs_followup": followup is not None,
                    "followup_message": followup or ""}
    rerank_results = await reranker.rerank(state["search_query"], rerank_inputs, top_k=final_top_k)
    advanced = components.get("advanced_retriever")
    if advanced is not None:
        window = getattr(getattr(pipeline_config, "retrieval", None), "neighbor_window", 1)
        rerank_results = await advanced.expand_neighbors(
            rerank_results, state.get("security_context"), state.get("kb_id"), window,
        )
    rerank_ms = int((time.time() - rerank_start) * 1000)

    # 置信度检查
    max_score = max((r.score for r in rerank_results), default=0.0)
    followup = build_followup_message(state["search_query"], rerank_results, max_score)

    result = {
        "reranked_docs": rerank_results,
        "rerank_ms": rerank_ms,
        "max_rerank_score": max_score,
        "needs_followup": followup is not None,
        "followup_message": followup or "",
    }
    if cache is not None:
        cache.set(key, [_rerank_to_dict(item) for item in rerank_results], namespace,
                  ttl_seconds=components.get("cache_ttls", {}).get("rerank", 900))
    return result


async def generate_node(state: RAGState, *, components: dict) -> dict:
    """节点 4：生成回答（非流式）。如果置信度过低，返回追问消息。"""

    # 置信度过低：直接返回追问消息，不调用 LLM
    if state.get("needs_followup"):
        return {
            "answer": state.get("followup_message", ""),
            "sources": [],
            "claims": [],
            "citations": [],
            "answer_mode": "abstain",
            "model": "system",
            "token_usage": {"prompt": 0, "completion": 0, "total": 0},
            "generation_ms": 0,
        }

    cache, namespace, signature = _cache_context(state, components)
    key = _answer_cache_key(state, components)
    if cache is not None:
        cached = cache.get(key)
        if cached is not None:
            return {**cached, "generation_ms": 0, "cache_hit": True}

    from backend.core.provenance import extractive_answer, faq_result, ground_generated_answer, validate_provenance
    documents = state.get("reranked_docs", [])
    faq = state.get("faq_match")
    intent = state.get("query_analysis", {}).get("intent", "factual")
    if faq is not None:
        provenance = faq_result(faq.answer, documents)
        provenance = _validate_provenance_with_spans(provenance, state, components)
        payload = {**provenance.to_dict(), "sources": _sources_from_citations(provenance.citations),
                   "model": "faq", "token_usage": {"prompt": 0, "completion": 0, "total": 0},
                   "generation_ms": 0}
        await _store_answer_caches(state, components, key, namespace, payload)
        return payload
    if intent in {"factual", "parameter", "definition"}:
        provenance = extractive_answer(state["question"], documents)
        if provenance is not None:
            provenance = _validate_provenance_with_spans(provenance, state, components)
            payload = {**provenance.to_dict(), "sources": _sources_from_citations(provenance.citations),
                       "model": "extractive", "token_usage": {"prompt": 0, "completion": 0, "total": 0},
                       "generation_ms": 0}
            await _store_answer_caches(state, components, key, namespace, payload)
            return payload

    generator = components["generator"]

    generation_start = time.time()

    generate_method = getattr(generator, "generate_structured", generator.generate)
    result = await generate_method(
        question=state["question"], documents=documents, history=state.get("history"),
    )

    generation_ms = int((time.time() - generation_start) * 1000)
    LLM_REQUESTS.labels(
        provider=getattr(generator, "provider", "default"),
        model=getattr(generator, "model_name", "default"), result="success",
    ).inc()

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

    with observe_span("claim.extract", **{"context.count": len(documents)}):
        provenance = ground_generated_answer(result.answer, documents)
    provenance = _validate_provenance_with_spans(provenance, state, components)
    result = {
        **provenance.to_dict(),
        "sources": _sources_from_citations(provenance.citations) or sources_data,
        "model": result.model,
        "token_usage": result.token_usage,
        "generation_ms": generation_ms,
    }
    for direction, count in (("input", result["token_usage"].get("prompt", 0)),
                             ("output", result["token_usage"].get("completion", 0))):
        LLM_TOKENS.labels(
            provider=getattr(generator, "provider", "default"),
            model=result.get("model", "default"), direction=direction,
        ).inc(count or 0)
    await _store_answer_caches(state, components, key, namespace, result)
    return result


def _sources_from_citations(citations) -> list[dict]:
    return [{"index": index, "chunk_id": item.chunk_id, "filename": item.filename,
             "page": item.page, "snippet": item.quote[:200],
             "source_type": item.source_type, "url": item.url,
             "execution_id": item.execution_id, "code_hash": item.code_hash,
             "derived_from": item.derived_from}
            for index, item in enumerate(citations, 1)]


def _validate_provenance_with_spans(provenance, state: RAGState, components: dict):
    if components.get("session_factory") is None:
        return provenance
    from backend.core.provenance import validate_provenance
    with observe_span("citation.verify", **{
        "citation.input_count": len(getattr(provenance, "citations", [])),
        "claim.input_count": len(getattr(provenance, "claims", [])),
    }):
        return validate_provenance(
            provenance, components["session_factory"], state["security_context"],
            state.get("evidence_registry"),
        )


async def log_node(state: RAGState, *, components: dict) -> dict:
    """节点 5：持久化对话 + 记录查询日志 + 计算质量指标。"""
    from backend.config.settings import QA_LOGGING_ENABLED

    conv_mgr = components["conversation_manager"]
    session_id = state.get("session_id")

    # 保存助手消息
    if session_id:
        await conv_mgr.add_assistant_message(
            session_id, state.get("answer", ""),
            metadata={
                "sources": state.get("sources", []),
                "claims": state.get("claims", []),
                "citations": state.get("citations", []),
                "answer_mode": state.get("answer_mode", "abstain"),
                "rag_mode": state.get("rag_mode", "standard"),
                "retrieval_backend": state.get("retrieval_backend", "retrieval-pipeline"),
                "agent_trace": state.get("agent_trace", []),
                "agent_metrics": state.get("agent_metrics", {}),
                "allowed_tools": state.get("allowed_tools", []),
            },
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
    claims = state.get("claims", [])
    citations = state.get("citations", [])
    supported_claims = sum(1 for item in claims if item.get("citations"))
    citation_precision = round(supported_claims / max(1, len(claims)), 4) if claims else 0.0
    cited_trace_ids = {citation for item in claims for citation in item.get("citations", [])}
    citation_coverage = round(len(cited_trace_ids) / max(1, len(citations)), 4) if citations else 0.0
    faq_hit = 1.0 if state.get("answer_mode") == "faq" else 0.0
    unique_contexts = {item.content[:160].casefold() for item in reranked_docs if item.content}
    mmr_diversity = round(len(unique_contexts) / max(1, len(reranked_docs)), 4) if reranked_docs else 0.0
    online_metrics = {
        "faithfulness": faithfulness_score,
        "citation_precision": citation_precision,
        "citation_coverage": citation_coverage,
        "faq_hit": faq_hit,
        "mmr_diversity": mmr_diversity,
    }
    for metric_name, metric_value in online_metrics.items():
        QUALITY_SCORE.labels(metric=metric_name, mode=state.get("rag_mode", "standard")).observe(metric_value)
    langfuse_trace_id = state.get("langfuse_trace_id") or state.get("trace_id")
    if langfuse_trace_id:
        try:
            from backend.monitoring.langfuse_tracer import get_tracer
            langfuse_tracer = get_tracer()
            for metric_name, metric_value in online_metrics.items():
                langfuse_tracer.add_score(langfuse_trace_id, metric_name, metric_value)
        except Exception as exc:
            _logger.debug("Langfuse quality score failed: %s", exc)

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
                    "tenant_id": state["security_context"].tenant_id,
                    "trace_id": state.get("otel_trace_id"),
                    "request_id": state.get("request_id"),
                    "user_id_hash": state.get("user_id_hash"),
                    "session_id": session_id,
                    "user_id": state.get("user_id"),
                    "kb_id": state.get("kb_id"),
                    "question": state.get("question", ""),
                    "rewritten_query": state.get("search_query") if state.get("rewritten") else None,
                    "answer": answer,
                    "sources_json": json.dumps(state.get("sources", []), ensure_ascii=False),
                    "claims_json": json.dumps(state.get("claims", []), ensure_ascii=False),
                    "citations_json": json.dumps(state.get("citations", []), ensure_ascii=False),
                    "answer_mode": state.get("answer_mode", "abstain"),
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
                    "citation_precision": citation_precision,
                    "citation_coverage": citation_coverage,
                    "faq_hit": faq_hit,
                    "mmr_diversity": mmr_diversity,
                    "rag_mode": state.get("rag_mode", "standard"),
                    "retrieval_backend": state.get("retrieval_backend", "retrieval-pipeline"),
                    "agent_trace_json": json.dumps(state.get("agent_trace", []), ensure_ascii=False),
                    "agent_rounds": state.get("agent_metrics", {}).get("rounds", 0),
                    "agent_tool_calls": state.get("agent_metrics", {}).get("tool_calls", 0),
                    "agent_tool_elapsed_ms": state.get("agent_metrics", {}).get("tool_elapsed_ms", 0),
                    "agent_web_calls": state.get("tool_counts", {}).get("web_search", 0),
                    "agent_code_calls": state.get("tool_counts", {}).get("code_interpreter", 0),
                    "agent_web_elapsed_ms": sum(
                        item.get("elapsed_ms", 0) for item in state.get("agent_trace", [])
                        if item.get("tool") == "web_search"
                    ),
                    "agent_code_elapsed_ms": sum(
                        item.get("elapsed_ms", 0) for item in state.get("agent_trace", [])
                        if item.get("tool") == "code_interpreter"
                    ),
                })
                from backend.observability.store import persist_query_run
                persist_query_run(log_db, state, online_metrics)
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

def build_rag_graph(components: dict, pipeline_config=None) -> Any:
    """构建并编译 RAG 工作流图（Modular RAG — 策略可插拔）。

    参数:
        components: 已初始化的组件字典
            - conversation_manager: ConversationManager
            - retriever: HybridRetriever
            - reranker: BaseReranker
            - generator: AnswerGenerator
        pipeline_config: 可选 RAGPipelineConfig，启用路由器 + 策略选择
            - 不传则保持向后兼容（线性 5 节点图）

    返回:
        编译后的 LangGraph CompiledGraph
    """
    from functools import partial

    workflow = StateGraph(RAGState)
    runtime_components = dict(components)
    if pipeline_config is not None:
        runtime_components["pipeline_config"] = pipeline_config

    # 绑定配置到节点
    bound_rewrite = partial(rewrite_node, components=runtime_components)
    def instrument(node_name: str, span_name: str, node):
        async def wrapped(state):
            strategy = state.get("strategy", "default")
            langfuse_span_id = None
            langfuse_tracer = None
            langfuse_trace_id = state.get("langfuse_trace_id") or state.get("trace_id")
            if langfuse_trace_id:
                try:
                    from backend.monitoring.langfuse_tracer import get_tracer
                    langfuse_tracer = get_tracer()
                    langfuse_span_id = langfuse_tracer.start_span(
                        langfuse_trace_id, span_name,
                        input_data={"input_count": len(state.get("retrieved_docs", []))},
                        metadata={"strategy": strategy, "mode": state.get("rag_mode", "standard")},
                    )
                except Exception:
                    langfuse_tracer = None
            with observe_span(span_name, **{
                "rag.mode": state.get("rag_mode", "standard"),
                "rag.strategy": strategy,
                "rag.backend": state.get("retrieval_backend", "retrieval-pipeline"),
            }):
                try:
                    with measure_stage(span_name, strategy):
                        result = await node(state)
                except Exception as exc:
                    if langfuse_tracer is not None and langfuse_span_id:
                        langfuse_tracer.end_span(
                            langfuse_trace_id, langfuse_span_id,
                            metadata={"error_type": type(exc).__name__}, level="ERROR",
                            status_message=str(exc)[:500],
                        )
                    raise
                set_span_attributes(**{
                    "rag.input.count": len(state.get("retrieved_docs", [])),
                    "rag.output.count": len(result.get("retrieved_docs", result.get("reranked_docs", []))),
                    "rag.cache.hit": bool(result.get("cache_hit") or result.get("semantic_cache_hit")),
                    "rag.node": node_name,
                })
                if langfuse_tracer is not None and langfuse_span_id:
                    langfuse_tracer.end_span(
                        langfuse_trace_id, langfuse_span_id,
                        output_data={"output_count": len(result.get("retrieved_docs", result.get("reranked_docs", [])))},
                        metadata={"cache_hit": bool(result.get("cache_hit") or result.get("semantic_cache_hit"))},
                    )
                return result
        return wrapped

    bound_rewrite = instrument("rewrite", "query.rewrite", partial(rewrite_node, components=runtime_components))
    bound_semantic_lookup = instrument("semantic_cache", "cache.semantic_lookup", partial(semantic_cache_lookup_node, components=runtime_components))
    bound_retrieve = instrument("retrieve", "retrieval.chunk_level", partial(retrieve_node, components=runtime_components))
    bound_rerank = instrument("rerank", "rerank", partial(rerank_node, components=runtime_components))
    bound_generate = instrument("generate", "llm.generate", partial(generate_node, components=runtime_components))
    bound_log = instrument("log", "answer.postprocess", partial(log_node, components=runtime_components))

    workflow.add_node("rewrite", bound_rewrite)
    workflow.add_node("semantic_cache", bound_semantic_lookup)
    workflow.add_node("retrieve", bound_retrieve)
    workflow.add_node("rerank", bound_rerank)
    workflow.add_node("generate", bound_generate)
    workflow.add_node("log", bound_log)

    use_router = (
        pipeline_config is not None
        and hasattr(pipeline_config, 'router')
        and pipeline_config.router.enabled
    )

    if use_router:
        bound_router = instrument("router", "query.classify", partial(router_node, pipeline_config=pipeline_config))
        workflow.add_node("router", bound_router)

        workflow.set_entry_point("rewrite")
        workflow.add_edge("rewrite", "semantic_cache")
        workflow.add_conditional_edges(
            "semantic_cache",
            lambda state: "hit" if state.get("semantic_cache_hit") else "miss",
            {"hit": "log", "miss": "router"},
        )
        workflow.add_edge("router", "retrieve")
        workflow.add_edge("retrieve", "rerank")
        workflow.add_edge("rerank", "generate")
        workflow.add_edge("generate", "log")
        workflow.add_edge("log", END)
    else:
        workflow.set_entry_point("rewrite")
        workflow.add_edge("rewrite", "semantic_cache")
        workflow.add_conditional_edges(
            "semantic_cache",
            lambda state: "hit" if state.get("semantic_cache_hit") else "miss",
            {"hit": "log", "miss": "retrieve"},
        )
        workflow.add_edge("retrieve", "rerank")
        workflow.add_edge("rerank", "generate")
        workflow.add_edge("generate", "log")
        workflow.add_edge("log", END)

    return workflow.compile()


# ---------------------------------------------------------------------------
# 路由器节点
# ---------------------------------------------------------------------------

async def router_node(state: RAGState, *, pipeline_config) -> dict:
    """节点 1.5：查询路由器 —— 分析意图 → 选择策略。

    产出 strategy_plan dict 写入 state，下游节点按 plan 执行。
    """
    query = state.get("search_query", state.get("question", ""))
    intent = analyze_query_intent(query)
    requested_strategy = state.get("strategy", "auto")
    if requested_strategy not in {"auto", "dense", "sparse", "hybrid"}:
        raise ValueError(f"未知的检索策略: {requested_strategy}")

    if requested_strategy == "auto":
        if intent.get("confidence", 0) >= pipeline_config.router.confidence_threshold:
            retrieval_strategy = "dense"
        else:
            retrieval_strategy = pipeline_config.router.default_strategies["retrieval"]
    else:
        retrieval_strategy = requested_strategy

    plan: dict[str, Any] = {
        "retrieval": retrieval_strategy,
        "retrieval_top_k": pipeline_config.retrieval.initial_top_k,
        "top_k": pipeline_config.reranker.top_k,
        "parent_child": pipeline_config.retrieval.parent_child_enabled,
        "confidence": intent.get("confidence", 0.0),
    }

    return {"strategy_plan": plan}


# ---------------------------------------------------------------------------
# 监控指标记录（流式和非流式路径共享）
# ---------------------------------------------------------------------------

def _finalize_langfuse_trace(state: dict[str, Any], trace_id: str | None) -> None:
    """Finalize the optional Langfuse provider trace for both response paths."""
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

    async def run_node(node_name: str, span_name: str, node, *args, **kwargs):
        langfuse_tracer = None
        langfuse_span_id = None
        langfuse_trace_id = state.get("langfuse_trace_id") or state.get("trace_id")
        if langfuse_trace_id:
            try:
                from backend.monitoring.langfuse_tracer import get_tracer
                langfuse_tracer = get_tracer()
                langfuse_span_id = langfuse_tracer.start_span(langfuse_trace_id, span_name)
            except Exception:
                langfuse_tracer = None
        try:
            with observe_span(span_name, **{"rag.node": node_name, "rag.strategy": state.get("strategy", "default")}):
                with measure_stage(span_name, state.get("strategy", "default")):
                    result = await node(*args, **kwargs)
        except Exception as exc:
            if langfuse_tracer is not None and langfuse_span_id:
                langfuse_tracer.end_span(langfuse_trace_id, langfuse_span_id, level="ERROR", status_message=str(exc)[:500])
            raise
        if langfuse_tracer is not None and langfuse_span_id:
            langfuse_tracer.end_span(langfuse_trace_id, langfuse_span_id)
        return result

    # rewrite
    rewrite_result = await run_node("rewrite", "query.rewrite", rewrite_node, state, components=components)
    state.update(rewrite_result)

    semantic_result = await run_node("semantic_cache", "cache.semantic_lookup", semantic_cache_lookup_node, state, components=components)
    state.update(semantic_result)
    if state.get("semantic_cache_hit"):
        answer_text = state.get("answer", "")
        if answer_text:
            yield f"data: {answer_text}\n\n"
        trace_data = {
            "claims": state.get("claims", []),
            "citations": state.get("citations", []),
            "answer_mode": state.get("answer_mode", "abstain"),
        }
        yield f"data: [TRACE]{json.dumps(trace_data, ensure_ascii=False)}\n\n"
        yield f"data: [SOURCES]{json.dumps(state.get('sources', []), ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"
        await log_node(state, components=components)
        return

    pipeline_config = components.get("pipeline_config")
    if pipeline_config is not None and pipeline_config.router.enabled:
        router_result = await run_node("router", "query.classify", router_node, state, pipeline_config=pipeline_config)
        state.update(router_result)

    # retrieve
    retrieve_result = await run_node("retrieve", "retrieval.chunk_level", retrieve_node, state, components=components)
    state.update(retrieve_result)

    # rerank（含置信度检查）
    rerank_result = await run_node("rerank", "rerank", rerank_node, state, components=components)
    state.update(rerank_result)

    # 置信度过低：直接返回追问消息，不调用 LLM
    if state.get("needs_followup"):
        followup = state.get("followup_message", "")
        yield f"data: {followup}\n\n"
        yield f"data: [TRACE]{json.dumps({'claims': [], 'citations': [], 'answer_mode': 'abstain'}, ensure_ascii=False)}\n\n"
        yield f"data: [SOURCES][]\n\n"
        yield "data: [DONE]\n\n"
        # 记录日志
        state.update({
            "answer": followup,
            "sources": [],
            "claims": [],
            "citations": [],
            "answer_mode": "abstain",
            "model": "system",
            "token_usage": {"prompt": 0, "completion": 0, "total": 0},
            "generation_ms": 0,
        })
        await log_node(state, components=components)
        return

    cache, namespace, _ = _cache_context(state, components)
    cached_answer = cache.get(_answer_cache_key(state, components)) if cache is not None else None
    if cached_answer is not None:
        full_answer = cached_answer.get("answer", "")
        sources_data = cached_answer.get("sources", [])
        if full_answer:
            yield f"data: {full_answer}\n\n"
        trace_data = {"claims": cached_answer.get("claims", []),
                      "citations": cached_answer.get("citations", []),
                      "answer_mode": cached_answer.get("answer_mode", "abstain")}
        yield f"data: [TRACE]{json.dumps(trace_data, ensure_ascii=False)}\n\n"
        yield f"data: [SOURCES]{json.dumps(sources_data, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"
        state.update({
            **cached_answer,
            "generation_ms": 0,
            "cache_hit": True,
        })
        await log_node(state, components=components)
        return

    # generate（流式）
    generated = await run_node("generate", "llm.generate", generate_node, state, components=components)
    state.update(generated)
    answer_text = generated.get("answer", "")
    for offset in range(0, len(answer_text), 32):
        yield f"data: {answer_text[offset:offset + 32]}\n\n"
    trace_data = {"claims": generated.get("claims", []),
                  "citations": generated.get("citations", []),
                  "answer_mode": generated.get("answer_mode", "abstain")}
    yield f"data: [TRACE]{json.dumps(trace_data, ensure_ascii=False)}\n\n"
    yield f"data: [SOURCES]{json.dumps(generated.get('sources', []), ensure_ascii=False)}\n\n"
    yield "data: [DONE]\n\n"
    await log_node(state, components=components)
    _finalize_langfuse_trace(state, initial_state.get("trace_id"))
    return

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

    # 日志记录 + Langfuse 收尾（不阻塞流式输出）
    await log_node(state, components=components)
    _finalize_langfuse_trace(state, initial_state.get("trace_id"))

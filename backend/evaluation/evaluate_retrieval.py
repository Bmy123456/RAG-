"""
离线检索评估：Precision@K, Recall@K, MRR, MAP。

输入数据格式：
[
    {
        "query": "什么是RAG？",
        "relevant_doc_ids": ["chunk_id_1", "chunk_id_2"],
        "kb_id": 1
    }
]
"""

from __future__ import annotations

import json
from pathlib import Path

from evaluation.metrics.retrieval import (
    hit_rate_at_k as _hit_rate_at_k,
    ndcg_at_k as _ndcg_at_k,
    precision_at_k as _precision_at_k,
    recall_at_k as _recall_at_k,
    mrr as _mrr,
)


def hit_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Legacy alias for the unified Hit Rate implementation."""
    return _hit_rate_at_k(retrieved, relevant, k)


def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Legacy alias for the unified Precision@K implementation."""
    return _precision_at_k(retrieved, relevant, k)


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Legacy alias for the unified Recall@K implementation."""
    return _recall_at_k(retrieved, relevant, k)


def mrr(retrieved: list[str], relevant: set[str]) -> float:
    """Legacy alias for the unified MRR implementation."""
    return _mrr(retrieved, relevant)


def average_precision(retrieved: list[str], relevant: set[str]) -> float:
    """AP (Average Precision)：相关文档排名的平均精度。"""
    if not relevant:
        return 0.0
    hits = 0
    sum_precision = 0.0
    for i, doc_id in enumerate(retrieved):
        if doc_id in relevant:
            hits += 1
            sum_precision += hits / (i + 1)
    return sum_precision / len(relevant)


def ndcg_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Legacy alias for the unified nDCG@K implementation."""
    return _ndcg_at_k(retrieved, relevant, k)


def evaluate_retrieval(test_data: list[dict], db=None, security_context=None) -> dict:
    """执行检索评估。

    参数:
        test_data: [{"query": "...", "relevant_doc_ids": [...], "kb_id": 1}]
        db:        数据库会话（可选，用于同步调用检索）

    返回:
        {"hit@5": 0.9, "precision@5": 0.8, "recall@5": 0.6, "mrr": 0.75, "map": 0.7, "num_queries": 10}
    """
    k_values = [1, 3, 5, 10]
    results = {
        "num_queries": len(test_data),
        "queries": [],
    }

    # 初始化指标
    for k in k_values:
        results[f"hit@{k}"] = 0.0
        results[f"precision@{k}"] = 0.0
        results[f"recall@{k}"] = 0.0
        results[f"ndcg@{k}"] = 0.0
    results["mrr"] = 0.0
    results["map"] = 0.0

    retrieval_runner = None
    try:
        for item in test_data:
            query = item["query"]
            relevant = set(item.get("relevant_doc_ids", []))
            retrieved = item.get("retrieved_doc_ids", [])

            # Reuse expensive embedding/vector clients and one event loop per evaluation run.
            if not retrieved and db:
                if retrieval_runner is None:
                    retrieval_runner = _RetrievalRunner()
                kb_id = item.get("kb_id")
                item_context = security_context.get(kb_id) if isinstance(security_context, dict) else security_context
                retrieved = retrieval_runner.run(
                    query, kb_id, item_context, item.get("strategy", "hybrid"),
                )

            query_result = {"query": query, "num_relevant": len(relevant)}

            for k in k_values:
                h = hit_at_k(retrieved, relevant, k)
                p = precision_at_k(retrieved, relevant, k)
                r = recall_at_k(retrieved, relevant, k)
                ndcg = ndcg_at_k(retrieved, relevant, k)
                results[f"hit@{k}"] += h
                results[f"precision@{k}"] += p
                results[f"recall@{k}"] += r
                results[f"ndcg@{k}"] += ndcg
                query_result[f"hit@{k}"] = round(h, 4)
                query_result[f"precision@{k}"] = round(p, 4)
                query_result[f"recall@{k}"] = round(r, 4)
                query_result[f"ndcg@{k}"] = round(ndcg, 4)

            query_result["mrr"] = round(mrr(retrieved, relevant), 4)
            query_result["ap"] = round(average_precision(retrieved, relevant), 4)
            results["mrr"] += query_result["mrr"]
            results["map"] += query_result["ap"]

            results["queries"].append(query_result)
    finally:
        if retrieval_runner is not None:
            retrieval_runner.close()

    # 取平均
    n = max(1, len(test_data))
    for k in k_values:
        results[f"hit@{k}"] = round(results[f"hit@{k}"] / n, 4)
        results[f"precision@{k}"] = round(results[f"precision@{k}"] / n, 4)
        results[f"recall@{k}"] = round(results[f"recall@{k}"] / n, 4)
        results[f"ndcg@{k}"] = round(results[f"ndcg@{k}"] / n, 4)
    results["mrr"] = round(results["mrr"] / n, 4)
    results["map"] = round(results["map"] / n, 4)

    return results


class _RetrievalRunner:
    def __init__(self):
        from backend.config.settings import (
            EMBEDDING_CONFIG, EMBEDDING_CACHE_CONFIG,
            VECTOR_STORE_CONFIG, RETRIEVAL_CONFIG,
        )
        from backend.core.embedding import EmbeddingService
        from backend.core.vector_store import create_vector_store
        from backend.core.retrieval import HybridRetriever
        import asyncio

        self._loop = asyncio.new_event_loop()
        emb_service = EmbeddingService(
            provider=EMBEDDING_CONFIG["provider"],
            config=EMBEDDING_CONFIG,
            cache_config=EMBEDDING_CACHE_CONFIG,
        )
        vs = create_vector_store(VECTOR_STORE_CONFIG["provider"], VECTOR_STORE_CONFIG)
        self._retriever = HybridRetriever(vs, emb_service, RETRIEVAL_CONFIG)

    def run(self, query: str, kb_id: int | None, security_context, strategy: str) -> list[str]:
        from backend.core.vector_store import SearchFilter
        search_filter = SearchFilter.from_security_context(security_context, kb_id=kb_id)
        results = self._loop.run_until_complete(
            self._retriever.retrieve(query, search_filter, top_k=20, strategy=strategy)
        )
        return [r.chunk_id for r in results]

    def close(self) -> None:
        self._loop.close()


def _run_retrieval(query: str, kb_id: int | None = None, security_context=None, strategy: str = "hybrid") -> list[str]:
    """Compatibility wrapper for one-off retrieval evaluation."""
    runner = None
    try:
        runner = _RetrievalRunner()
        return runner.run(query, kb_id, security_context, strategy)
    except Exception:
        return []
    finally:
        if runner is not None:
            runner.close()

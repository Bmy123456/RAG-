"""Legacy evaluation compatibility helpers.

Canonical deterministic metrics live under the top-level ``evaluation``
package. These helpers remain for older API payloads and are not used by the
new CI runner.
"""
from __future__ import annotations

"""
评估器 — 检索指标计算 + 评估器对齐。

一、检索指标（无需 LLM，精确计算）：
  - Precision@K: top-K 中相关文档占比
  - Recall@K:    相关文档中被 top-K 捕获的比例
  - MRR:         第一个相关文档排名的倒数均值
  - Hit Rate:    至少命中一个相关文档的比例

二、评估器对齐：
  - 用黄金测试集的人工评分校准 LLM 评分
  - 计算 Pearson/Spearman 相关系数

生成指标（faithfulness, context_recall, answer_relevancy）使用
backend/evaluation/ragas_evaluator.py 的官方 RAGAS 库实现。
"""

import statistics
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# 数据类
# ---------------------------------------------------------------------------

@dataclass
class RetrievalMetrics:
    """检索评估指标。"""
    precision_at_k: dict[int, float] = field(default_factory=dict)  # {1: 0.8, 3: 0.6, 5: 0.5}
    recall_at_k: dict[int, float] = field(default_factory=dict)
    mrr: float = 0.0
    hit_rate: float = 0.0


# ---------------------------------------------------------------------------
# 检索指标计算（精确，无需 LLM）
# ---------------------------------------------------------------------------

def compute_retrieval_metrics(
    golden_contexts: list[str],
    retrieved_contexts: list[str],
    k_values: list[int] | None = None,
) -> RetrievalMetrics:
    """计算检索指标。

    参数:
        golden_contexts:    Ground Truth 相关文档片段列表
        retrieved_contexts: RAG 实际检索到的文档片段列表
        k_values:           计算 Precision/Recall 的 K 值列表

    返回:
        RetrievalMetrics
    """
    if k_values is None:
        k_values = [1, 3, 5, 10]

    def is_relevant(retrieved: str, golden_list: list[str]) -> bool:
        retrieved_lower = retrieved.lower().strip()
        for g in golden_list:
            g_lower = g.lower().strip()
            if g_lower in retrieved_lower or retrieved_lower in g_lower:
                return True
            g_words = set(g_lower.split())
            r_words = set(retrieved_lower.split())
            if g_words and r_words:
                overlap = len(g_words & r_words) / min(len(g_words), len(r_words))
                if overlap >= 0.5:
                    return True
        return False

    relevance = [is_relevant(r, golden_contexts) for r in retrieved_contexts]

    precision_at_k = {}
    for k in k_values:
        if k <= len(retrieved_contexts):
            precision_at_k[k] = sum(relevance[:k]) / k
        else:
            precision_at_k[k] = 0.0

    num_golden = len(golden_contexts) if golden_contexts else 1
    recall_at_k = {}
    for k in k_values:
        if k <= len(retrieved_contexts):
            recall_at_k[k] = min(1.0, sum(relevance[:k]) / num_golden)
        else:
            recall_at_k[k] = 0.0

    mrr = 0.0
    for i, rel in enumerate(relevance):
        if rel:
            mrr = 1.0 / (i + 1)
            break

    hit_rate = 1.0 if any(relevance) else 0.0

    return RetrievalMetrics(
        precision_at_k=precision_at_k,
        recall_at_k=recall_at_k,
        mrr=mrr,
        hit_rate=hit_rate,
    )


# ---------------------------------------------------------------------------
# 评估器对齐
# ---------------------------------------------------------------------------

def compute_correlation(x: list[float], y: list[float]) -> float:
    """计算 Pearson 相关系数。"""
    if len(x) < 2 or len(y) < 2:
        return 0.0

    n = len(x)
    mean_x = sum(x) / n
    mean_y = sum(y) / n

    cov = sum((x[i] - mean_x) * (y[i] - mean_y) for i in range(n))
    std_x = (sum((xi - mean_x) ** 2 for xi in x) / n) ** 0.5
    std_y = (sum((yi - mean_y) ** 2 for yi in y) / n) ** 0.5

    if std_x == 0 or std_y == 0:
        return 0.0

    return cov / (n * std_x * std_y)


def compute_spearman(x: list[float], y: list[float]) -> float:
    """计算 Spearman 秩相关系数。"""
    if len(x) < 2:
        return 0.0

    def rank(arr):
        sorted_indices = sorted(range(len(arr)), key=lambda i: arr[i])
        ranks = [0] * len(arr)
        for rank_val, idx in enumerate(sorted_indices, 1):
            ranks[idx] = rank_val
        return ranks

    rank_x = rank(x)
    rank_y = rank(y)

    return compute_correlation([float(r) for r in rank_x], [float(r) for r in rank_y])

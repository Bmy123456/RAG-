"""Legacy RAGAS compatibility adapter.

The unified evaluator uses the versioned Judge interface in
``evaluation.judges``. Existing API and task code may continue importing this
module during the migration window.
"""
from __future__ import annotations

"""
官方 RAGAs 库封装 — 使用 ragas 0.4.3 进行 LLM-as-judge 评估。

使用新式 API（metrics.collections）避免 langchain 兼容层问题。
"""

import sys
import types
from typing import Any

# ---------------------------------------------------------------------------
# Monkey-patch: ragas 0.4.3 导入 langchain_community.chat_models.vertexai，
# 但 langchain-community 0.4.x 已移除该模块。注入空模块避免 ImportError。
# ---------------------------------------------------------------------------
if "langchain_community.chat_models.vertexai" not in sys.modules:
    _shim = types.ModuleType("langchain_community.chat_models.vertexai")
    _shim.ChatVertexAI = None  # type: ignore[attr-defined]
    sys.modules["langchain_community.chat_models.vertexai"] = _shim


def evaluate_with_ragas(
    test_data: list[dict],
    llm_config: dict | None = None,
    batch_size: int = 10,
) -> dict:
    """使用官方 RAGAs 库评估生成质量。

    参数:
        test_data: [{"question", "context", "answer", "reference"}]
        llm_config: LLM 配置（用于 judge 模型）
        batch_size: 批处理大小

    返回:
        {
            "num_samples": 10,
            "evaluated": 10,
            "errors": 0,
            "avg_faithfulness": 0.75,
            "avg_answer_relevance": 0.80,
            "avg_context_recall": 0.70,
            "avg_context_precision": 0.68,
            "samples": [...]
        }
    """
    from openai import OpenAI
    from ragas.llms import llm_factory
    from ragas.dataset_schema import EvaluationDataset, SingleTurnSample
    from ragas.metrics import Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall

    cfg = llm_config or {}
    api_key = cfg.get("api_key", "")
    base_url = cfg.get("base_url", "https://api.deepseek.com/v1")
    model = cfg.get("model", "deepseek-chat")

    # 构建 OpenAI 客户端（兼容 mimo/deepseek 等 OpenAI 兼容 API）
    client = OpenAI(api_key=api_key, base_url=base_url)
    llm = llm_factory(model, client=client)

    # 构建 Embeddings（使用 .env 配置的 bge-m3 模型）
    from ragas.embeddings import embedding_factory
    from backend.config.settings import EMBEDDING_CONFIG

    emb_cfg = EMBEDDING_CONFIG
    emb_model: str = str(emb_cfg.get("model") or "BAAI/bge-m3")
    emb_api_key: str = str(emb_cfg.get("api_key") or api_key)
    emb_base_url: str = str(emb_cfg.get("base_url") or base_url)

    # 使用 openai provider + SiliconFlow 兼容 API
    emb_client = OpenAI(api_key=emb_api_key, base_url=emb_base_url)
    embeddings = embedding_factory(
        provider="openai",
        model=emb_model,
        client=emb_client,
        interface="modern",
    )

    # 实例化指标（使用 ragas.metrics 基础版本，兼容 evaluate）
    metrics = [
        Faithfulness(llm=llm),
        AnswerRelevancy(llm=llm, embeddings=embeddings),
        ContextPrecision(llm=llm),
        ContextRecall(llm=llm),
    ]

    # 构建 RAGAs 数据集
    samples = []
    for item in test_data:
        # 兼容 context（字符串）和 contexts（列表）两种格式
        contexts_raw = item.get("contexts", item.get("context", ""))
        if isinstance(contexts_raw, list):
            context_list = [str(ctx).strip() for ctx in contexts_raw if str(ctx).strip()]
        else:
            context_list = [ctx.strip() for ctx in str(contexts_raw).split("\n\n") if ctx.strip()]
        if not context_list:
            context_list = [str(contexts_raw)]

        samples.append(SingleTurnSample(
            user_input=item.get("question", ""),
            retrieved_contexts=context_list,
            response=item.get("answer", ""),
            reference=item.get("reference", ""),
        ))

    dataset = EvaluationDataset(samples=samples)

    # 运行评估
    total = len(samples)
    print(f"    RAGAs 评估开始: {total} 条样本, 模型={model}")

    try:
        from ragas import evaluate as ragas_evaluate
        from ragas.dataset_schema import EvaluationResult

        raw_result = ragas_evaluate(
            dataset=dataset,
            metrics=metrics,
            raise_exceptions=False,
            show_progress=True,
            return_executor=False,
        )

        # 兼容：若返回 Executor 则同步执行获取结果
        if isinstance(raw_result, EvaluationResult):
            result = raw_result
        else:
            result = raw_result.run()  # type: ignore[union-attr]
    except Exception as e:
        print(f"    RAGAs 评估异常: {type(e).__name__}: {e}")
        return {
            "num_samples": total,
            "evaluated": 0,
            "errors": total,
            "avg_faithfulness": 0.0,
            "avg_answer_relevance": 0.0,
            "avg_context_recall": 0.0,
            "avg_context_precision": 0.0,
            "samples": [{"error": str(e)} for _ in range(total)],
        }

    # 提取结果
    df = result.to_pandas()
    samples_result = []
    for _, row in df.iterrows():
        sample = {
            "faithfulness": float(row.get("faithfulness", 0.0) or 0.0),
            "answer_relevance": float(row.get("answer_relevancy", 0.0) or 0.0),
            "context_recall": float(row.get("context_recall", 0.0) or 0.0),
            "context_precision": float(row.get("context_precision", 0.0) or 0.0),
        }
        samples_result.append(sample)

    # 计算平均值
    evaluated = len([s for s in samples_result if "error" not in s])
    n = max(1, evaluated)
    avg = {
        "avg_faithfulness": sum(s["faithfulness"] for s in samples_result) / n,
        "avg_answer_relevance": sum(s["answer_relevance"] for s in samples_result) / n,
        "avg_context_recall": sum(s["context_recall"] for s in samples_result) / n,
        "avg_context_precision": sum(s["context_precision"] for s in samples_result) / n,
    }

    print(f"    RAGAs 评估完成: {evaluated}/{total} 条有效")
    print(f"      faithfulness={avg['avg_faithfulness']:.4f}")
    print(f"      answer_relevance={avg['avg_answer_relevance']:.4f}")
    print(f"      context_recall={avg['avg_context_recall']:.4f}")
    print(f"      context_precision={avg['avg_context_precision']:.4f}")

    return {
        "num_samples": total,
        "evaluated": evaluated,
        "errors": total - evaluated,
        **avg,
        "samples": samples_result,
    }

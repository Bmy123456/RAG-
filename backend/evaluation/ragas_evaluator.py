"""
官方 RAGAs 库封装 — 使用 ragas 0.4.3 进行 LLM-as-judge 评估。

使用新式 API（metrics.collections）避免 langchain 兼容层问题。
"""

from __future__ import annotations

from typing import Any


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
    from ragas.metrics.collections import Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall

    cfg = llm_config or {}
    api_key = cfg.get("api_key", "")
    base_url = cfg.get("base_url", "https://api.deepseek.com/v1")
    model = cfg.get("model", "deepseek-chat")

    # 构建 OpenAI 客户端（兼容 mimo/deepseek 等 OpenAI 兼容 API）
    client = OpenAI(api_key=api_key, base_url=base_url)
    llm = llm_factory(model, client=client)

    # 实例化新式指标（已绑定 llm，不走旧的 langchain 路径）
    metrics = [
        Faithfulness(llm=llm),
        AnswerRelevancy(llm=llm),
        ContextPrecision(llm=llm),
        ContextRecall(llm=llm),
    ]

    # 构建 RAGAs 数据集
    samples = []
    for item in test_data:
        context = item.get("context", "")
        # RAGAs 要求 retrieved_contexts 为列表
        context_list = [ctx.strip() for ctx in context.split("\n\n") if ctx.strip()]
        if not context_list:
            context_list = [context]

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
        # 使用 aevaluate（异步）避免 langchain 同步包装层
        import asyncio
        from ragas import evaluate as ragas_evaluate

        result = ragas_evaluate(
            dataset=dataset,
            metrics=metrics,
            raise_exceptions=False,
            show_progress=True,
        )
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

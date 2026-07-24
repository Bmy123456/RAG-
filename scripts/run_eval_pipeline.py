"""
离线评估流水线 — CI/CD 集成

流程：
  1. 加载黄金测试集 (golden_test_set.jsonl)
  2. 批量运行 RAG Pipeline（检索 + 重排序 + 生成）
  3. RAGAS 评估（faithfulness, context_recall, answer_relevancy, context_precision）
  4. 门禁检查：指标未达标返回非零退出码
  5. 结果写入 CSV（可选 MLflow）

用法：
  python scripts/run_eval_pipeline.py                          # 运行评估
  python scripts/run_eval_pipeline.py --gate                   # 门禁模式（失败返回 exit 1）
  python scripts/run_eval_pipeline.py --max-samples 10         # 仅评估前 10 条
  python scripts/run_eval_pipeline.py --output results.csv     # 指定输出文件
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


# ---------------------------------------------------------------------------
# 门禁阈值（严格标准）
# ---------------------------------------------------------------------------

@dataclass
class GateThresholds:
    """评估门禁阈值。未达标则阻断合并。"""
    faithfulness: float = 0.75       # 忠实度：回答必须基于上下文
    context_recall: float = 0.60     # 上下文召回率：关键信息不能遗漏
    answer_relevancy: float = 0.70   # 答案相关性：回答必须切题
    context_precision: float = 0.60  # 上下文精确率：检索结果不能噪声过多

    def check(self, metrics: dict) -> list[str]:
        """检查指标是否达标，返回失败原因列表。"""
        failures = []
        # 兼容 avg_xxx 和 xxx 两种 key 格式
        for name, threshold in [
            ("faithfulness", self.faithfulness),
            ("context_recall", self.context_recall),
            ("answer_relevancy", self.answer_relevancy),
            ("context_precision", self.context_precision),
        ]:
            value = metrics.get(name) or metrics.get(f"avg_{name}", 0.0)
            if value < threshold:
                failures.append(f"{name}: {value:.4f} < {threshold:.4f}")
        return failures


# ---------------------------------------------------------------------------
# 测试用例加载
# ---------------------------------------------------------------------------

@dataclass
class GoldenTestCase:
    """黄金测试用例。"""
    id: str
    question: str
    ground_truth_contexts: list[str]
    golden_answer: str
    source_file: str = ""
    category: str = ""
    edge_case_type: str | None = None


def load_golden_test_set(path: str | Path) -> list[GoldenTestCase]:
    """加载黄金测试集 JSONL 文件。"""
    cases = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            cases.append(GoldenTestCase(
                id=data.get("id", ""),
                question=data.get("question", ""),
                ground_truth_contexts=data.get("ground_truth_contexts", []),
                golden_answer=data.get("golden_answer", ""),
                source_file=data.get("source_file", ""),
                category=data.get("category", ""),
                edge_case_type=data.get("edge_case_type"),
            ))
    return cases


# ---------------------------------------------------------------------------
# RAG Pipeline 执行
# ---------------------------------------------------------------------------

@dataclass
class RAGResult:
    """RAG Pipeline 单条执行结果。"""
    question: str
    answer: str
    contexts: list[str]
    sources: list[dict]
    retrieval_ms: int = 0
    rerank_ms: int = 0
    generation_ms: int = 0
    error: str | None = None


async def run_rag_pipeline(
    question: str,
    kb_id: int,
    components: dict,
) -> RAGResult:
    """运行单条 RAG Pipeline（跳过会话管理和日志节点）。"""
    from backend.core.rag_graph import retrieve_node, rerank_node, generate_node
    from backend.config.settings import RETRIEVAL_CONFIG

    state = {
        "question": question,
        "session_id": None,
        "kb_id": kb_id,
        "user_id": 1,
        "strategy": "hybrid",
        "top_k": RETRIEVAL_CONFIG.get("final_top_k", 3),
        "stream": False,
        "search_query": question,  # 跳过 rewrite，直接用原始问题
        "rewritten": False,
        "history": [],
    }

    try:
        # retrieve（类型转换：dict → RAGState）
        from backend.core.rag_graph import RAGState as _RS
        retrieve_result = await retrieve_node(state, components=components)  # type: ignore[arg-type]
        state.update(retrieve_result)

        # rerank（含置信度检查）
        rerank_result = await rerank_node(state, components=components)  # type: ignore[arg-type]
        state.update(rerank_result)

        # generate
        generate_result = await generate_node(state, components=components)  # type: ignore[arg-type]
        state.update(generate_result)

        # 提取 contexts
        contexts = []
        for doc in state.get("reranked_docs", []):
            content = getattr(doc, "content", "") or getattr(doc, "text", "")
            if content:
                contexts.append(content)

        return RAGResult(
            question=question,
            answer=state.get("answer", ""),
            contexts=contexts,
            sources=state.get("sources", []),
            retrieval_ms=state.get("retrieval_ms", 0),
            rerank_ms=state.get("rerank_ms", 0),
            generation_ms=state.get("generation_ms", 0),
        )
    except Exception as e:
        return RAGResult(
            question=question,
            answer="",
            contexts=[],
            sources=[],
            error=str(e),
        )


# ---------------------------------------------------------------------------
# 评估执行
# ---------------------------------------------------------------------------

@dataclass
class EvalRecord:
    """单条评估记录。"""
    id: str
    question: str
    golden_answer: str
    rag_answer: str
    category: str
    edge_case_type: str | None
    # 检索指标
    precision_at_1: float = 0.0
    precision_at_3: float = 0.0
    precision_at_5: float = 0.0
    recall_at_1: float = 0.0
    recall_at_3: float = 0.0
    recall_at_5: float = 0.0
    mrr: float = 0.0
    hit_rate: float = 0.0
    # 生成指标
    faithfulness: float = 0.0
    context_recall: float = 0.0
    answer_relevancy: float = 0.0
    context_precision: float = 0.0
    # 性能
    retrieval_ms: int = 0
    rerank_ms: int = 0
    generation_ms: int = 0
    error: str | None = None


async def run_evaluation(
    test_cases: list[GoldenTestCase],
    kb_id: int,
    components: dict,
    llm_config: dict,
    batch_size: int = 5,
    skip_ragas: bool = False,
) -> tuple[list[EvalRecord], dict]:
    """批量运行 RAG + 检索指标 + 生成指标。

    返回:
        (records, summary_metrics)
    """
    from backend.evaluation.evaluator import compute_retrieval_metrics

    records: list[EvalRecord] = []
    gen_eval_input: list[dict] = []

    # Step 1: 批量运行 RAG Pipeline + 检索指标
    print(f"[1/3] 运行 RAG Pipeline ({len(test_cases)} 条)...")
    for i, case in enumerate(test_cases):
        result = await run_rag_pipeline(case.question, kb_id, components)

        # 计算检索指标
        retrieval_metrics = compute_retrieval_metrics(
            golden_contexts=case.ground_truth_contexts,
            retrieved_contexts=result.contexts,
        )

        record = EvalRecord(
            id=case.id,
            question=case.question,
            golden_answer=case.golden_answer,
            rag_answer=result.answer,
            category=case.category,
            edge_case_type=case.edge_case_type,
            # 检索指标
            precision_at_1=retrieval_metrics.precision_at_k.get(1, 0.0),
            precision_at_3=retrieval_metrics.precision_at_k.get(3, 0.0),
            precision_at_5=retrieval_metrics.precision_at_k.get(5, 0.0),
            recall_at_1=retrieval_metrics.recall_at_k.get(1, 0.0),
            recall_at_3=retrieval_metrics.recall_at_k.get(3, 0.0),
            recall_at_5=retrieval_metrics.recall_at_k.get(5, 0.0),
            mrr=retrieval_metrics.mrr,
            hit_rate=retrieval_metrics.hit_rate,
            # 性能
            retrieval_ms=result.retrieval_ms,
            rerank_ms=result.rerank_ms,
            generation_ms=result.generation_ms,
            error=result.error,
        )
        records.append(record)

        # 准备生成指标输入
        gen_eval_input.append({
            "question": case.question,
            "answer": result.answer or "无法回答",
            "contexts": result.contexts,
            "reference": case.golden_answer,
        })

        if (i + 1) % 10 == 0 or i == len(test_cases) - 1:
            print(f"  RAG Pipeline: {i+1}/{len(test_cases)}")

    # Step 2: 生成指标评估（官方 RAGAS 库）
    gen_metrics_list = []

    if skip_ragas:
        print(f"\n[2/3] 生成指标评估已跳过")
    else:
        print(f"\n[2/3] 生成指标评估...")
        try:
            from backend.evaluation.ragas_evaluator import evaluate_with_ragas
            ragas_result = evaluate_with_ragas(
                test_data=gen_eval_input,
                llm_config=llm_config,
                batch_size=batch_size,
            )

            # 合并结果到 records
            for i, sample in enumerate(ragas_result.get("samples", [])):
                if i < len(records) and "error" not in sample:
                    records[i].faithfulness = sample.get("faithfulness", 0.0)
                    records[i].context_recall = sample.get("context_recall", 0.0)
                    records[i].answer_relevancy = sample.get("answer_relevancy", 0.0)
                    records[i].context_precision = sample.get("context_precision", 0.0)

            gen_metrics_list = ragas_result.get("samples", [])
            print(f"  RAGAS 评估完成: {ragas_result.get('evaluated', 0)}/{ragas_result.get('num_samples', 0)}")
        except Exception as e:
            print(f"  RAGAS 评估失败: {e}")
            gen_metrics_list = []

    # Step 3: 汇总统计
    print(f"\n[3/3] 汇总统计...")

    n = len(records)
    n_gen = len([m for m in gen_metrics_list if m is not None])

    # 检索指标汇总
    def avg(field_name):
        vals = [getattr(r, field_name) for r in records]
        return sum(vals) / len(vals) if vals else 0.0

    summary = {
        "num_samples": n,
        "evaluated": n,
        "errors": sum(1 for r in records if r.error),
        # 检索指标
        "avg_precision_at_1": avg("precision_at_1"),
        "avg_precision_at_3": avg("precision_at_3"),
        "avg_precision_at_5": avg("precision_at_5"),
        "avg_recall_at_1": avg("recall_at_1"),
        "avg_recall_at_3": avg("recall_at_3"),
        "avg_recall_at_5": avg("recall_at_5"),
        "avg_mrr": avg("mrr"),
        "avg_hit_rate": avg("hit_rate"),
        # 生成指标
        "num_generation_evaluated": n_gen,
        "avg_faithfulness": sum(r.faithfulness for r in records) / max(1, n),
        "avg_context_recall": sum(r.context_recall for r in records) / max(1, n),
        "avg_answer_relevancy": sum(r.answer_relevancy for r in records) / max(1, n),
        "avg_context_precision": sum(r.context_precision for r in records) / max(1, n),
    }

    return records, summary


# ---------------------------------------------------------------------------
# 结果输出
# ---------------------------------------------------------------------------

def save_to_csv(records: list[EvalRecord], output_path: str | Path):
    """保存评估结果到 CSV。"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "id", "question", "golden_answer", "rag_answer",
            "category", "edge_case_type",
            # 检索指标
            "precision@1", "precision@3", "precision@5",
            "recall@1", "recall@3", "recall@5",
            "mrr", "hit_rate",
            # 生成指标
            "faithfulness", "context_recall", "answer_relevancy", "context_precision",
            # 性能
            "retrieval_ms", "rerank_ms", "generation_ms", "error",
        ])
        for r in records:
            writer.writerow([
                r.id, r.question, r.golden_answer, r.rag_answer,
                r.category, r.edge_case_type or "",
                # 检索指标
                f"{r.precision_at_1:.4f}", f"{r.precision_at_3:.4f}", f"{r.precision_at_5:.4f}",
                f"{r.recall_at_1:.4f}", f"{r.recall_at_3:.4f}", f"{r.recall_at_5:.4f}",
                f"{r.mrr:.4f}", f"{r.hit_rate:.4f}",
                # 生成指标
                f"{r.faithfulness:.4f}", f"{r.context_recall:.4f}",
                f"{r.answer_relevancy:.4f}", f"{r.context_precision:.4f}",
                # 性能
                r.retrieval_ms, r.rerank_ms, r.generation_ms, r.error or "",
            ])

    print(f"结果已保存: {output_path}")


def save_summary(summary: dict, output_path: str | Path):
    """保存评估摘要到 JSON。"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"摘要已保存: {output_path}")


def print_summary(summary: dict, gate_failures: list[str]):
    """打印评估摘要。"""
    print(f"\n{'='*60}")
    print(f"评估结果摘要")
    print(f"{'='*60}")
    print(f"  样本数:     {summary.get('num_samples', 0)}")
    print(f"  有效评估:   {summary.get('evaluated', 0)}")
    print(f"  错误数:     {summary.get('errors', 0)}")

    print(f"\n  --- 检索指标 ---")
    print(f"  Precision@1:  {summary.get('avg_precision_at_1', 0):.4f}")
    print(f"  Precision@3:  {summary.get('avg_precision_at_3', 0):.4f}")
    print(f"  Precision@5:  {summary.get('avg_precision_at_5', 0):.4f}")
    print(f"  Recall@1:     {summary.get('avg_recall_at_1', 0):.4f}")
    print(f"  Recall@3:     {summary.get('avg_recall_at_3', 0):.4f}")
    print(f"  Recall@5:     {summary.get('avg_recall_at_5', 0):.4f}")
    print(f"  MRR:          {summary.get('avg_mrr', 0):.4f}")
    print(f"  Hit Rate:     {summary.get('avg_hit_rate', 0):.4f}")

    print(f"\n  --- 生成指标 ---")
    print(f"  Faithfulness:     {summary.get('avg_faithfulness', 0):.4f}")
    print(f"  Context Recall:   {summary.get('avg_context_recall', 0):.4f}")
    print(f"  Answer Relevancy: {summary.get('avg_answer_relevancy', 0):.4f}")
    print(f"  Context Precision:{summary.get('avg_context_precision', 0):.4f}")

    if gate_failures:
        print(f"\n  [GATE FAILED] 以下指标未达标:")
        for f in gate_failures:
            print(f"    - {f}")
    else:
        print(f"\n  [GATE PASSED] 所有指标达标")

    print(f"{'='*60}")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

async def main():
    parser = argparse.ArgumentParser(description="RAG 离线评估流水线")
    parser.add_argument("--test-set", default=str(ROOT / "data" / "evaluation" / "golden_test_set.jsonl"),
                        help="黄金测试集路径")
    parser.add_argument("--skip-ragas", action="store_true", help="跳过 RAGAS 评估（仅测试 RAG Pipeline）")
    parser.add_argument("--kb-id", type=int, default=6, help="知识库 ID")
    parser.add_argument("--max-samples", type=int, default=0, help="最大评估样本数 (0=全部)")
    parser.add_argument("--batch-size", type=int, default=5, help="RAGAS 批处理大小")
    parser.add_argument("--output", default=None, help="CSV 输出路径")
    parser.add_argument("--gate", action="store_true", help="门禁模式（失败返回 exit 1）")
    parser.add_argument("--faithfulness", type=float, default=0.70, help="faithfulness 阈值")
    parser.add_argument("--context-recall", type=float, default=0.60, help="context_recall 阈值")
    parser.add_argument("--answer-relevancy", type=float, default=0.70, help="answer_relevancy 阈值")
    parser.add_argument("--context-precision", type=float, default=0.60, help="context_precision 阈值")
    args = parser.parse_args()

    # 加载测试集
    print(f"加载测试集: {args.test_set}")
    test_cases = load_golden_test_set(args.test_set)
    if args.max_samples > 0:
        test_cases = test_cases[:args.max_samples]
    print(f"  加载 {len(test_cases)} 条测试用例")

    # 初始化组件
    print(f"初始化 RAG 组件 (kb_id={args.kb_id})...")
    from backend.config.settings import (
        EMBEDDING_CONFIG, EMBEDDING_CACHE_CONFIG,
        VECTOR_STORE_CONFIG, RERANKER_CONFIG,
        RETRIEVAL_CONFIG, CONVERSATION_CONFIG, GENERATOR_CONFIG, LLM_CONFIG,
    )
    from backend.core.embedding import EmbeddingService
    from backend.core.vector_store import create_vector_store
    from backend.core.retrieval import HybridRetriever
    from backend.core.reranker import create_reranker
    from backend.core.generator import AnswerGenerator
    from backend.core.conversation import ConversationManager
    from backend.db.session import SessionLocal

    embedding_svc = EmbeddingService(
        provider=EMBEDDING_CONFIG["provider"],
        config=EMBEDDING_CONFIG.dict(),
        cache_config=EMBEDDING_CACHE_CONFIG.dict(),
    )
    vector_store = create_vector_store(VECTOR_STORE_CONFIG["provider"], VECTOR_STORE_CONFIG.dict())
    retriever = HybridRetriever(
        vector_store=vector_store,
        embedding_service=embedding_svc,
        config={
            "initial_top_k": RETRIEVAL_CONFIG["initial_top_k"],
            "final_top_k": RETRIEVAL_CONFIG["final_top_k"],
            "bm25_db_session_factory": SessionLocal,
            "query_expansion": RETRIEVAL_CONFIG.get("query_expansion", {}),
        },
    )
    reranker = create_reranker(RERANKER_CONFIG["provider"], RERANKER_CONFIG.dict())
    generator = AnswerGenerator(GENERATOR_CONFIG.dict())
    conv_mgr = ConversationManager(CONVERSATION_CONFIG.dict())

    components = {
        "conversation_manager": conv_mgr,
        "retriever": retriever,
        "reranker": reranker,
        "generator": generator,
    }

    # 运行评估
    t0 = time.time()
    records, summary = await run_evaluation(
        test_cases=test_cases,
        kb_id=args.kb_id,
        components=components,
        llm_config=LLM_CONFIG.dict(),
        batch_size=args.batch_size,
        skip_ragas=args.skip_ragas,
    )
    elapsed = time.time() - t0

    # 门禁检查
    thresholds = GateThresholds(
        faithfulness=args.faithfulness,
        context_recall=args.context_recall,
        answer_relevancy=args.answer_relevancy,
        context_precision=args.context_precision,
    )
    gate_failures = thresholds.check(summary)

    # 打印摘要
    summary["elapsed_seconds"] = round(elapsed, 1)
    summary["timestamp"] = datetime.now().isoformat()
    summary["gate_passed"] = len(gate_failures) == 0
    summary["thresholds"] = {
        "faithfulness": thresholds.faithfulness,
        "context_recall": thresholds.context_recall,
        "answer_relevancy": thresholds.answer_relevancy,
        "context_precision": thresholds.context_precision,
    }
    print_summary(summary, gate_failures)

    # 保存结果
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    eval_dir = ROOT / "data" / "evaluation"

    csv_path = args.output or str(eval_dir / f"eval_{timestamp}.csv")
    save_to_csv(records, csv_path)

    summary_path = eval_dir / f"eval_{timestamp}_summary.json"
    save_summary(summary, summary_path)

    # 保存最新结果
    latest_csv = eval_dir / "eval_latest.csv"
    latest_summary = eval_dir / "eval_latest_summary.json"
    save_to_csv(records, latest_csv)
    save_summary(summary, latest_summary)

    # 门禁退出
    if args.gate and gate_failures:
        print(f"\n门禁检查失败，退出码 1")
        sys.exit(1)

    print(f"\n评估完成，耗时 {elapsed:.1f}s")


if __name__ == "__main__":
    asyncio.run(main())

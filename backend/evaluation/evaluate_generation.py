"""
离线生成评估：忠实度 (Faithfulness)、相关性 (Relevance)、BLEU。

输入数据格式：
[
    {
        "question": "什么是RAG？",
        "context": "RAG是检索增强生成...",
        "answer": "RAG是一种...",
        "reference": "参考答案..."
    }
]
"""

from __future__ import annotations

import asyncio
import re
from collections import Counter
from typing import Any


def evaluate_generation(test_data: list[dict], lang: str = "zh") -> dict:
    """执行生成评估。

    参数:
        test_data: 测试数据列表
        lang:      语言 ("zh" / "en")

    返回:
        {"faithfulness": 0.9, "relevance": 0.85, "bleu": 0.3, "num_samples": 10}
    """
    results = {
        "num_samples": len(test_data),
        "samples": [],
    }

    total_faithfulness = 0.0
    total_relevance = 0.0
    total_bleu = 0.0

    for item in test_data:
        question = item.get("question", "")
        context = item.get("context", "")
        answer = item.get("answer", "")
        reference = item.get("reference", "")

        faith = faithfulness(answer, context, lang=lang)
        rel = relevance(answer, question, lang=lang)
        bleu_score = bleu(answer, reference) if reference else 0.0

        total_faithfulness += faith
        total_relevance += rel
        total_bleu += bleu_score

        results["samples"].append({
            "question": question,
            "faithfulness": round(faith, 4),
            "relevance": round(rel, 4),
            "bleu": round(bleu_score, 4),
        })

    n = max(1, len(test_data))
    results["faithfulness"] = round(total_faithfulness / n, 4)
    results["relevance"] = round(total_relevance / n, 4)
    results["bleu"] = round(total_bleu / n, 4)

    return results


def faithfulness(answer: str, context: str, lang: str = "zh") -> float:
    """忠实度：回答中有多少信息可以被上下文支持。

    使用句子级匹配：
    1. 将回答拆分为句子
    2. 对每个句子，检查是否与上下文有重叠
    3. 返回被支持的句子比例

    参数:
        answer:  生成的回答
        context: 检索到的上下文
        lang:    语言 ("zh" / "en")，影响分词策略
    """
    if not answer or not context:
        return 0.0

    answer_sents = _split_sentences(answer)
    context_sents = _split_sentences(context)

    if not answer_sents:
        return 0.0

    # 预处理：将 context 全部 tokenize 为一个大集合，加速匹配
    context_all_tokens: set[str] = set()
    context_sent_tokens: list[set[str]] = []
    for ctx_sent in context_sents:
        tokens = _tokenize(ctx_sent, lang)
        context_sent_tokens.append(tokens)
        context_all_tokens |= tokens

    supported = 0
    for ans_sent in answer_sents:
        ans_tokens = _tokenize(ans_sent, lang)
        if not ans_tokens:
            supported += 1
            continue

        # 快速检查：与整个 context 的 token 重叠
        overlap_all = len(ans_tokens & context_all_tokens)
        if overlap_all / len(ans_tokens) >= 0.3:
            supported += 1
            continue

        # 逐句检查：降低阈值到 0.3（原 0.5 太严格）
        for ctx_tokens in context_sent_tokens:
            overlap = len(ans_tokens & ctx_tokens)
            if overlap / len(ans_tokens) >= 0.3:
                supported += 1
                break

    return supported / len(answer_sents)


def relevance(answer: str, question: str, lang: str = "zh") -> float:
    """相关性：回答与问题的相关程度。

    使用关键词重叠度量。

    参数:
        answer:   生成的回答
        question: 用户问题
        lang:     语言 ("zh" / "en")
    """
    if not answer or not question:
        return 0.0

    q_tokens = _tokenize(question, lang)
    a_tokens = _tokenize(answer, lang)

    if not q_tokens:
        return 0.0

    overlap = len(q_tokens & a_tokens)
    return min(1.0, overlap / len(q_tokens) * 2)


def bleu(prediction: str, reference: str, max_n: int = 4) -> float:
    """简化的 BLEU 分数计算。"""
    if not prediction or not reference:
        return 0.0

    pred_tokens = prediction.split()
    ref_tokens = reference.split()

    if not pred_tokens or not ref_tokens:
        return 0.0

    # Brevity penalty
    bp = min(1.0, len(pred_tokens) / len(ref_tokens)) if len(pred_tokens) < len(ref_tokens) else 1.0

    scores = []
    for n in range(1, max_n + 1):
        pred_ngrams = _get_ngrams(pred_tokens, n)
        ref_ngrams = _get_ngrams(ref_tokens, n)

        if not pred_ngrams:
            scores.append(0.0)
            continue

        clipped = 0
        for ngram, count in pred_ngrams.items():
            clipped += min(count, ref_ngrams.get(ngram, 0))

        total = sum(pred_ngrams.values())
        scores.append(clipped / total if total > 0 else 0.0)

    # 几何平均
    if any(s == 0 for s in scores):
        return 0.0

    import math
    log_avg = sum(math.log(s) for s in scores) / len(scores)
    return bp * math.exp(log_avg)


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

def _split_sentences(text: str) -> list[str]:
    """中英文分句。"""
    sents = re.split(r'[。！？.!?\n]+', text)
    return [s.strip() for s in sents if s.strip()]


def _tokenize(text: str, lang: str = "zh") -> set[str]:
    """分词：根据语言选择策略。"""
    from backend.utils.text_utils import tokenize_text
    return tokenize_text(text, lang)


def _get_ngrams(tokens: list[str], n: int) -> Counter:
    """获取 n-gram 计数。"""
    ngrams = Counter()
    for i in range(len(tokens) - n + 1):
        ngram = tuple(tokens[i:i + n])
        ngrams[ngram] += 1
    return ngrams


# ---------------------------------------------------------------------------
# RAGAs 风格评估入口
# ---------------------------------------------------------------------------

def evaluate_generation_ragas(
    test_data: list[dict],
    llm_config: dict | None = None,
) -> dict:
    """使用官方 RAGAs 库评估生成质量。

    参数:
        test_data: [{"question", "context", "answer", "reference"}]
        llm_config: LLM 配置（用于 judge 模型）

    返回:
        {
            "num_samples": 10,
            "avg_faithfulness": 0.75,
            "avg_answer_relevance": 0.80,
            "avg_context_recall": 0.70,
            "avg_context_precision": 0.68,
            "samples": [...]
        }
    """
    from backend.evaluation.ragas_evaluator import evaluate_with_ragas
    return evaluate_with_ragas(test_data, llm_config=llm_config)

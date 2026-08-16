"""Legacy generation-evaluation compatibility layer.

New offline evaluation runs must use ``evaluation.metrics.answer`` and the
unified runner. This module remains only for existing API/task callers until
their response contracts are migrated.
"""
from __future__ import annotations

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

两层评估策略：
- **规则引擎**（本模块）：无 LLM 依赖，速度快，适合快速回归测试
  改进：faithfulness 使用 n-gram 级别匹配（替代纯 token 重叠）
- **RAGAs LLM-as-judge**：通过 evaluate_generation_ragas 调用，精度高
"""

import re
from collections import Counter
from typing import Any

from backend.utils.logger import get_logger

_logger = get_logger(__name__)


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

    使用 n-gram 级别匹配（比纯 token 重叠更鲁棒）：
    1. 将回答和上下文分别拆分为句子
    2. 对每个回答句子，提取 n-gram（中文2-gram，英文2-3-gram）
    3. 计算该句子与上下文各句的最大 n-gram Jaccard 相似度
    4. 返回被支持的句子比例（阈值 ≥0.25）

    参数:
        answer:  生成的回答
        context: 检索到的上下文
        lang:    语言 ("zh" / "en")
    """
    if not answer or not context:
        return 0.0

    answer_sents = _split_sentences(answer)
    context_sents = _split_sentences(context)

    if not answer_sents:
        return 0.0

    # 预处理：为 context 每个句子计算 n-gram 集合
    context_ngrams_list: list[set[tuple[str, ...]]] = []
    for ctx_sent in context_sents:
        ctx_tokens = _tokenize_for_ngram(ctx_sent, lang)
        ngrams = _extract_ngrams(ctx_tokens, lang)
        context_ngrams_list.append(ngrams)

    supported = 0
    for ans_sent in answer_sents:
        ans_tokens = _tokenize_for_ngram(ans_sent, lang)
        ans_ngrams = _extract_ngrams(ans_tokens, lang)

        if not ans_ngrams:
            supported += 1
            continue

        # 计算与每个 context 句子的 Jaccard 相似度，取最大值
        max_sim = 0.0
        for ctx_ngrams in context_ngrams_list:
            if not ctx_ngrams:
                continue
            intersection = len(ans_ngrams & ctx_ngrams)
            union = len(ans_ngrams | ctx_ngrams)
            sim = intersection / union if union > 0 else 0.0
            if sim > max_sim:
                max_sim = sim

        if max_sim >= 0.25:
            supported += 1

    score = supported / len(answer_sents)
    return score


def relevance(answer: str, question: str, lang: str = "zh") -> float:
    """相关性：回答是否切题。

    使用加权关键词重叠：
    1. 提取问题中的关键词（过滤标点和常见停用词）
    2. 计算回答中关键词的覆盖率
    3. 额外加分：回答长度与问题长度的比例适中（不过短不过长）

    参数:
        answer:   生成的回答
        question: 用户问题
        lang:     语言 ("zh" / "en")
    """
    if not answer or not question:
        return 0.0

    q_tokens = _tokenize_for_ngram(question, lang)
    a_tokens = _tokenize_for_ngram(answer, lang)

    if not q_tokens:
        return 0.0

    # 关键词覆盖
    q_set = set(q_tokens)
    a_set = set(a_tokens)
    overlap = len(q_set & a_set)
    keyword_score = min(1.0, overlap / len(q_set))

    # 长度惩罚：回答太短或太长都降低相关性
    len_ratio = len(a_tokens) / max(1, len(q_tokens))
    if len_ratio < 0.5:
        length_penalty = 0.5  # 回答过短
    elif len_ratio > 5.0:
        length_penalty = 0.7  # 回答过长
    else:
        length_penalty = 1.0

    return min(1.0, keyword_score * length_penalty)


def bleu(prediction: str, reference: str, max_n: int = 4) -> float:
    """BLEU 分数计算（支持中文）。

    中文使用 jieba 分词后计算 n-gram，英文用空格分词。
    """
    if not prediction or not reference:
        return 0.0

    pred_tokens = _tokenize_for_bleu(prediction)
    ref_tokens = _tokenize_for_bleu(reference)

    if not pred_tokens or not ref_tokens:
        return 0.0

    # Brevity penalty
    bp = (
        min(1.0, len(pred_tokens) / len(ref_tokens))
        if len(pred_tokens) < len(ref_tokens)
        else 1.0
    )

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
        # 逐步回退：从 4-gram 到 1-gram
        for i in range(len(scores) - 1, -1, -1):
            if scores[i] > 0:
                return bp * scores[i]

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


def _tokenize_for_ngram(text: str, lang: str = "zh") -> list[str]:
    """分词为 token 列表（用于 n-gram 提取）。"""
    from backend.utils.text_utils import tokenize_text
    tokens = tokenize_text(text, lang)
    return list(tokens)


def _extract_ngrams(tokens: list[str], lang: str = "zh") -> set[tuple[str, ...]]:
    """提取 n-gram 集合（中文 2-gram，英文 2+3-gram）。"""
    ngrams: set[tuple[str, ...]] = set()
    n_values = (2,) if lang == "zh" else (2, 3)
    for n in n_values:
        if len(tokens) >= n:
            for i in range(len(tokens) - n + 1):
                ngrams.add(tuple(tokens[i:i + n]))
    return ngrams


def _tokenize_for_bleu(text: str) -> list[str]:
    """为 BLEU 计算分词：中文用 jieba，英文用空格。"""
    has_cjk = bool(re.search(r'[一-鿿]', text))
    if has_cjk:
        try:
            import jieba
            return [w for w in jieba.cut(text) if w.strip()]
        except Exception:
            pass
    return text.split()


def _get_ngrams(tokens: list[str], n: int) -> Counter:
    """获取 n-gram 计数。"""
    ngrams: Counter[tuple[str, ...]] = Counter()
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

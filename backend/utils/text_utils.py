"""
文本处理工具函数 — 共享的分词、清洗等逻辑。

供 evaluate_generation.py、generator.py、retrieval.py 统一使用。
"""

from __future__ import annotations

import re

# 英文停用词
ENGLISH_STOP_WORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "can", "shall", "must", "need",
    "to", "of", "in", "for", "on", "with", "at", "by", "from", "as",
    "into", "through", "during", "before", "after", "above", "below",
    "between", "out", "off", "over", "under", "and", "or", "but", "if",
    "that", "this", "these", "those", "it", "its", "not", "no", "so",
})

# 中文字符检测
_CHINESE_PATTERN = re.compile(r"[一-鿿]")


def tokenize_text(text: str, lang: str = "auto") -> set[str]:
    """通用分词函数，支持中英文自动检测。

    参数:
        text: 待分词文本
        lang: 语言 ("zh", "en", "auto")

    返回:
        分词结果集合
    """
    if not text:
        return set()

    if lang == "auto":
        lang = "zh" if _CHINESE_PATTERN.search(text) else "en"

    if lang == "zh":
        # 中文：按字符分词 + 英文单词
        tokens = set()
        for char in text:
            if "一" <= char <= "鿿":
                tokens.add(char)
        words = re.findall(r"[a-zA-Z]+", text.lower())
        tokens.update(words)
        return tokens
    else:
        # 英文：按空格和标点分词，过滤停用词
        words = re.findall(r"[a-zA-Z]{2,}", text.lower())
        return {w for w in words if w not in ENGLISH_STOP_WORDS}


def tokenize_for_search(text: str) -> list[str]:
    """搜索用分词（返回列表，中文用 jieba）。"""
    if not text:
        return []

    has_chinese = bool(_CHINESE_PATTERN.search(text))

    if has_chinese:
        import jieba
        tokens = list(jieba.cut(text))
        return [t.strip().lower() for t in tokens if t.strip()]
    else:
        return re.findall(r"[a-zA-Z0-9]+", text.lower())

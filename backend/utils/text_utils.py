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


# =============================================================================
# Hugo / Markdown 特殊语法清洗器
# =============================================================================


class HugoCleaner:
    """清洗 Hugo shortcode、HTML 注释等非标准 Markdown 语法。

    从 data_processing/k8s_parser.py 中提取，供所有 Markdown 文档导入复用。
    适用于任何包含 Hugo shortcode 的 Markdown 源（如 K8s 官方文档、Hugo 博客）。
    """

    _SHORTCODE_INLINE = re.compile(
        r"\{\{[<%]\s*([\w-]+)(.*?)\s*[>%]\}\}",
        re.DOTALL,
    )

    _SHORTCODE_BLOCK = re.compile(
        r"\{\{[<%]\s*([\w-]+)(.*?)\s*[>%]\}\}(.*?)\{\{[<%]\s*/\1\s*[>%]\}\}",
        re.DOTALL,
    )

    _HUGO_MARKERS = re.compile(
        r"<!--\s*(overview|body|steps|whatsnext|options|synopsis|discussion|caution|warning|note|prerequisites)\s*-->",
        re.IGNORECASE,
    )

    _HTML_COMMENT = re.compile(r"<!--(.*?)-->", re.DOTALL)

    _ANCHOR_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*\{#[\w-]+\}\s*$", re.MULTILINE)

    _MULTI_BLANK = re.compile(r"\n{3,}")

    @classmethod
    def clean(cls, text: str) -> str:
        """清洗 Hugo 特有语法，保留纯 Markdown 内容。"""
        text = cls._SHORTCODE_BLOCK.sub(r"\3", text)
        text = re.sub(
            r"\{\{[<%]\s*(?:include|code_sample)\s+[^>]*[>%]\}\}",
            "", text,
        )
        text = cls._process_inline_shortcodes(text)
        text = cls._HUGO_MARKERS.sub("", text)
        text = cls._strip_html_comments(text)
        text = cls._ANCHOR_HEADING.sub(r"\1 \2", text)
        text = cls._MULTI_BLANK.sub("\n\n", text)
        return text.strip()

    @classmethod
    def _process_inline_shortcodes(cls, text: str) -> str:
        def _replace(m: re.Match) -> str:
            name = m.group(1)
            params = m.group(2).strip()
            if name == "glossary_tooltip":
                tm = re.search(r'text="([^"]*)"', params)
                return tm.group(1) if tm else ""
            if name == "feature-state":
                vm = re.search(r'for_k8s_version="([^"]*)"', params)
                sm = re.search(r'state="([^"]*)"', params)
                parts = []
                if sm: parts.append(sm.group(1).capitalize())
                if vm: parts.append(f"(v{vm.group(1).lstrip('v')})")
                return " ".join(parts) if parts else ""
            if name == "heading":
                tm = re.search(r'"([^"]*)"', params)
                return tm.group(1).capitalize() if tm else ""
            if name == "version-check":
                return ""
            if name == "tab":
                nm = re.search(r'name="([^"]*)"', params)
                return f"**{nm.group(1)}:**" if nm else ""
            quoted = re.findall(r'"([^"]*)"', params)
            return " ".join(quoted) if quoted else ""
        return cls._SHORTCODE_INLINE.sub(_replace, text)

    @classmethod
    def _strip_html_comments(cls, text: str) -> str:
        def _replace(m: re.Match) -> str:
            return ""
        return cls._HTML_COMMENT.sub(_replace, text)

"""Rule-first query analysis used by the modular RAG pipeline."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from difflib import get_close_matches
from typing import Awaitable, Callable

from backend.core.layered_cache import cache_key


_DOCUMENT_VERSION = re.compile(r"(?:文档|文件)?\s*第?\s*(\d+)\s*(?:版|版本|v)\b", re.I)
_PRODUCT_VERSION = re.compile(r"\b(?:v(?:ersion)?\s*)?(\d+(?:\.\d+){1,3}(?:[-_a-z0-9]+)?)\b", re.I)
_ENTITY = re.compile(r"\b[A-Z][A-Za-z0-9_.+-]{1,48}\b")


@dataclass
class QueryAnalysis:
    normalized_query: str
    corrected_query: str
    intent: str
    entities: list[str] = field(default_factory=list)
    product_versions: list[str] = field(default_factory=list)
    document_version: int | None = None
    multi_queries: list[str] = field(default_factory=list)
    step_back_query: str | None = None
    sub_queries: list[str] = field(default_factory=list)
    confidence: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def normalize_query(query: str) -> str:
    text = unicodedata.normalize("NFKC", query or "")
    text = text.replace("，", ",").replace("？", "?").replace("：", ":")
    text = re.sub(r"\bversion\s*(\d)", r"v\1", text, flags=re.I)
    text = re.sub(r"\s+", " ", text).strip()
    return text.casefold()


def classify_query(query: str) -> tuple[str, float]:
    q = query.casefold()
    if re.fullmatch(r"\s*(?:你好|您好|嗨|hello|hi|hey|谢谢|感谢|再见)[!,.?。！？，\s]*", q):
        return "conversational", 0.98
    rules = (
        ("comparison", ("对比", "比较", "区别", "差异", " vs ", "versus"), 0.9),
        ("procedural", ("如何", "怎么", "怎样", "步骤", "流程", "安装", "配置"), 0.88),
        ("definition", ("是什么", "什么是", "定义", "含义", "what is"), 0.9),
        ("parameter", ("参数", "值是多少", "默认值", "端口", "尺寸", "规格"), 0.88),
        ("multi-hop", ("分别", "先.*再", "以及.*为什么", "关系并"), 0.78),
        ("exploratory", ("分析", "总结", "建议", "有哪些", "介绍"), 0.72),
        ("factual", ("谁", "何时", "哪里", "多少", "是否", "哪一个"), 0.74),
    )
    for intent, markers, confidence in rules:
        if any(re.search(marker, q) for marker in markers):
            return intent, confidence
    if len(q) <= 32:
        return "faq", 0.58
    return "factual", 0.55


def retrieval_weights(intent: str) -> tuple[float, float]:
    if intent in {"parameter", "faq"}:
        return 0.35, 0.65
    if intent in {"definition", "factual"}:
        return 0.70, 0.30
    if intent in {"procedural", "comparison"}:
        return 0.55, 0.45
    return 0.60, 0.40


class QueryAnalyzer:
    def __init__(
        self,
        cache=None,
        pipeline_fingerprint: str = "default",
        domain_terms: list[str] | None = None,
        llm_analyzer: Callable[[str, str], Awaitable[dict]] | None = None,
    ):
        self._cache = cache
        self._fingerprint = pipeline_fingerprint
        self._terms = domain_terms or []
        self._llm_analyzer = llm_analyzer

    def _correct(self, query: str) -> str:
        if not self._terms:
            return query
        tokens = re.findall(r"[\w.+-]+", query)
        replacements: dict[str, str] = {}
        for token in tokens:
            if token in self._terms or len(token) < 4:
                continue
            match = get_close_matches(token, self._terms, n=1, cutoff=0.86)
            if match:
                replacements[token] = match[0]
        for source, target in replacements.items():
            query = re.sub(rf"\b{re.escape(source)}\b", target, query)
        return query

    async def analyze(
        self,
        query: str,
        kb_id: int | None = None,
        context_summary: str = "",
        cache_namespace: str | None = None,
    ) -> QueryAnalysis:
        normalized = normalize_query(query)
        namespace = cache_namespace or f"kb:{kb_id or 0}"
        key = cache_key(
            namespace, "query-analysis", normalized,
            context_summary, self._fingerprint,
        )
        if self._cache is not None:
            cached = self._cache.get(key)
            if cached is not None:
                return QueryAnalysis(**cached)

        corrected = self._correct(normalized)
        intent, confidence = classify_query(corrected)
        document_match = _DOCUMENT_VERSION.search(corrected)
        product_versions = list(dict.fromkeys(_PRODUCT_VERSION.findall(corrected)))
        entities = list(dict.fromkeys(_ENTITY.findall(query or "")))
        multi_queries: list[str] = []
        step_back = None
        sub_queries: list[str] = []

        needs_llm = confidence < 0.65 or intent in {"multi-hop", "exploratory", "comparison"}
        if needs_llm and self._llm_analyzer is not None:
            try:
                extra = await self._llm_analyzer(corrected, intent)
                allowed_intents = {
                    "faq", "factual", "parameter", "definition", "procedural",
                    "comparison", "multi-hop", "exploratory", "conversational",
                }
                if extra.get("intent") in allowed_intents:
                    intent = extra["intent"]
                multi_queries = _bounded_strings(extra.get("multi_queries"), 3, corrected)
                step_values = _bounded_strings([extra.get("step_back_query")], 1, corrected)
                step_back = step_values[0] if step_values else None
                sub_queries = _bounded_strings(extra.get("sub_queries"), 4, corrected)
                confidence = max(confidence, min(float(extra.get("confidence", 0.0)), 1.0))
            except Exception:
                pass

        if intent == "multi-hop" and not sub_queries:
            sub_queries = _rule_split(corrected)[:4]
        if not multi_queries:
            multi_queries = [corrected]

        result = QueryAnalysis(
            normalized_query=normalized,
            corrected_query=corrected,
            intent=intent,
            entities=entities,
            product_versions=product_versions,
            document_version=int(document_match.group(1)) if document_match else None,
            multi_queries=multi_queries[:3],
            step_back_query=step_back,
            sub_queries=sub_queries[:4],
            confidence=round(confidence, 4),
        )
        if self._cache is not None:
            self._cache.set(key, result.to_dict(), namespace, ttl_seconds=900)
        return result


def _bounded_strings(values, limit: int, original: str) -> list[str]:
    if not isinstance(values, list):
        return []
    result = []
    for value in values:
        if isinstance(value, str) and value.strip() and len(value) <= 500:
            normalized = normalize_query(value)
            if normalized != original and normalized not in result:
                result.append(normalized)
        if len(result) >= limit:
            break
    return result


def _rule_split(query: str) -> list[str]:
    parts = re.split(r"(?:并且|以及|然后|再|；|;|\band\b)", query)
    return [part.strip(" ,?") for part in parts if len(part.strip(" ,?")) >= 3]

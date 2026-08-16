"""
生成回答模块：基于上下文和用户问题调用大模型，产出最终答案。

基于 LangChain ChatOpenAI 实现，特性：
- 流式输出 generate_stream()
- 引用标记（行内标注 + 文末引用）
- 动态上下文窗口管理（自动计算 token 限制）
- 可配置模型：OpenAI / DeepSeek / 智谱 / Qwen / MiMo / Ollama / vLLM / TGI
- 自定义 Prompt 模板
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

import tiktoken

# ---------------------------------------------------------------------------
# 数据类
# ---------------------------------------------------------------------------

@dataclass
class Source:
    """引用来源"""
    index: int              # 引用序号 [1] [2] ...
    chunk_id: str
    filename: str
    page: int | None
    snippet: str            # 原文片段


@dataclass
class GenerationResult:
    """生成结果"""
    answer: str             # 最终回答
    sources: list[Source]   # 引用来源列表
    model: str              # 使用的模型
    token_usage: dict       # token 用量 {"prompt": N, "completion": N, "total": N}


# ---------------------------------------------------------------------------
# Prompt 模板
# ---------------------------------------------------------------------------

DEFAULT_PROMPT = """你是一个严谨的专业助手。你的任务是仅依据下方提供的资料回答问题。

核心规则（必须严格遵守）：
1. 只使用资料中明确写出的信息来回答，禁止任何推断、推测、补充或常识性扩展
2. 每个回答中的事实性声明必须能追溯到具体的资料条目，用 [序号] 标注
3. 如果资料中没有直接回答问题的信息，必须明确回复"根据已有资料无法回答该问题"，不得尝试猜测
4. 不要添加资料中未提及的细节、背景知识或解释
5. 回答要简洁准确，只包含资料中有的信息
6. 回答前自检：逐句核对，每句话是否能在资料中找到原文支撑？不能则删除该句

---资料---
{context}
---资料结束---

{history_section}
用户问题：{question}"""

CONTEXT_ITEM_TEMPLATE = "[{index}] 来源: {filename}{page_info}\n{content}"

HISTORY_TEMPLATE = "历史对话：\n{history}\n"


# ---------------------------------------------------------------------------
# 上下文窗口管理
# ---------------------------------------------------------------------------

class ContextWindowManager:
    """管理送入 LLM 的上下文大小。"""

    def __init__(
        self,
        max_context_tokens: int | None = None,
        max_model_tokens: int = 8192,
        response_reserve: int = 2048,
        prompt_overhead: int = 500,
    ):
        self._max_context_tokens = max_context_tokens
        self._max_model_tokens = max_model_tokens
        self._response_reserve = response_reserve
        self._prompt_overhead = prompt_overhead

    def get_context_limit(self) -> int:
        """计算上下文 token 上限"""
        if self._max_context_tokens is not None:
            return self._max_context_tokens
        limit = self._max_model_tokens - self._response_reserve - self._prompt_overhead
        return max(512, limit)

    def build_context(
        self,
        documents: list,
        enc=None,
    ) -> tuple[str, list[Source]]:
        """将文档列表构建为上下文字符串，自动截断到 token 限制内。

        参数:
            documents: RerankResult 列表或类似对象（有 content/chunk_id/metadata/score）
            enc:       tiktoken 编码器

        返回:
            (context_text, sources_list)
        """
        if enc is None:
            enc = tiktoken.get_encoding("cl100k_base")

        limit = self.get_context_limit()
        context_parts: list[str] = []
        sources: list[Source] = []
        current_tokens = 0

        for i, doc in enumerate(documents):
            content = getattr(doc, "content", "") or getattr(doc, "text", "")
            metadata = getattr(doc, "metadata", {})
            chunk_id = getattr(doc, "chunk_id", "")

            filename = metadata.get("filename", "未知文件")
            page = metadata.get("page")
            page_info = f" 第{page}页" if page else ""

            # 构建引用项
            source = Source(
                index=i + 1,
                chunk_id=chunk_id,
                filename=filename,
                page=page,
                snippet=content[:200],
            )

            item_text = CONTEXT_ITEM_TEMPLATE.format(
                index=i + 1,
                filename=filename,
                page_info=page_info,
                content=content,
            )

            item_tokens = len(enc.encode(item_text))

            if current_tokens + item_tokens > limit:
                # 尝试截断当前文档
                remaining = limit - current_tokens
                if remaining > 100:
                    truncated_tokens = enc.encode(content)[:remaining]
                    truncated_text = enc.decode(truncated_tokens)
                    item_text = CONTEXT_ITEM_TEMPLATE.format(
                        index=i + 1,
                        filename=filename,
                        page_info=page_info,
                        content=truncated_text + "...(截断)",
                    )
                    context_parts.append(item_text)
                    sources.append(source)
                break

            context_parts.append(item_text)
            sources.append(source)
            current_tokens += item_tokens

        context = "\n\n".join(context_parts)
        return context, sources


# ---------------------------------------------------------------------------
# Prompt 构建
# ---------------------------------------------------------------------------

def build_messages(
    question: str,
    context: str,
    history: list[dict] | None = None,
    prompt_template: str = DEFAULT_PROMPT,
) -> list[dict]:
    """构建 OpenAI messages 格式。"""
    # 历史对话
    if history:
        history_lines: list[str] = []
        for msg in history:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            label = "用户" if role == "user" else "助手"
            history_lines.append(f"{label}: {content}")
        history_section = HISTORY_TEMPLATE.format(history="\n".join(history_lines))
    else:
        history_section = ""

    # 填充模板
    system_content = prompt_template.format(
        context=context,
        history_section=history_section,
        question=question,
    )

    messages = [
        {"role": "system", "content": system_content},
        {"role": "user", "content": question},
    ]

    return messages


# ---------------------------------------------------------------------------
# 引用解析
# ---------------------------------------------------------------------------

# 匹配 [1] [2] [12] 等引用标记
_CITE_PATTERN = re.compile(r"\[(\d+)\]")


def parse_cited_sources(answer: str, sources: list[Source]) -> list[Source]:
    """从回答文本中提取引用标记，返回被引用的 sources。"""
    cited_indices = set()
    for match in _CITE_PATTERN.finditer(answer):
        idx = int(match.group(1))
        cited_indices.add(idx)

    if not cited_indices:
        # 没有显式引用，返回全部
        return sources

    return [s for s in sources if s.index in cited_indices]


# ---------------------------------------------------------------------------
# 主类
# ---------------------------------------------------------------------------

class AnswerGenerator:
    """生成回答主类，基于 LangChain ChatOpenAI。"""

    def __init__(self, config: dict | None = None):
        cfg = config or {}
        self._provider = cfg.get("provider", "deepseek")
        self._model = cfg.get("model", "deepseek-chat")
        self._temperature = cfg.get("temperature", 0.3)
        self._max_tokens = cfg.get("max_tokens", 2048)
        self._citation_style = cfg.get("citation_style", "both")  # inline / endnote / both
        self._prompt_template = cfg.get("prompt_template", DEFAULT_PROMPT)

        # 创建 LangChain ChatOpenAI 实例
        from langchain_openai import ChatOpenAI

        from backend.config.settings import PROVIDER_URL_MAP
        base_url = cfg.get("base_url") or PROVIDER_URL_MAP.get(self._provider, "")
        api_key = cfg.get("api_key", "ollama")  # Ollama 不需要 key

        self._llm = ChatOpenAI(
            model=self._model,
            openai_api_key=api_key,
            openai_api_base=base_url,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
        )

        # 上下文窗口管理
        self._context_manager = ContextWindowManager(
            max_context_tokens=cfg.get("max_context_tokens"),
            max_model_tokens=cfg.get("max_model_tokens", 8192),
            response_reserve=cfg.get("response_reserve", self._max_tokens),
        )

    # -- 非流式生成 ---------------------------------------------------------

    async def generate(
        self,
        question: str,
        documents: list,
        history: list[dict] | None = None,
    ) -> GenerationResult:
        """非流式生成回答。

        参数:
            question:  用户问题
            documents: RerankResult 列表
            history:   历史对话 [{"role": "user/assistant", "content": "..."}]

        返回:
            GenerationResult
        """
        context, sources = self._context_manager.build_context(documents)
        messages = build_messages(question, context, history, self._prompt_template)

        # 转为 LangChain 消息格式
        from langchain_core.messages import SystemMessage, HumanMessage
        lc_messages = [
            SystemMessage(content=messages[0]["content"]),
            HumanMessage(content=messages[1]["content"]),
        ]

        response = await self._llm.ainvoke(lc_messages)

        answer = response.content or ""
        cited_sources = parse_cited_sources(answer, sources)

        # 提取 token 用量
        usage = {}
        if hasattr(response, "usage_metadata") and response.usage_metadata:
            usage = {
                "prompt": response.usage_metadata.get("input_tokens", 0),
                "completion": response.usage_metadata.get("output_tokens", 0),
                "total": response.usage_metadata.get("total_tokens", 0),
            }

        return GenerationResult(
            answer=answer,
            sources=cited_sources,
            model=self._model,
            token_usage=usage,
        )

    async def generate_structured(
        self,
        question: str,
        documents: list,
        history: list[dict] | None = None,
    ) -> GenerationResult:
        """Generate strict claim JSON, repair once, then fall back to cited text."""
        context, sources = self._context_manager.build_context(documents)
        schema_prompt = (
            "仅输出 JSON，不要 Markdown。Schema: "
            '{"claims":[{"text":"事实陈述","source_indexes":[1]}]}. '
            "每个事实必须引用至少一个资料序号；不得输出资料中没有的事实。\n"
            f"问题：{question}\n资料：\n{context}"
        )
        from langchain_core.messages import HumanMessage, SystemMessage

        async def invoke(prompt: str):
            return await self._llm.ainvoke([
                SystemMessage(content="你是严格的结构化事实提取器。"),
                HumanMessage(content=prompt),
            ])

        response = await invoke(schema_prompt)
        raw = response.content or ""
        payload = _parse_claim_schema(raw, len(sources))
        if payload is None:
            repaired = await invoke(
                "修复下面内容为指定 JSON Schema，仅输出 JSON；不能新增事实：\n" + raw
            )
            raw = repaired.content or ""
            payload = _parse_claim_schema(raw, len(sources))
        if payload is None:
            return await self.generate(question, documents, history)

        answer_parts = []
        cited_indexes = set()
        for claim in payload["claims"]:
            indexes = claim["source_indexes"]
            cited_indexes.update(indexes)
            answer_parts.append(f"{claim['text']} " + " ".join(f"[{index}]" for index in indexes))
        return GenerationResult(
            answer=" ".join(answer_parts),
            sources=[source for source in sources if source.index in cited_indexes],
            model=self._model,
            token_usage={},
        )

    # -- 流式生成 -----------------------------------------------------------

    async def generate_stream(
        self,
        question: str,
        documents: list,
        history: list[dict] | None = None,
    ) -> AsyncIterator[str]:
        """流式生成回答，yield 文本片段。

        最后一个 yield 为特殊标记 "__SOURCES__" + sources JSON，
        供调用方解析引用来源。
        """
        context, sources = self._context_manager.build_context(documents)
        messages = build_messages(question, context, history, self._prompt_template)

        # 转为 LangChain 消息格式
        from langchain_core.messages import SystemMessage, HumanMessage
        lc_messages = [
            SystemMessage(content=messages[0]["content"]),
            HumanMessage(content=messages[1]["content"]),
        ]

        full_answer = ""
        try:
            async for chunk in self._llm.astream(lc_messages):
                if chunk.content:
                    full_answer += chunk.content
                    yield chunk.content
        except Exception as e:
            raise RuntimeError(f"LLM API 调用失败: {type(e).__name__}: {str(e)}") from e

        # 流结束后，yield 引用来源
        cited_sources = parse_cited_sources(full_answer, sources)
        sources_data = [
            {
                "index": s.index,
                "chunk_id": s.chunk_id,
                "filename": s.filename,
                "page": s.page,
                "snippet": s.snippet,
            }
            for s in cited_sources
        ]
        yield f"__SOURCES__{json.dumps(sources_data, ensure_ascii=False)}"

    # -- 便捷方法 -----------------------------------------------------------

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def context_limit(self) -> int:
        return self._context_manager.get_context_limit()


def _parse_claim_schema(raw: str, source_count: int) -> dict | None:
    try:
        text = raw.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I)
        payload = json.loads(text)
        claims = payload.get("claims")
        if not isinstance(claims, list) or not claims:
            return None
        normalized = []
        for item in claims:
            if not isinstance(item, dict) or not isinstance(item.get("text"), str):
                return None
            indexes = item.get("source_indexes")
            if not isinstance(indexes, list) or not indexes:
                return None
            indexes = list(dict.fromkeys(int(value) for value in indexes))
            if any(value < 1 or value > source_count for value in indexes):
                return None
            normalized.append({"text": item["text"].strip(), "source_indexes": indexes})
        return {"claims": normalized}
    except (ValueError, TypeError, json.JSONDecodeError):
        return None


# ---------------------------------------------------------------------------
# 答案后处理：事实核查
# ---------------------------------------------------------------------------

def post_process_answer(answer: str, context: str, lang: str = "en", threshold: float = 0.35) -> str:
    """对生成的答案进行后处理：逐句核实，移除无上下文依据的声明。

    工作原理：
    1. 将 answer 拆分为句子
    2. 对每个句子，计算与 context 的 token 重叠率
    3. 检查句子中的数字/专有名词是否在 context 中出现
    4. 重叠率低于阈值 且 数字/实体未在 context 中出现的句子被移除
    5. 重新组装答案

    参数:
        answer:    生成的回答原文
        context:   检索到的上下文
        lang:      语言 ("zh" / "en")
        threshold: token 重叠率阈值（低于此值的句子被移除）

    返回:
        过滤后的回答
    """
    import re as _re

    if not answer or not context:
        return answer

    # 将 context tokenize 为一个大集合
    ctx_tokens = _tokenize_context(context, lang)
    if not ctx_tokens:
        return answer

    # 拆分回答为句子
    sents = _re.split(r'(?<=[.!?])\s+', answer)
    if len(sents) <= 1:
        # 尝试中文分句
        sents = _re.split(r'[。！？\n]+', answer)
    sents = [s.strip() for s in sents if s.strip()]

    if not sents:
        return answer

    verified = []
    for sent in sents:
        # 跳过来源标注行
        if sent.startswith("Sources:") or sent.startswith("来源：") or _re.match(r'^\[\d+\]', sent.strip()):
            verified.append(sent)
            continue

        sent_tokens = _tokenize_context(sent, lang)
        if not sent_tokens:
            verified.append(sent)
            continue

        overlap = len(sent_tokens & ctx_tokens) / len(sent_tokens)
        if overlap >= threshold:
            verified.append(sent)
        else:
            # 数字/实体回退检查：句子中的数字或大写词是否在 context 中
            numbers_in_sent = set(_re.findall(r'\b\d+(?:\.\d+)?%?\b', sent))
            numbers_in_ctx = set(_re.findall(r'\b\d+(?:\.\d+)?%?\b', context))
            if numbers_in_sent and numbers_in_sent & numbers_in_ctx:
                verified.append(sent)
            else:
                # 检查专有名词（连续大写词）
                proper_nouns = set(_re.findall(r'\b[A-Z][a-zA-Z]{2,}\b', sent))
                ctx_upper = context.lower()
                if proper_nouns and any(noun.lower() in ctx_upper for noun in proper_nouns):
                    verified.append(sent)

    if not verified:
        return "I cannot answer this question based on the available information." if lang == "en" else "根据已有资料无法回答该问题。"

    # 重组答案，保留来源标注
    result = " ".join(verified)

    # 确保来源标注在末尾
    sources_match = _re.search(r'(Sources:.*|来源：.*)', answer, _re.DOTALL)
    if sources_match and sources_match.group(0) not in result:
        result = result.rstrip() + "\n\n" + sources_match.group(0)

    return result


def _tokenize_context(text: str, lang: str = "en") -> set[str]:
    """分词辅助函数（用于后处理）。"""
    from backend.utils.text_utils import tokenize_text
    return tokenize_text(text, lang)


# =============================================================================
# Modular RAG — Generator 策略注册
# =============================================================================

from backend.core.strategy_registry import BaseGenerator, register_generator


@register_generator("default")
class _DefaultGenerator(BaseGenerator):
    """默认 LLM 生成策略 — 包装 AnswerGenerator。"""

    strategy_name = "default"

    def __init__(self, config: dict | None = None, **_kwargs):
        self._gen = AnswerGenerator(config)

    async def generate(self, question, documents, history=None):
        return await self._gen.generate(question, documents, history)

    async def generate_stream(self, question, documents, history=None):
        async for chunk in self._gen.generate_stream(question, documents, history):
            yield chunk

    @property
    def model_name(self) -> str:
        return self._gen.model_name

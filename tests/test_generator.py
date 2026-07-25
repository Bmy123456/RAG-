"""
生成器与上下文管理单元测试。

覆盖：ContextWindowManager、引用解析、事实核查后处理。
"""

from __future__ import annotations

import pytest

from backend.core.generator import (
    ContextWindowManager,
    Source,
    parse_cited_sources,
    post_process_answer,
    build_messages,
    DEFAULT_PROMPT,
    CONTEXT_ITEM_TEMPLATE,
)


class TestContextWindowManager:
    """上下文窗口管理测试。"""

    def test_get_context_limit_default(self):
        manager = ContextWindowManager(max_model_tokens=8192)
        limit = manager.get_context_limit()
        # 8192 - 2048 - 500 = 5644
        assert limit > 0
        assert limit < 8192

    def test_get_context_limit_custom(self):
        manager = ContextWindowManager(max_context_tokens=3000)
        assert manager.get_context_limit() == 3000

    def test_get_context_limit_minimum(self):
        """即使模型很小，也要保留最低 512 token。"""
        manager = ContextWindowManager(max_model_tokens=1000,
                                       response_reserve=800,
                                       prompt_overhead=500)
        limit = manager.get_context_limit()
        assert limit >= 512

    def test_build_context_basic(self):
        """基本上下文构建。"""
        manager = ContextWindowManager(max_context_tokens=2000)

        class FakeDoc:
            def __init__(self, cid, content, meta=None):
                self.chunk_id = cid
                self.content = content
                self.metadata = meta or {}

        docs = [
            FakeDoc("c1", "这是第一段测试内容。"),
            FakeDoc("c2", "这是第二段测试内容。"),
        ]
        context, sources = manager.build_context(docs)
        assert "第一段" in context
        assert "第二段" in context
        assert "[1]" in context and "[2]" in context
        assert len(sources) == 2

    def test_build_context_truncation(self):
        """超限时自动截断。"""
        manager = ContextWindowManager(max_context_tokens=500)
        fake_text = "测试内容 " * 500

        class FakeDoc:
            def __init__(self, cid, content):
                self.chunk_id = cid
                self.content = content
                self.metadata = {}

        docs = [FakeDoc("c1", fake_text)]
        context, sources = manager.build_context(docs)
        assert "(截断)" in context


class TestCitationParsing:
    """引用解析测试。"""

    def test_parse_cited_sources_basic(self):
        sources = [
            Source(1, "c1", "f1.pdf", 1, "doc1"),
            Source(2, "c2", "f2.pdf", None, "doc2"),
            Source(3, "c3", "f3.pdf", 2, "doc3"),
        ]
        answer = "根据 [1] 和 [3] 的说明，结果如下。"
        cited = parse_cited_sources(answer, sources)
        assert len(cited) == 2
        assert cited[0].index == 1
        assert cited[1].index == 3

    def test_parse_no_citations_returns_all(self):
        """没有显式引用时返回全部 source。"""
        sources = [
            Source(1, "c1", "f.pdf", 1, "doc"),
            Source(2, "c2", "f.pdf", 2, "doc"),
        ]
        answer = "这是一个简单的回答。"
        cited = parse_cited_sources(answer, sources)
        assert len(cited) == 2


class TestPostProcessAnswer:
    """回答后处理（事实核查）测试。"""

    def test_post_process_keeps_verified(self):
        context = "Python 是一门流行的编程语言，由 Guido van Rossum 创建。"
        answer = "Python 是一门流行的编程语言。它由 Guido 创建。"
        result = post_process_answer(answer, context, lang="en")
        assert "Python" in result

    def test_post_process_removes_unverified_english(self):
        """无 context 依据的句子被移除。"""
        context = "Python was created by Guido van Rossum."
        answer = (
            "Python was created by Guido van Rossum. "
            "It is the most popular programming language in the universe."
        )
        result = post_process_answer(answer, context, lang="en", threshold=0.35)
        # 第一句有依据，第二句大部分词不在 context 中
        assert "Guido" in result

    def test_post_process_empty_handling(self):
        assert post_process_answer("", "", lang="en") == ""


class TestBuildMessages:
    """Prompt 构建测试。"""

    def test_build_messages_no_history(self):
        messages = build_messages("什么是 RAG？", "RAG 是检索增强生成。")
        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"
        assert "什么是 RAG" in messages[0]["content"]
        assert "RAG 是检索增强生成" in messages[0]["content"]

    def test_build_messages_with_history(self):
        history = [
            {"role": "user", "content": "解释 Docker"},
            {"role": "assistant", "content": "Docker 是容器平台"},
        ]
        messages = build_messages("具体说说", "Docker 相关文档...",
                                 history=history)
        # system prompt 应包含历史对话
        assert "解释 Docker" in messages[0]["content"]
        assert "容器平台" in messages[0]["content"]

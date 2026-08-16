from __future__ import annotations

from dataclasses import dataclass

import pytest

from backend.core.advanced_retrieval import _weighted_rrf
from backend.core.generator import _parse_claim_schema
from backend.core.provenance import build_citation, extractive_answer, ground_generated_answer
from backend.core.query_analysis import QueryAnalyzer, classify_query, normalize_query, retrieval_weights
from backend.core.retrieval import RetrievalResult
from backend.core.strategy_registry import create_chunker


@dataclass
class FakeDocument:
    chunk_id: str
    content: str
    metadata: dict
    score: float = 0.9
    original_score: float = 0.8


def test_query_normalize_and_version_recognition():
    assert normalize_query("  VERSION 3.2  的 参数？ ") == "v3.2 的 参数?"


@pytest.mark.asyncio
async def test_query_analysis_enforces_generation_limits():
    async def llm_analyzer(_query, _intent):
        return {
            "intent": "multi-hop",
            "multi_queries": [f"query {index}" for index in range(6)],
            "step_back_query": "general principle",
            "sub_queries": [f"step {index}" for index in range(8)],
            "confidence": 0.95,
        }

    result = await QueryAnalyzer(llm_analyzer=llm_analyzer).analyze("对比产品 v3.2 并说明文档第 4 版")
    assert result.intent == "multi-hop"
    assert result.product_versions == ["3.2"]
    assert result.document_version == 4
    assert len(result.multi_queries) == 3
    assert len(result.sub_queries) == 4
    assert result.step_back_query == "general principle"


@pytest.mark.parametrize(
    ("query", "intent"),
    [("什么是 RAG", "definition"), ("默认端口是多少", "parameter"), ("如何安装", "procedural"), ("A 与 B 的区别", "comparison")],
)
def test_rule_classifier(query, intent):
    assert classify_query(query)[0] == intent


def test_dynamic_retrieval_weights():
    assert retrieval_weights("faq") == (0.35, 0.65)
    assert retrieval_weights("definition") == (0.70, 0.30)
    assert retrieval_weights("procedural") == (0.55, 0.45)


def test_weighted_fusion_keeps_best_unique_chunks():
    dense = [RetrievalResult("a", "A", {}, 0.9), RetrievalResult("b", "B", {}, 0.8)]
    sparse = [RetrievalResult("b", "B", {}, 3.0), RetrievalResult("c", "C", {}, 2.0)]
    fused = _weighted_rrf(dense, sparse, 0.7, 0.3)
    assert len({item.chunk_id for item in fused}) == 3
    assert fused[0].chunk_id == "b"
    assert fused[0].metadata["retrieval_score"] > 0


def test_citation_offsets_are_exact_and_deterministic():
    document = FakeDocument(
        "doc-7:v3:parent:000001",
        "前言。RAG combines retrieval and generation. 后记。",
        {"source_doc_id": 7, "document_version": 3, "content_hash": "sha256", "filename": "manual.pdf", "page": 12, "start_char": 3400},
    )
    quote = "RAG combines retrieval and generation."
    first = build_citation(document, quote)
    second = build_citation(document, quote)
    assert first is not None and second is not None
    assert first.citation_id == second.citation_id
    assert first.start_char == 3400 + document.content.index(quote)
    assert first.end_char - first.start_char == len(quote)


def test_extractive_generation_has_claim_and_citation():
    document = FakeDocument(
        "doc-1:v1:parent:000000",
        "RAG 是检索增强生成技术。它结合检索和生成。",
        {"source_doc_id": 1, "document_version": 1, "filename": "rag.md", "start_char": 0},
    )
    result = extractive_answer("RAG 是什么", [document], threshold=0.1)
    assert result is not None
    assert result.answer_mode == "extractive"
    assert result.claims[0].citations == [result.citations[0].citation_id]


def test_unsupported_generated_claims_abstain():
    document = FakeDocument("chunk-1", "可验证事实。", {"source_doc_id": 1, "document_version": 1, "start_char": 0})
    result = ground_generated_answer("完全不相关的结论。", [document])
    assert result.answer_mode == "abstain"
    assert result.claims == []


def test_cited_but_unsupported_claim_is_removed():
    document = FakeDocument("chunk-1", "默认端口是 8080。", {"source_doc_id": 1, "document_version": 1, "start_char": 0})
    result = ground_generated_answer("默认端口是 9999。[1]", [document])
    assert result.answer_mode == "abstain"


def test_structured_schema_validation():
    valid = _parse_claim_schema('{"claims":[{"text":"事实","source_indexes":[1]}]}', 2)
    invalid = _parse_claim_schema('{"claims":[{"text":"事实","source_indexes":[3]}]}', 2)
    assert valid == {"claims": [{"text": "事实", "source_indexes": [1]}]}
    assert invalid is None


@pytest.mark.parametrize("strategy", ["auto-structured", "markdown", "html", "code", "table"])
def test_structured_chunkers_are_registered(strategy):
    assert create_chunker(strategy, chunk_size=64, chunk_overlap=8) is not None


def test_markdown_chunker_preserves_heading_path():
    chunker = create_chunker("markdown", chunk_size=128, chunk_overlap=8, tokenizer_model="cl100k_base")
    chunks = chunker.chunk("# 产品\n介绍文字。\n## 安装\n第一步。")
    assert chunks[0].section_title == "产品"
    assert chunks[-1].section_title == "产品 > 安装"


def test_html_chunker_preserves_dom_headings_and_table():
    chunker = create_chunker("html", chunk_size=128, chunk_overlap=8, tokenizer_model="cl100k_base")
    chunks = chunker.chunk("<h1>手册</h1><p>正文</p><table><tr><th>参数</th><th>值</th></tr><tr><td>端口</td><td>8080</td></tr></table>")
    assert chunks[0].section_title == "手册"
    assert any("8080" in item.text for item in chunks)

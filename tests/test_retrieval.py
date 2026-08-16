"""
混合检索单元测试。

覆盖：RRF 融合、去重、BM25 索引构建/搜索、查询前缀。
"""

from __future__ import annotations

import json

import pytest
from backend.core.vector_store import SearchFilter

from backend.core.retrieval import (
    HybridRetriever,
    BM25Index,
    RetrievalResult,
    QueryExpander,
)


class TestRRFFusion:
    """RRF 融合算法测试。"""

    def _make_result(self, chunk_id: str, score: float, source: str = "dense",
                     content: str = "test", metadata: dict | None = None):
        return RetrievalResult(
            chunk_id=chunk_id, content=content,
            metadata=metadata or {}, score=score, source=source,
        )

    def test_rrf_combines_dense_and_sparse(self):
        """稠密和稀疏结果正确融合。"""
        dense = [
            self._make_result("a", 0.9, "dense"),
            self._make_result("b", 0.7, "dense"),
            self._make_result("c", 0.5, "dense"),
        ]
        sparse = [
            self._make_result("d", 0.6, "sparse"),
            self._make_result("b", 0.4, "sparse"),  # 与 dense 重叠
        ]

        retriever = HybridRetriever.__new__(HybridRetriever)
        retriever._dense_weight = 1.0
        retriever._sparse_weight = 1.0
        fused = retriever._rrf_fuse(dense, sparse, k=60)

        # 重叠的 "b" 分数应高于单独来源
        scores = {r.chunk_id: r.score for r in fused}
        assert scores["b"] > scores.get("d", 0)  # b 在两个列表中都出现

    def test_rrf_deduplication(self):
        """去重——相同 chunk_id 保留最高 score。"""
        results = [
            self._make_result("x", 0.5),
            self._make_result("y", 0.8),
            self._make_result("x", 0.9),
            self._make_result("z", 0.3),
        ]
        deduped = HybridRetriever._deduplicate(results)
        ids = [r.chunk_id for r in deduped]
        # x 只出现一次
        assert ids.count("x") == 1
        # x 的 score 取最高 0.9
        x_result = next(r for r in deduped if r.chunk_id == "x")
        assert x_result.score == 0.9

    def test_rrf_empty_inputs(self):
        """空输入返回空列表。"""
        retriever = HybridRetriever.__new__(HybridRetriever)
        retriever._dense_weight = 1.0
        retriever._sparse_weight = 1.0
        result = retriever._rrf_fuse([], [], k=60)
        assert result == []


class TestBM25Index:
    """BM25 索引构建和搜索。"""

    def _make_chunks(self) -> list[tuple[str, str, dict]]:
        return [
            ("c1", "Python 是一门编程语言", {"title": "Python", "tenant_id": 1, "kb_id": 7}),
            ("c2", "Kubernetes 是容器编排平台", {"title": "K8s", "tenant_id": 1, "kb_id": 7}),
            ("c3", "RAG 是检索增强生成", {"title": "RAG", "tenant_id": 1, "kb_id": 7}),
            ("c4", "Docker 容器化部署", {"title": "Docker", "tenant_id": 1, "kb_id": 7}),
        ]

    @staticmethod
    def _filter():
        return SearchFilter(tenant_id=1, user_id=9, kb_id=7, allowed_kb_ids=(7,))

    def test_build_and_search(self):
        index = BM25Index()
        index.build(self._make_chunks())
        assert index.size == 4

        results = index.search("容器编排", top_k=3, search_filter=self._filter())
        assert len(results) > 0
        # "Kubernetes 是容器编排平台" 应排名靠前（检查 chunk_id）
        top_chunk_ids = [r[0] for r in results]
        assert "c2" in top_chunk_ids

    def test_remove_and_search(self):
        index = BM25Index()
        index.build(self._make_chunks())
        index.remove_by_ids({"c1", "c2"})
        assert index.size == 2

    def test_empty_search(self):
        index = BM25Index()
        index.build([])
        assert index.search("anything", search_filter=self._filter()) == []

    def test_serialize_roundtrip(self):
        """序列化 → 反序列化 往返正确。"""
        index = BM25Index()
        index.build(self._make_chunks())
        data = index._serialize()
        assert len(data) > 0

        index2 = BM25Index()
        assert index2._deserialize(data)
        assert index2.size == 4

    def test_deserialize_rejects_unsafe_or_malformed_payload(self):
        index = BM25Index()
        with pytest.raises(ValueError, match="invalid BM25 index payload"):
            index._deserialize(b"not-json")

    def test_deserialize_rejects_inconsistent_collections(self):
        index = BM25Index()
        payload = json.dumps({
            "format_version": 1,
            "chunk_ids": ["c1"],
            "chunk_texts": [],
            "chunk_metadatas": [],
        }).encode()
        with pytest.raises(ValueError, match="inconsistent BM25"):
            index._deserialize(payload)


class TestQueryExpanderSyncMethods:
    """QueryExpander 同步方法测试。"""

    def test_expand_synonyms_basic(self):
        expander = QueryExpander()
        # 不依赖真实 LLM，手动注入同义词表
        expander._synonyms = {"容器": ["Container"], "部署": ["deploy", "发布"]}

        import asyncio
        result = asyncio.run(
            expander.expand_synonyms("容器部署指南")
        )
        # 应包含原始查询和扩展查询
        assert len(result) > 1
        assert "容器部署指南" in result

    def test_apply_query_prefix_for_bge(self):
        """BAAI/bge 模型 query 前缀。"""
        query = "什么是 RAG"
        prefixed = HybridRetriever._apply_query_prefix(query)
        assert prefixed.startswith("Represent this sentence")
        assert "什么是 RAG" in prefixed

    def test_apply_query_prefix_no_double(self):
        """已有前缀不重复添加。"""
        existing = "Represent this sentence for searching relevant passages: test"
        assert HybridRetriever._apply_query_prefix(existing) == existing

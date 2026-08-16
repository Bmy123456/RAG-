"""Modular RAG pipeline configuration and routing regressions."""

from __future__ import annotations

import asyncio

import pytest
from pydantic import ValidationError

from backend.core.pipeline_config import (
    ChunkerPipelineConfig,
    RAGPipelineConfig,
    RetrievalPipelineConfig,
    RouterPipelineConfig,
)
from backend.core.rag_graph import router_node
from backend.config import settings


def test_pipeline_rejects_invalid_default_retrieval_strategy(monkeypatch):
    monkeypatch.setenv("ROUTER_DEFAULT_RETRIEVAL", "unknown")

    with pytest.raises(ValidationError):
        RouterPipelineConfig()


def test_pipeline_validates_environment_defaults(monkeypatch):
    monkeypatch.setenv("RETRIEVAL_INITIAL_TOP_K", "0")

    with pytest.raises(ValidationError):
        RetrievalPipelineConfig()


def test_chunk_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValidationError):
        ChunkerPipelineConfig(chunk_size=64, chunk_overlap=64)


def test_parent_child_retrieval_requires_hierarchical_chunks():
    with pytest.raises(ValidationError):
        RAGPipelineConfig(
            chunker={"strategy": "fixed"},
            retrieval={"parent_child_enabled": True},
        )


def test_router_preserves_explicit_retrieval_strategy():
    config = RAGPipelineConfig()
    result = asyncio.run(router_node(
        {"search_query": "api 参数字段", "strategy": "sparse"},
        pipeline_config=config,
    ))

    assert result["strategy_plan"]["retrieval"] == "sparse"
    assert result["strategy_plan"]["retrieval_top_k"] == config.retrieval.initial_top_k


def test_router_uses_dense_for_high_confidence_auto_query():
    config = RAGPipelineConfig()
    result = asyncio.run(router_node(
        {"search_query": "api 参数字段", "strategy": "auto"},
        pipeline_config=config,
    ))

    assert result["strategy_plan"]["retrieval"] == "dense"


def test_router_uses_configured_fallback_for_low_confidence_auto_query():
    config = RAGPipelineConfig(
        router={"default_strategies": {"retrieval": "sparse"}},
    )
    result = asyncio.run(router_node(
        {"search_query": "完全未知的查询", "strategy": "auto"},
        pipeline_config=config,
    ))

    assert result["strategy_plan"]["retrieval"] == "sparse"


def test_production_rejects_development_secret(monkeypatch):
    monkeypatch.setattr(settings.AUTH_CONFIG, "secret_key", "change-me-in-production")
    monkeypatch.setattr(settings, "CORS_ORIGINS", ["https://rag.example.com"])

    with pytest.raises(RuntimeError, match="SECRET_KEY"):
        settings.validate_runtime_config("production")


def test_production_rejects_wildcard_cors(monkeypatch):
    monkeypatch.setattr(settings.AUTH_CONFIG, "secret_key", "x" * 32)
    monkeypatch.setattr(settings, "CORS_ORIGINS", ["*"])

    with pytest.raises(RuntimeError, match="CORS_ORIGINS"):
        settings.validate_runtime_config("prod")


def test_development_allows_local_defaults(monkeypatch):
    monkeypatch.setattr(settings.AUTH_CONFIG, "secret_key", "change-me-in-production")
    monkeypatch.setattr(settings, "CORS_ORIGINS", ["*"])

    settings.validate_runtime_config("development")

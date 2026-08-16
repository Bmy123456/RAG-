"""
Modular RAG Pipeline 配置 — 聚合所有模块的策略选择和参数。

所有配置通过 Pydantic 类型化，支持环境变量和 config.key 双模式访问。
"""

from __future__ import annotations

import os
from typing import Literal

from pydantic import ConfigDict, Field, model_validator

from backend.config.settings import _CompatBaseModel


class _PipelineConfig(_CompatBaseModel):
    model_config = ConfigDict(validate_default=True)


class ChunkerPipelineConfig(_PipelineConfig):
    strategy: Literal["fixed", "semantic", "hierarchical", "auto-structured", "markdown", "html", "code", "table"] = Field(
        default_factory=lambda: os.getenv("PIPELINE_CHUNKER", "hierarchical")
    )
    chunk_size: int = Field(default_factory=lambda: int(os.getenv("CHUNK_SIZE", "512")), gt=0)
    chunk_overlap: int = Field(default_factory=lambda: int(os.getenv("CHUNK_OVERLAP", "64")), ge=0)
    parent_chunk_size: int = Field(default_factory=lambda: int(os.getenv("PARENT_CHUNK_SIZE", "2048")), gt=0)

    @model_validator(mode="after")
    def validate_chunk_sizes(self):
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap 必须小于 chunk_size")
        if self.strategy == "hierarchical" and self.parent_chunk_size <= self.chunk_size:
            raise ValueError("层级分块的 parent_chunk_size 必须大于 chunk_size")
        return self


class RewriterPipelineConfig(_PipelineConfig):
    strategy: Literal["llm", "passthrough"] = Field(
        default_factory=lambda: os.getenv("PIPELINE_REWRITER", "llm")
    )
    enabled: bool = Field(
        default_factory=lambda: os.getenv(
            "REWRITE_ENABLED", os.getenv("CONV_REWRITE_ENABLED", "true")
        ).lower() == "true"
    )
    detect_first: bool = Field(
        default_factory=lambda: os.getenv(
            "REWRITE_DETECT", os.getenv("CONV_REWRITE_DETECT", "true")
        ).lower() == "true"
    )


class RetrievalPipelineConfig(_PipelineConfig):
    dense_strategy: Literal["dense"] = Field(default_factory=lambda: os.getenv("PIPELINE_DENSE", "dense"))
    sparse_strategy: Literal["sparse"] = Field(default_factory=lambda: os.getenv("PIPELINE_SPARSE", "sparse"))
    fusion_strategy: Literal["rrf"] = Field(default_factory=lambda: os.getenv("PIPELINE_FUSION", "rrf"))
    initial_top_k: int = Field(default_factory=lambda: int(os.getenv("RETRIEVAL_INITIAL_TOP_K", "20")), gt=0)
    final_top_k: int = Field(default_factory=lambda: int(os.getenv("RETRIEVAL_FINAL_TOP_K", "3")), gt=0)
    query_expansion_enabled: bool = Field(default_factory=lambda: os.getenv("QE_ENABLED", "true").lower() == "true")
    query_expansion_method: Literal["synonym", "hyde", "all"] = Field(
        default_factory=lambda: os.getenv("QE_METHOD", "all")
    )
    parent_child_enabled: bool = Field(
        default_factory=lambda: os.getenv("PARENT_CHILD_ENABLED", "false").lower() == "true"
    )
    neighbor_window: int = Field(default_factory=lambda: int(os.getenv("RETRIEVAL_NEIGHBOR_WINDOW", "1")), ge=0, le=3)
    mmr_lambda: float = Field(default_factory=lambda: float(os.getenv("RETRIEVAL_MMR_LAMBDA", "0.7")), ge=0.0, le=1.0)
    document_top_k: int = Field(default_factory=lambda: int(os.getenv("RETRIEVAL_DOCUMENT_TOP_K", "5")), gt=0)


class RerankerPipelineConfig(_PipelineConfig):
    strategy: Literal[
        "bge-reranker", "cohere", "llm-pointwise", "llm-pairwise",
        "deepseek", "openai", "zhipu", "qwen", "mimo",
    ] = Field(default_factory=lambda: os.getenv("PIPELINE_RERANKER", os.getenv("RERANKER_PROVIDER", "bge-reranker")))
    top_k: int = Field(default_factory=lambda: int(os.getenv("RERANKER_TOP_K", "3")), gt=0)
    score_threshold: float = Field(
        default_factory=lambda: float(os.getenv("RERANKER_SCORE_THRESHOLD", "0.4")), ge=0.0, le=1.0
    )


class GeneratorPipelineConfig(_PipelineConfig):
    strategy: Literal["default"] = Field(default_factory=lambda: os.getenv("PIPELINE_GENERATOR", "default"))
    temperature: float = Field(
        default_factory=lambda: float(os.getenv("LLM_TEMPERATURE", "0.3")), ge=0.0, le=2.0
    )
    max_tokens: int = Field(default_factory=lambda: int(os.getenv("LLM_MAX_TOKENS", "2048")), gt=0)
    citation_style: Literal["inline", "sources", "both"] = "both"


class RouterPipelineConfig(_PipelineConfig):
    """查询路由器配置。"""
    enabled: bool = Field(default_factory=lambda: os.getenv("ROUTER_ENABLED", "true").lower() == "true")
    method: Literal["rule"] = Field(default_factory=lambda: os.getenv("ROUTER_METHOD", "rule"))
    confidence_threshold: float = Field(
        default_factory=lambda: float(os.getenv("ROUTER_CONFIDENCE_THRESHOLD", "0.3")),
        ge=0.0,
        le=1.0,
    )
    default_strategies: dict[str, str] = Field(default_factory=lambda: {
        "retrieval": os.getenv("ROUTER_DEFAULT_RETRIEVAL", "hybrid"),
    })

    @model_validator(mode="after")
    def validate_default_strategy(self):
        retrieval = self.default_strategies.get("retrieval")
        if retrieval not in {"dense", "sparse", "hybrid"}:
            raise ValueError("router.default_strategies.retrieval 必须是 dense、sparse 或 hybrid")
        return self


class RAGPipelineConfig(_PipelineConfig):
    """RAG Pipeline 总配置 — 聚合所有模块的策略选择。"""
    chunker: ChunkerPipelineConfig = Field(default_factory=ChunkerPipelineConfig)
    rewriter: RewriterPipelineConfig = Field(default_factory=RewriterPipelineConfig)
    retrieval: RetrievalPipelineConfig = Field(default_factory=RetrievalPipelineConfig)
    reranker: RerankerPipelineConfig = Field(default_factory=RerankerPipelineConfig)
    generator: GeneratorPipelineConfig = Field(default_factory=GeneratorPipelineConfig)
    router: RouterPipelineConfig = Field(default_factory=RouterPipelineConfig)

    # 全局开关
    enable_logging: bool = True
    enable_monitoring: bool = True

    @model_validator(mode="after")
    def validate_pipeline_compatibility(self):
        if self.retrieval.parent_child_enabled and self.chunker.strategy != "hierarchical":
            raise ValueError("启用父子检索时，分块策略必须为 hierarchical")
        return self

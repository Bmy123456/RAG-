"""
策略注册中心 — Modular RAG 的可插拔策略系统。

每个模块通过抽象基类 (ABC) 定义契约，具体策略实现后注册到模块注册表。
运行时通过 PipelineConfig 选择策略，LangGraph 路由节点动态决定策略计划。

注册新策略：写一个继承 ABC 的类 → 调用 register_xxx() 或直接在注册表中导入。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


# ---------------------------------------------------------------------------
# Parser / Embedding module contracts
# ---------------------------------------------------------------------------

class BaseDocumentParser(ABC):
    @abstractmethod
    def parse(self, file_path: str) -> Any:
        ...

    @property
    @abstractmethod
    def strategy_name(self) -> str:
        ...


_PARSER_REGISTRY: dict[str, type[BaseDocumentParser]] = {}


def register_parser(name: str):
    def decorator(cls: type[BaseDocumentParser]) -> type[BaseDocumentParser]:
        _PARSER_REGISTRY[name] = cls
        return cls
    return decorator


def create_parser(name: str, **kwargs) -> BaseDocumentParser:
    _ensure_strategies_loaded()
    cls = _PARSER_REGISTRY.get(name)
    if cls is None:
        raise ValueError(f"unknown parser strategy: {name}")
    return cls(**kwargs)


def list_parsers() -> list[str]:
    _ensure_strategies_loaded()
    return list(_PARSER_REGISTRY)


class BaseEmbedder(ABC):
    @abstractmethod
    async def embed(self, texts: list[str], use_cache: bool = True) -> Any:
        ...

    @abstractmethod
    async def embed_query(self, query: str, use_cache: bool = True) -> list[float]:
        ...

    @property
    @abstractmethod
    def model_name(self) -> str:
        ...


_EMBEDDER_REGISTRY: dict[str, type[BaseEmbedder]] = {}


def register_embedder(name: str):
    def decorator(cls: type[BaseEmbedder]) -> type[BaseEmbedder]:
        _EMBEDDER_REGISTRY[name] = cls
        return cls
    return decorator


def create_embedder(name: str, **kwargs) -> BaseEmbedder:
    _ensure_strategies_loaded()
    cls = _EMBEDDER_REGISTRY.get(name)
    if cls is None:
        raise ValueError(f"unknown embedding strategy: {name}")
    return cls(**kwargs)


def list_embedders() -> list[str]:
    _ensure_strategies_loaded()
    return list(_EMBEDDER_REGISTRY)


# ============================================================================
# Chunker 模块
# ============================================================================

@dataclass
class ChunkOutput:
    """分块策略统一输出。"""
    text: str
    start_char: int
    end_char: int
    section_title: str | None
    page: int | None


class BaseChunker(ABC):
    """分块器抽象基类。

    所有分块策略（fixed、semantic、hierarchical）必须实现此接口。
    """

    @abstractmethod
    def chunk(self, text: str, pages: list | None = None) -> list[ChunkOutput]:
        """将文本拆分为 chunk 列表。

        参数:
            text:  待分块的原始文本
            pages: 可选的 PageContent 列表（PDF/PPT 等带页码格式）

        返回:
            ChunkOutput 列表
        """
        ...

    @property
    @abstractmethod
    def strategy_name(self) -> str:
        """策略标识（如 "fixed"、"semantic"、"hierarchical"）。"""
        ...


# chunker 注册表
_CHUNKER_REGISTRY: dict[str, type[BaseChunker]] = {}


def register_chunker(name: str):
    """装饰器：注册分块策略。"""
    def decorator(cls: type[BaseChunker]) -> type[BaseChunker]:
        _CHUNKER_REGISTRY[name] = cls
        return cls
    return decorator


def _ensure_strategies_loaded():
    """懒加载：确保所有策略类被导入（触发 @register_xxx 装饰器）。"""
    if not hasattr(_ensure_strategies_loaded, "_done"):
        import backend.utils.text_splitter  # noqa: F401
        import backend.utils.file_parser   # noqa: F401
        import backend.core.retrieval        # noqa: F401
        import backend.core.conversation     # noqa: F401
        import backend.core.generator        # noqa: F401
        import backend.core.embedding        # noqa: F401
        _ensure_strategies_loaded._done = True


def create_chunker(name: str, **kwargs) -> BaseChunker:
    """工厂函数：创建分块器实例。"""
    _ensure_strategies_loaded()
    cls = _CHUNKER_REGISTRY.get(name)
    if cls is None:
        raise ValueError(f"未知的分块策略: {name}，可选: {list(_CHUNKER_REGISTRY.keys())}")
    return cls(**kwargs)


def list_chunkers() -> list[str]:
    _ensure_strategies_loaded()
    return list(_CHUNKER_REGISTRY.keys())


# ============================================================================
# Retrieval Strategy 模块
# ============================================================================


class BaseRetrievalStrategy(ABC):
    """检索策略抽象基类。

    每种子策略（dense、sparse、hybrid）独立实现检索逻辑。
    HybridRetriever 作为编排器组合多个子策略。
    """

    @abstractmethod
    async def search(
        self,
        query: str,
        top_k: int,
        search_filter: Any = None,
        query_embedding: list[float] | None = None,
    ) -> list[Any]:
        """执行检索。

        参数:
            query:           查询文本
            top_k:           返回结果数
            search_filter:   元数据过滤条件（SearchFilter）
            query_embedding: 查询向量（稠密策略需要）

        返回:
            RetrievalResult 列表
        """
        ...

    @property
    @abstractmethod
    def strategy_name(self) -> str:
        """策略标识（如 "dense"、"sparse"）。"""
        ...


# retrieval 策略注册表
_RETRIEVAL_STRATEGY_REGISTRY: dict[str, type[BaseRetrievalStrategy]] = {}


def register_retrieval_strategy(name: str):
    """装饰器：注册检索策略。"""
    def decorator(cls: type[BaseRetrievalStrategy]) -> type[BaseRetrievalStrategy]:
        _RETRIEVAL_STRATEGY_REGISTRY[name] = cls
        return cls
    return decorator


def create_retrieval_strategy(name: str, **kwargs) -> BaseRetrievalStrategy:
    _ensure_strategies_loaded()
    """工厂函数：创建检索策略实例。"""
    cls = _RETRIEVAL_STRATEGY_REGISTRY.get(name)
    if cls is None:
        raise ValueError(
            f"未知的检索策略: {name}，可选: {list(_RETRIEVAL_STRATEGY_REGISTRY.keys())}"
        )
    return cls(**kwargs)


def list_retrieval_strategies() -> list[str]:
    _ensure_strategies_loaded()
    return list(_RETRIEVAL_STRATEGY_REGISTRY.keys())


# ============================================================================
# Query Rewriter 模块
# ============================================================================


class BaseQueryRewriter(ABC):
    """问题改写器抽象基类。"""

    @abstractmethod
    async def rewrite(
        self, query: str, history: list[dict] | None = None,
    ) -> tuple[str, bool]:
        """改写查询。

        返回:
            (改写后的问题, 是否被改写)
        """
        ...

    @property
    @abstractmethod
    def strategy_name(self) -> str:
        ...


_QUERY_REWRITER_REGISTRY: dict[str, type[BaseQueryRewriter]] = {}


def register_query_rewriter(name: str):
    def decorator(cls: type[BaseQueryRewriter]) -> type[BaseQueryRewriter]:
        _QUERY_REWRITER_REGISTRY[name] = cls
        return cls
    return decorator


def create_query_rewriter(name: str, **kwargs) -> BaseQueryRewriter:
    _ensure_strategies_loaded()
    cls = _QUERY_REWRITER_REGISTRY.get(name)
    if cls is None:
        raise ValueError(f"未知的改写策略: {name}")
    return cls(**kwargs)


def list_query_rewriters() -> list[str]:
    _ensure_strategies_loaded()
    return list(_QUERY_REWRITER_REGISTRY.keys())


# ============================================================================
# Generator 模块
# ============================================================================


class BaseGenerator(ABC):
    """回答生成器抽象基类。"""

    @abstractmethod
    async def generate(
        self, question: str, documents: list, history: list[dict] | None = None,
    ) -> Any:
        """生成回答。返回的结果需包含 answer/text, sources, model, token_usage 属性。"""
        ...

    @abstractmethod
    async def generate_stream(
        self, question: str, documents: list, history: list[dict] | None = None,
    ):
        """流式生成回答。yield 文本片段。"""
        ...

    @property
    @abstractmethod
    def model_name(self) -> str: ...

    @property
    @abstractmethod
    def strategy_name(self) -> str: ...


_GENERATOR_REGISTRY: dict[str, type[BaseGenerator]] = {}


def register_generator(name: str):
    def decorator(cls: type[BaseGenerator]) -> type[BaseGenerator]:
        _GENERATOR_REGISTRY[name] = cls
        return cls
    return decorator


def create_generator(name: str, **kwargs) -> BaseGenerator:
    _ensure_strategies_loaded()
    cls = _GENERATOR_REGISTRY.get(name)
    if cls is None:
        raise ValueError(f"未知的生成策略: {name}，可选: {list(_GENERATOR_REGISTRY.keys())}")
    return cls(**kwargs)


def list_generators() -> list[str]:
    _ensure_strategies_loaded()
    return list(_GENERATOR_REGISTRY.keys())

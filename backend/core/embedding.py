"""
Embedding 向量化模块：统一接口封装多种 Embedding 服务。

基于 LangChain Embeddings 抽象，支持：
- 云端 API：OpenAI / DeepSeek / 智谱 / Qwen / MiMo（兼容 OpenAI 协议）
- 本地模型：sentence-transformers / bge-large

特性：
- 批量向量化 + 并行加速
- 向量归一化（余弦相似度场景）
- 内存 + SQLite 磁盘双层缓存
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# 数据类
# ---------------------------------------------------------------------------

@dataclass
class EmbeddingResult:
    """向量化结果"""
    embeddings: list[list[float]]   # 向量列表
    dimensions: int                 # 单个向量维度
    model: str                      # 模型名
    token_count: int                # 总 token 数（如 API 返回）
    cache_hits: int = 0
    generated_count: int = 0


# ===========================================================================
# 缓存层
# ===========================================================================

class EmbeddingCache:
    """双层缓存：内存 dict + SQLite 磁盘。"""

    def __init__(self, config: dict | None = None):
        cfg = config or {}
        self._enabled = cfg.get("enabled", True)
        self._backend = cfg.get("backend", "both")  # memory / disk / both
        self._memory: dict[str, list[float]] = {}
        self._disk_conn: sqlite3.Connection | None = None

        if self._enabled and self._backend in ("disk", "both"):
            from backend.config.settings import DATA_DIR
            db_path = cfg.get("db_path", str(DATA_DIR / "embedding_cache.db"))
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
            self._disk_conn = sqlite3.connect(db_path, check_same_thread=False)
            self._disk_conn.execute(
                "CREATE TABLE IF NOT EXISTS cache "
                "(hash TEXT PRIMARY KEY, embedding TEXT, dimensions INTEGER, model TEXT)"
            )
            self._disk_conn.commit()

    # -- 单条 ---------------------------------------------------------------

    def get(self, text: str, model: str = "") -> list[float] | None:
        h = self._hash(text, model)
        # 内存
        if self._backend in ("memory", "both") and h in self._memory:
            return self._memory[h]
        # 磁盘
        if self._disk_conn:
            row = self._disk_conn.execute(
                "SELECT embedding FROM cache WHERE hash=?", (h,)
            ).fetchone()
            if row:
                emb = json.loads(row[0])
                self._memory[h] = emb  # 回填内存
                return emb
        return None

    def put(self, text: str, embedding: list[float], model: str = ""):
        h = self._hash(text, model)
        if self._backend in ("memory", "both"):
            self._memory[h] = embedding
        if self._disk_conn:
            self._disk_conn.execute(
                "INSERT OR REPLACE INTO cache (hash, embedding, dimensions, model) VALUES (?,?,?,?)",
                (h, json.dumps(embedding), len(embedding), model),
            )
            self._disk_conn.commit()

    # -- 批量 ---------------------------------------------------------------

    def get_batch(self, texts: list[str], model: str = "") -> tuple[list[int], list[list[float]]]:
        """返回 (已缓存的原始索引列表, 对应向量列表)"""
        cached_indices: list[int] = []
        cached_embeddings: list[list[float]] = []
        for i, t in enumerate(texts):
            emb = self.get(t, model)
            if emb is not None:
                cached_indices.append(i)
                cached_embeddings.append(emb)
        return cached_indices, cached_embeddings

    def put_batch(self, texts: list[str], embeddings: list[list[float]], model: str = ""):
        for t, e in zip(texts, embeddings):
            self.put(t, e, model)

    # -- 工具 ---------------------------------------------------------------

    @staticmethod
    def _hash(text: str, model: str) -> str:
        return hashlib.sha256(f"{model}::{text}".encode()).hexdigest()


# ===========================================================================
# SiliconFlow API 直接调用（LangChain wrapper 不兼容）
# ===========================================================================

class _SiliconFlowEmbedding:
    """SiliconFlow API 直接调用，绕过 LangChain wrapper。"""

    def __init__(self, api_key: str, base_url: str, model: str, dimensions: int):
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._dimensions = dimensions

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @property
    def model_name(self) -> str:
        return self._model

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """批量向量化。"""
        import httpx

        url = f"{self._base_url}/embeddings"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        all_embeddings = []
        # 分批处理
        batch_size = 32
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            payload = {
                "model": self._model,
                "input": batch,
            }

            async with httpx.AsyncClient(timeout=60.0) as client:
                resp = await client.post(url, json=payload, headers=headers)
                resp.raise_for_status()
                data = resp.json()

            for item in data["data"]:
                all_embeddings.append(item["embedding"])

        return all_embeddings

    async def embed_query_text(self, query: str) -> list[float]:
        """单条查询向量化。"""
        import httpx

        url = f"{self._base_url}/embeddings"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self._model,
            "input": query,
        }

        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()

        return data["data"][0]["embedding"]


# ===========================================================================
# LangChain Embeddings 适配层
# ===========================================================================

class _LangChainEmbeddingWrapper:
    """将 LangChain Embeddings 实例包装为统一接口。"""

    def __init__(self, lc_embeddings, model_name: str, dims: int, is_local: bool = False):
        self._lc = lc_embeddings
        self._model_name = model_name
        self._dimensions = dims
        self._is_local = is_local

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def is_local(self) -> bool:
        return self._is_local

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """批量向量化（LangChain 接口）。"""
        if not texts:
            return []
        # LangChain embed_documents 是同步的，需要在线程池中运行
        import asyncio
        loop = asyncio.get_event_loop()
        embeddings = await loop.run_in_executor(
            None, self._lc.embed_documents, texts
        )
        return embeddings

    async def embed_query_text(self, query: str) -> list[float]:
        """单条查询向量化（LangChain 接口）。"""
        import asyncio
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, self._lc.embed_query, query
        )


# ===========================================================================
# Provider 工厂
# ===========================================================================

# Provider 名 → (LangChain 类路径, 默认配置)
_PROVIDER_DEFAULTS: dict[str, dict] = {
    "openai": {
        "lc_class": "langchain_openai.OpenAIEmbeddings",
        "default_model": "text-embedding-3-small",
        "default_dimensions": 1536,
        "default_base_url": "https://api.openai.com/v1",
    },
    "deepseek": {
        "lc_class": "langchain_openai.OpenAIEmbeddings",
        "default_model": "deepseek-embed",
        "default_dimensions": 4096,
        "default_base_url": "https://api.deepseek.com/v1",
    },
    "zhipu": {
        "lc_class": "langchain_openai.OpenAIEmbeddings",
        "default_model": "embedding-3",
        "default_dimensions": 2048,
        "default_base_url": "https://open.bigmodel.cn/api/paas/v4",
    },
    "qwen": {
        "lc_class": "langchain_openai.OpenAIEmbeddings",
        "default_model": "text-embedding-v3",
        "default_dimensions": 1024,
        "default_base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    },
    "mimo": {
        "lc_class": "langchain_openai.OpenAIEmbeddings",
        "default_model": "mimo-embed",
        "default_dimensions": 2048,
        "default_base_url": "https://token-plan-cn.xiaomimimo.com/v1",
    },
    "baai": {
        "lc_class": "langchain_community.embeddings.HuggingFaceEmbeddings",
        "default_model": "BAAI/bge-large-zh-v1.5",
        "default_dimensions": 1024,
    },
    "sentence-transformers": {
        "lc_class": "langchain_community.embeddings.HuggingFaceEmbeddings",
        "default_model": "BAAI/bge-large-zh-v1.5",
        "default_dimensions": 1024,
    },
    "bge-large": {
        "lc_class": "langchain_community.embeddings.HuggingFaceEmbeddings",
        "default_model": "BAAI/bge-large-zh-v1.5",
        "default_dimensions": 1024,
    },
}


def _create_langchain_embeddings(provider: str, config: dict) -> _LangChainEmbeddingWrapper:
    """根据 provider 创建 LangChain Embeddings 实例并包装。"""
    provider_key = provider.lower()
    defaults = _PROVIDER_DEFAULTS.get(provider_key)
    if defaults is None:
        raise ValueError(f"不支持的 Embedding 提供者: {provider}，可选: {list(_PROVIDER_DEFAULTS.keys())}")

    lc_class_path = defaults["lc_class"]
    model = config.get("model") or defaults["default_model"]
    dimensions = config.get("dimensions") or defaults["default_dimensions"]

    # 解析 LangChain 类
    module_path, class_name = lc_class_path.rsplit(".", 1)
    import importlib
    module = importlib.import_module(module_path)
    lc_cls = getattr(module, class_name)

    # 根据 provider 类型构建参数
    if lc_class_path == "langchain_openai.OpenAIEmbeddings":
        api_key = config.get("api_key", "")
        base_url = config.get("base_url") or defaults.get("default_base_url", "")
        if not api_key:
            raise ValueError(f"Provider '{provider}' 需要 api_key")

        lc_instance = lc_cls(
            model=model,
            openai_api_key=api_key,
            openai_api_base=base_url,
            check_embedding_ctx_length=False,  # 禁用 tiktoken 预处理，避免与 API 端 tokenizer 冲突
        )
        return _LangChainEmbeddingWrapper(
            lc_embeddings=lc_instance,
            model_name=model,
            dims=dimensions,
            is_local=False,
        )

    elif lc_class_path == "langchain_community.embeddings.HuggingFaceEmbeddings":
        device = config.get("device", "cpu")
        model_kwargs = {"device": device}
        encode_kwargs = {"normalize_embeddings": True}

        # baai 云端模式：如果有 api_key，走 OpenAI 兼容协议
        if provider_key == "baai" and config.get("api_key"):
            from langchain_openai import OpenAIEmbeddings as _OAIEmb
            cloud_base_url = config.get("base_url") or "https://api.siliconflow.cn/v1"
            lc_instance = _OAIEmb(
                model=model,
                openai_api_key=config["api_key"],
                openai_api_base=cloud_base_url,
                check_embedding_ctx_length=False,
            )
            return _LangChainEmbeddingWrapper(
                lc_embeddings=lc_instance,
                model_name=model,
                dims=dimensions,
                is_local=False,
            )

        lc_instance = lc_cls(
            model_name=model,
            model_kwargs=model_kwargs,
            encode_kwargs=encode_kwargs,
        )
        return _LangChainEmbeddingWrapper(
            lc_embeddings=lc_instance,
            model_name=model,
            dims=dimensions,
            is_local=True,
        )

    else:
        raise ValueError(f"未知的 LangChain 类路径: {lc_class_path}")


# ===========================================================================
# 主服务
# ===========================================================================

class EmbeddingService:
    """Embedding 主服务：编排 provider + 缓存 + 归一化。"""

    def __init__(self, provider: str, config: dict, cache_config: dict | None = None):
        """
        参数:
            provider:     提供者名（openai / deepseek / zhipu / qwen / mimo / baai / sentence-transformers / bge-large）
            config:       provider 配置（api_key, base_url, model, dimensions, batch_size, ...）
            cache_config: 缓存配置（enabled, backend, db_path）
        """
        self._provider_name = provider
        self._provider = _create_langchain_embeddings(provider, config)
        self._cache = EmbeddingCache(cache_config)
        self._normalize = config.get("normalize", True)

    # -- 公开方法 -----------------------------------------------------------

    async def embed(self, texts: list[str], use_cache: bool = True) -> EmbeddingResult:
        """批量向量化（带缓存）。

        参数:
            texts:     待向量化的文本列表
            use_cache: 是否使用缓存

        返回:
            EmbeddingResult
        """
        if not texts:
            return EmbeddingResult(embeddings=[], dimensions=self._provider.dimensions,
                                   model=self._provider.model_name, token_count=0)

        model = self._provider.model_name
        embeddings_map: dict[int, list[float]] = {}
        uncached_indices: list[int] = []
        uncached_texts: list[str] = []

        # 1. 查缓存
        if use_cache:
            cached_indices, cached_embs = self._cache.get_batch(texts, model)
            for idx, emb in zip(cached_indices, cached_embs):
                embeddings_map[idx] = emb
            for i in range(len(texts)):
                if i not in embeddings_map:
                    uncached_indices.append(i)
                    uncached_texts.append(texts[i])
        else:
            uncached_indices = list(range(len(texts)))
            uncached_texts = texts

        # 2. 调用 LangChain Embeddings
        if uncached_texts:
            new_embs = await self._provider.embed_texts(uncached_texts)

            # 归一化
            if self._normalize:
                new_embs = [_normalize_vector(e) for e in new_embs]

            # 写入缓存
            if use_cache:
                self._cache.put_batch(uncached_texts, new_embs, model)

            # 合并到结果 map
            for idx, emb in zip(uncached_indices, new_embs):
                embeddings_map[idx] = emb

        # 3. 按原始顺序组装
        ordered_embeddings = [embeddings_map[i] for i in range(len(texts))]

        return EmbeddingResult(
            embeddings=ordered_embeddings,
            dimensions=self._provider.dimensions,
            model=model,
            token_count=0,  # LangChain 不返回 token 数
            cache_hits=len(texts) - len(uncached_texts),
            generated_count=len(uncached_texts),
        )

    async def embed_query(self, query: str, use_cache: bool = True) -> list[float]:
        """单条查询向量化。"""
        result = await self.embed([query], use_cache=use_cache)
        return result.embeddings[0]

    @property
    def dimensions(self) -> int:
        return self._provider.dimensions

    @property
    def model_name(self) -> str:
        return self._provider.model_name


from backend.core.strategy_registry import BaseEmbedder, register_embedder


@register_embedder("default")
class RegisteredEmbeddingService(EmbeddingService, BaseEmbedder):
    """Registry adapter preserving the existing EmbeddingService API."""

    strategy_name = "default"


# ===========================================================================
# 工具函数
# ===========================================================================

def _normalize_vector(vec: list[float]) -> list[float]:
    """L2 归一化"""
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0:
        return vec
    return [x / norm for x in vec]

"""
配置管理：从环境变量加载设置，使用 Pydantic BaseModel 类型化。

所有配置对象同时支持 config["key"] 和 config.key 两种访问方式（向后兼容）。
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field

# 加载 .env
load_dotenv()


# ---------------------------------------------------------------------------
# 配置基类（支持 dict 式访问）
# ---------------------------------------------------------------------------

class _CompatBaseModel(BaseModel):
    """支持 config["key"] 向后兼容的 BaseModel。"""

    def __getitem__(self, key: str):
        try:
            return getattr(self, key)
        except AttributeError:
            raise KeyError(key)

    def get(self, key: str, default=None):
        try:
            return self[key]
        except KeyError:
            return default

    def __contains__(self, key: str):
        return hasattr(self, key)

    def keys(self):
        return self.model_fields.keys()

    def values(self):
        return [getattr(self, k) for k in self.keys()]

    def items(self):
        return [(k, getattr(self, k)) for k in self.keys()]

    def dict(self, **kwargs):
        return self.model_dump(**kwargs)


# ---------------------------------------------------------------------------
# 基础配置
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PARSED_DIR = DATA_DIR / "parsed"
CHROMA_DIR = DATA_DIR / "chroma_db"
EVAL_DIR = DATA_DIR / "evaluation"

# 确保目录存在
for d in (RAW_DIR, PARSED_DIR, CHROMA_DIR, EVAL_DIR):
    d.mkdir(parents=True, exist_ok=True)

# 确保评估测试数据集存在（空文件）
for fname in ("retrieval_test.json", "generation_test.json"):
    fpath = EVAL_DIR / fname
    if not fpath.exists():
        fpath.write_text("[]", encoding="utf-8")


# ---------------------------------------------------------------------------
# 数据库
# ---------------------------------------------------------------------------

class DatabaseConfig(_CompatBaseModel):
    url: str = Field(default_factory=lambda: os.getenv("DATABASE_URL", "") or f"sqlite:///{DATA_DIR / 'rag.db'}")


DATABASE_CONFIG = DatabaseConfig()


# ---------------------------------------------------------------------------
# Provider URL 映射（共享常量）
# ---------------------------------------------------------------------------

PROVIDER_URL_MAP: dict[str, str] = {
    "deepseek": "https://api.deepseek.com/v1",
    "openai": "https://api.openai.com/v1",
    "zhipu": "https://open.bigmodel.cn/api/paas/v4",
    "qwen": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "mimo": "https://token-plan-cn.xiaomimimo.com/v1",
    "ollama": "http://localhost:11434/v1",
    "vllm": "http://localhost:8000/v1",
    "tgi": "http://localhost:8080/v1",
}


# ---------------------------------------------------------------------------
# Embedding 配置
# ---------------------------------------------------------------------------

class EmbeddingConfig(_CompatBaseModel):
    provider: str = Field(default_factory=lambda: os.getenv("EMBEDDING_PROVIDER", "mimo"))
    api_key: str = Field(default_factory=lambda: os.getenv("EMBEDDING_API_KEY", os.getenv("MIMO_API_KEY", os.getenv("DEEPSEEK_API_KEY", ""))))
    base_url: str = Field(default_factory=lambda: os.getenv("EMBEDDING_BASE_URL", "") or "https://token-plan-cn.xiaomimimo.com/v1")
    model: str = Field(default_factory=lambda: os.getenv("EMBEDDING_MODEL", "mimo-embed"))
    dimensions: int = Field(default_factory=lambda: int(os.getenv("EMBEDDING_DIMENSIONS", "2048")))
    device: str = Field(default_factory=lambda: os.getenv("EMBEDDING_DEVICE", "cpu"))
    max_workers: int = Field(default_factory=lambda: int(os.getenv("EMBEDDING_MAX_WORKERS", "4")))
    batch_size: int = Field(default_factory=lambda: int(os.getenv("EMBEDDING_BATCH_SIZE", "32")))
    max_concurrency: int = Field(default_factory=lambda: int(os.getenv("EMBEDDING_MAX_CONCURRENCY", "10")))
    normalize: bool = True


EMBEDDING_CONFIG = EmbeddingConfig()


# ---------------------------------------------------------------------------
# 缓存配置
# ---------------------------------------------------------------------------

class EmbeddingCacheConfig(_CompatBaseModel):
    enabled: bool = Field(default_factory=lambda: os.getenv("CACHE_ENABLED", "true").lower() == "true")
    backend: str = Field(default_factory=lambda: os.getenv("CACHE_BACKEND", "both"))
    db_path: str = Field(default_factory=lambda: str(DATA_DIR / "embedding_cache.db"))


EMBEDDING_CACHE_CONFIG = EmbeddingCacheConfig()


# ---------------------------------------------------------------------------
# LLM 配置
# ---------------------------------------------------------------------------

class LLMConfig(_CompatBaseModel):
    provider: str = Field(default_factory=lambda: os.getenv("LLM_PROVIDER", "mimo"))
    api_key: str = Field(default_factory=lambda: os.getenv("LLM_API_KEY", os.getenv("MIMO_API_KEY", os.getenv("DEEPSEEK_API_KEY", ""))))
    base_url: str = Field(default_factory=lambda: os.getenv("LLM_BASE_URL", "") or "https://token-plan-cn.xiaomimimo.com/v1")
    model: str = Field(default_factory=lambda: os.getenv("LLM_MODEL", "mimo-chat"))
    temperature: float = Field(default_factory=lambda: float(os.getenv("LLM_TEMPERATURE", "0.3")))
    max_tokens: int = Field(default_factory=lambda: int(os.getenv("LLM_MAX_TOKENS", "2048")))


LLM_CONFIG = LLMConfig()


# ---------------------------------------------------------------------------
# Reranker 配置
# ---------------------------------------------------------------------------

class RerankerConfig(_CompatBaseModel):
    provider: str = Field(default_factory=lambda: os.getenv("RERANKER_PROVIDER", "mimo"))
    top_k: int = Field(default_factory=lambda: int(os.getenv("RERANKER_TOP_K", "3")))
    score_threshold: float = Field(default_factory=lambda: float(os.getenv("RERANKER_SCORE_THRESHOLD", "0.4")))
    model: str = Field(default_factory=lambda: os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3"))
    device: str = Field(default_factory=lambda: os.getenv("RERANKER_DEVICE", "cpu"))
    api_key: str = Field(default_factory=lambda: os.getenv("RERANKER_API_KEY", os.getenv("MIMO_API_KEY", os.getenv("DEEPSEEK_API_KEY", ""))))
    base_url: str = Field(default_factory=lambda: os.getenv("RERANKER_BASE_URL", "") or "https://token-plan-cn.xiaomimimo.com/v1")
    llm_provider: str = Field(default_factory=lambda: os.getenv("RERANKER_LLM_PROVIDER", "mimo"))
    max_concurrency: int = Field(default_factory=lambda: int(os.getenv("RERANKER_MAX_CONCURRENCY", "5")))


RERANKER_CONFIG = RerankerConfig()


# ---------------------------------------------------------------------------
# 对话管理配置
# ---------------------------------------------------------------------------

class LLMSubConfig(_CompatBaseModel):
    """对话管理器内部使用的 LLM 子配置。"""
    api_key: str = Field(default_factory=lambda: os.getenv("LLM_API_KEY", os.getenv("MIMO_API_KEY", os.getenv("DEEPSEEK_API_KEY", ""))))
    base_url: str = Field(default_factory=lambda: os.getenv("LLM_BASE_URL", "") or "https://token-plan-cn.xiaomimimo.com/v1")
    model: str = Field(default_factory=lambda: os.getenv("LLM_MODEL", "mimo-chat"))


class ConversationConfig(_CompatBaseModel):
    max_turns: int = Field(default_factory=lambda: int(os.getenv("CONV_MAX_TURNS", "20")))
    max_history_tokens: int = Field(default_factory=lambda: int(os.getenv("CONV_MAX_HISTORY_TOKENS", "2000")))
    rewrite_enabled: bool = Field(default_factory=lambda: os.getenv("CONV_REWRITE_ENABLED", "true").lower() == "true")
    rewrite_detect: bool = Field(default_factory=lambda: os.getenv("CONV_REWRITE_DETECT", "true").lower() == "true")
    storage: str = Field(default_factory=lambda: os.getenv("CONV_STORAGE", "database"))
    db_path: str = Field(default_factory=lambda: str(DATA_DIR / "conversations.db"))
    llm_provider: str = Field(default_factory=lambda: os.getenv("LLM_PROVIDER", "mimo"))
    llm_config: LLMSubConfig = Field(default_factory=LLMSubConfig)


CONVERSATION_CONFIG = ConversationConfig()


# ---------------------------------------------------------------------------
# 生成器配置
# ---------------------------------------------------------------------------

class GeneratorConfig(_CompatBaseModel):
    provider: str = Field(default_factory=lambda: os.getenv("LLM_PROVIDER", "mimo"))
    api_key: str = Field(default_factory=lambda: os.getenv("LLM_API_KEY", os.getenv("MIMO_API_KEY", os.getenv("DEEPSEEK_API_KEY", ""))))
    base_url: str = Field(default_factory=lambda: os.getenv("LLM_BASE_URL", "") or "https://token-plan-cn.xiaomimimo.com/v1")
    model: str = Field(default_factory=lambda: os.getenv("LLM_MODEL", "mimo-chat"))
    temperature: float = Field(default_factory=lambda: float(os.getenv("LLM_TEMPERATURE", "0.3")))
    max_tokens: int = Field(default_factory=lambda: int(os.getenv("LLM_MAX_TOKENS", "2048")))
    max_context_tokens: int | None = None
    max_model_tokens: int = Field(default_factory=lambda: int(os.getenv("LLM_MAX_MODEL_TOKENS", "8192")))
    citation_style: str = "both"


GENERATOR_CONFIG = GeneratorConfig()


# ---------------------------------------------------------------------------
# 向量数据库配置
# ---------------------------------------------------------------------------

class VectorStoreConfig(_CompatBaseModel):
    provider: str = Field(default_factory=lambda: os.getenv("VECTOR_STORE_PROVIDER", "chroma"))
    persist_directory: str = Field(default_factory=lambda: str(CHROMA_DIR))
    collection_mode: str = Field(default_factory=lambda: os.getenv("COLLECTION_MODE", "per-kb"))
    collection_prefix: str = "kb_"
    default_collection: str = "all_docs"
    host: str | None = Field(default_factory=lambda: os.getenv("VECTOR_STORE_HOST", None))
    port: str | None = Field(default_factory=lambda: os.getenv("VECTOR_STORE_PORT", None))


VECTOR_STORE_CONFIG = VectorStoreConfig()


# ---------------------------------------------------------------------------
# 检索配置
# ---------------------------------------------------------------------------

class QueryExpansionConfig(_CompatBaseModel):
    enabled: bool = Field(default_factory=lambda: os.getenv("QE_ENABLED", "true").lower() == "true")
    method: str = Field(default_factory=lambda: os.getenv("QE_METHOD", "all"))
    llm_provider: str = Field(default_factory=lambda: os.getenv("LLM_PROVIDER", "mimo"))
    llm_config: LLMSubConfig = Field(default_factory=LLMSubConfig)


class RetrievalConfig(_CompatBaseModel):
    initial_top_k: int = Field(default_factory=lambda: int(os.getenv("RETRIEVAL_INITIAL_TOP_K", "10")))
    final_top_k: int = Field(default_factory=lambda: int(os.getenv("RETRIEVAL_FINAL_TOP_K", "3")))
    query_expansion: QueryExpansionConfig = Field(default_factory=QueryExpansionConfig)


RETRIEVAL_CONFIG = RetrievalConfig()


# ---------------------------------------------------------------------------
# 认证配置
# ---------------------------------------------------------------------------

class AuthConfig(_CompatBaseModel):
    secret_key: str = Field(default_factory=lambda: os.getenv("SECRET_KEY", "") or "change-me-in-production")
    algorithm: str = "HS256"
    access_token_expire_minutes: int = Field(default_factory=lambda: int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "30")))
    refresh_token_expire_days: int = Field(default_factory=lambda: int(os.getenv("REFRESH_TOKEN_EXPIRE_DAYS", "7")))
    token_blacklist_cleanup_seconds: int = Field(
        default_factory=lambda: int(os.getenv("TOKEN_BLACKLIST_CLEANUP_SECONDS", "300"))
    )


AUTH_CONFIG = AuthConfig()


# ---------------------------------------------------------------------------
# CORS 跨域配置
# ---------------------------------------------------------------------------

# 逗号分隔的允许源列表，开发环境用 "*"，生产环境用具体域名
# 示例: CORS_ORIGINS=http://localhost:5173,https://yourdomain.com
_cors_raw = os.getenv("CORS_ORIGINS", "*")
CORS_ORIGINS: list[str] = (
    ["*"] if _cors_raw == "*" else [o.strip() for o in _cors_raw.split(",") if o.strip()]
)

# ---------------------------------------------------------------------------
# 文档上传
# ---------------------------------------------------------------------------

MAX_UPLOAD_SIZE_MB = int(os.getenv("MAX_UPLOAD_SIZE_MB", "50"))


# ---------------------------------------------------------------------------
# 知识库权限
# ---------------------------------------------------------------------------

ALLOW_PUBLIC_KB = os.getenv("ALLOW_PUBLIC_KB", "true").lower() == "true"
KB_SHARING_ENABLED = os.getenv("KB_SHARING_ENABLED", "false").lower() == "true"


# ---------------------------------------------------------------------------
# 监控与评估
# ---------------------------------------------------------------------------

QA_LOGGING_ENABLED = os.getenv("QA_LOGGING_ENABLED", "true").lower() == "true"


# ---------------------------------------------------------------------------
# 仪表盘告警阈值
# ---------------------------------------------------------------------------

class DashboardThresholds(_CompatBaseModel):
    error_rate_warn: float = Field(default_factory=lambda: float(os.getenv("DASH_ERROR_RATE_WARN", "0.01")))
    empty_retrieval_warn: float = Field(default_factory=lambda: float(os.getenv("DASH_EMPTY_RETRIEVAL_WARN", "0.15")))
    faithfulness_warn: float = Field(default_factory=lambda: float(os.getenv("DASH_FAITHFULNESS_WARN", "0.80")))
    faithfulness_crit: float = Field(default_factory=lambda: float(os.getenv("DASH_FAITHFULNESS_CRIT", "0.60")))
    token_budget_daily: int = Field(default_factory=lambda: int(os.getenv("DASH_TOKEN_BUDGET", "500000")))
    token_budget_warn: float = Field(default_factory=lambda: float(os.getenv("DASH_TOKEN_WARN", "0.80")))
    latency_warn_ms: int = Field(default_factory=lambda: int(os.getenv("DASH_LATENCY_WARN_MS", "10000")))
    dislike_rate_warn: float = Field(default_factory=lambda: float(os.getenv("DASH_DISLIKE_RATE_WARN", "0.30")))


DASHBOARD_THRESHOLDS = DashboardThresholds()


# ---------------------------------------------------------------------------
# Langfuse 监控配置
# ---------------------------------------------------------------------------

class LangfuseConfig(_CompatBaseModel):
    enabled: bool = Field(default_factory=lambda: os.getenv("LANGFUSE_ENABLED", "true").lower() == "true")
    mode: str = Field(default_factory=lambda: os.getenv("LANGFUSE_MODE", "local"))  # "local" / "langfuse"
    public_key: str = Field(default_factory=lambda: os.getenv("LANGFUSE_PUBLIC_KEY", ""))
    secret_key: str = Field(default_factory=lambda: os.getenv("LANGFUSE_SECRET_KEY", ""))
    host: str = Field(default_factory=lambda: os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com"))
    db_path: str = Field(default_factory=lambda: str(DATA_DIR / "langfuse_traces.db"))


LANGFUSE_CONFIG = LangfuseConfig()


# ---------------------------------------------------------------------------
# 告警配置
# ---------------------------------------------------------------------------

class AlertingConfig(_CompatBaseModel):
    # P0: Faithfulness
    p0_faithfulness_threshold: float = Field(default_factory=lambda: float(os.getenv("ALERT_P0_FAITHFULNESS", "0.6")))
    p0_consecutive_count: int = Field(default_factory=lambda: int(os.getenv("ALERT_P0_CONSECUTIVE", "3")))
    # P1: Context Recall
    p1_context_recall_threshold: float = Field(default_factory=lambda: float(os.getenv("ALERT_P1_RECALL", "0.5")))
    # P2: Latency
    p2_latency_p99_ms: float = Field(default_factory=lambda: float(os.getenv("ALERT_P2_LATENCY_MS", "5000")))
    # P3: Token Budget
    p3_daily_budget: int = Field(default_factory=lambda: int(os.getenv("ALERT_P3_DAILY_BUDGET", "500000")))
    p3_warn_ratio: float = Field(default_factory=lambda: float(os.getenv("ALERT_P3_WARN_RATIO", "0.80")))
    # 额外
    error_rate_threshold: float = Field(default_factory=lambda: float(os.getenv("ALERT_ERROR_RATE", "0.05")))
    empty_retrieval_threshold: float = Field(default_factory=lambda: float(os.getenv("ALERT_EMPTY_RETRIEVAL", "0.15")))
    dislike_rate_threshold: float = Field(default_factory=lambda: float(os.getenv("ALERT_DISLIKE_RATE", "0.30")))


ALERTING_CONFIG = AlertingConfig()

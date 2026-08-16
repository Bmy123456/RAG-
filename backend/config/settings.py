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


class RAGCacheConfig(_CompatBaseModel):
    enabled: bool = Field(default_factory=lambda: os.getenv("RAG_CACHE_ENABLED", "true").lower() == "true")
    backend: str = Field(default_factory=lambda: os.getenv("RAG_CACHE_BACKEND", "both"))
    db_path: str = Field(default_factory=lambda: str(DATA_DIR / "rag_cache.db"))
    answer_ttl_seconds: int = Field(default_factory=lambda: int(os.getenv("RAG_ANSWER_CACHE_TTL", "3600")), gt=0)
    retrieval_ttl_seconds: int = Field(default_factory=lambda: int(os.getenv("RAG_RETRIEVAL_CACHE_TTL", "900")), gt=0)


RAG_CACHE_CONFIG = RAGCacheConfig()


class SemanticCacheConfig(_CompatBaseModel):
    enabled: bool = Field(default_factory=lambda: os.getenv("SEMANTIC_CACHE_ENABLED", "true").lower() == "true")
    db_path: str = Field(default_factory=lambda: os.getenv("SEMANTIC_CACHE_DB_PATH", str(DATA_DIR / "semantic_cache.db")))
    threshold: float = Field(default_factory=lambda: float(os.getenv("SEMANTIC_CACHE_THRESHOLD", "0.92")), ge=0.0, le=1.0)
    ttl_seconds: int = Field(default_factory=lambda: int(os.getenv("SEMANTIC_CACHE_TTL_SECONDS", "3600")), gt=0)
    max_candidates: int = Field(default_factory=lambda: int(os.getenv("SEMANTIC_CACHE_MAX_CANDIDATES", "500")), ge=1, le=10000)


SEMANTIC_CACHE_CONFIG = SemanticCacheConfig()


class ObjectStorageConfig(_CompatBaseModel):
    provider: str = Field(default_factory=lambda: os.getenv("OBJECT_STORAGE_PROVIDER", "filesystem"))
    root: str = Field(default_factory=lambda: os.getenv("OBJECT_STORAGE_ROOT", str(RAW_DIR)))
    bucket: str = Field(default_factory=lambda: os.getenv("OBJECT_STORAGE_BUCKET", ""))
    prefix: str = Field(default_factory=lambda: os.getenv("OBJECT_STORAGE_PREFIX", "rag"))
    endpoint_url: str = Field(default_factory=lambda: os.getenv("OBJECT_STORAGE_ENDPOINT", ""))
    region: str = Field(default_factory=lambda: os.getenv("OBJECT_STORAGE_REGION", ""))
    access_key: str = Field(default_factory=lambda: os.getenv("OBJECT_STORAGE_ACCESS_KEY", ""))
    secret_key: str = Field(default_factory=lambda: os.getenv("OBJECT_STORAGE_SECRET_KEY", ""))
    secure: bool = Field(default_factory=lambda: os.getenv("OBJECT_STORAGE_SECURE", "true").lower() == "true")


OBJECT_STORAGE_CONFIG = ObjectStorageConfig()


class AgenticRAGConfig(_CompatBaseModel):
    enabled: bool = Field(default_factory=lambda: os.getenv("AGENTIC_RAG_ENABLED", "true").lower() == "true")
    max_rounds: int = Field(default_factory=lambda: int(os.getenv("AGENT_MAX_ROUNDS", "4")), ge=1, le=10)
    max_tool_calls: int = Field(default_factory=lambda: int(os.getenv("AGENT_MAX_TOOL_CALLS", "6")), ge=1, le=20)
    timeout_seconds: int = Field(default_factory=lambda: int(os.getenv("AGENT_TIMEOUT_SECONDS", "45")), ge=5, le=300)
    web_search_enabled: bool = Field(default_factory=lambda: os.getenv("WEB_SEARCH_ENABLED", "false").lower() == "true")
    code_interpreter_enabled: bool = Field(default_factory=lambda: os.getenv("CODE_INTERPRETER_ENABLED", "false").lower() == "true")
    tavily_api_key: str = Field(default_factory=lambda: os.getenv("TAVILY_API_KEY", ""))
    web_search_timeout_seconds: int = Field(default_factory=lambda: int(os.getenv("WEB_SEARCH_TIMEOUT_SECONDS", "8")), ge=1, le=30)
    web_search_max_results: int = Field(default_factory=lambda: int(os.getenv("WEB_SEARCH_MAX_RESULTS", "5")), ge=1, le=5)
    e2b_api_key: str = Field(default_factory=lambda: os.getenv("E2B_API_KEY", ""))
    e2b_template_id: str = Field(default_factory=lambda: os.getenv("E2B_TEMPLATE_ID", ""))
    code_interpreter_timeout_seconds: int = Field(default_factory=lambda: int(os.getenv("CODE_INTERPRETER_TIMEOUT_SECONDS", "10")), ge=1, le=30)
    code_interpreter_max_code_chars: int = Field(default_factory=lambda: int(os.getenv("CODE_INTERPRETER_MAX_CODE_CHARS", "12000")), ge=100)
    code_interpreter_max_input_chars: int = Field(default_factory=lambda: int(os.getenv("CODE_INTERPRETER_MAX_INPUT_CHARS", "20000")), ge=100)
    code_interpreter_max_output_chars: int = Field(default_factory=lambda: int(os.getenv("CODE_INTERPRETER_MAX_OUTPUT_CHARS", "16000")), ge=100)


AGENTIC_RAG_CONFIG = AgenticRAGConfig()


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


def validate_runtime_config(environment: str | None = None) -> None:
    """Fail closed when production starts with development security defaults."""
    active_environment = (environment or os.getenv("ENVIRONMENT", "development")).strip().lower()
    if active_environment not in {"production", "prod"}:
        return
    if AUTH_CONFIG.secret_key in {"", "change-me-in-production"} or len(AUTH_CONFIG.secret_key) < 32:
        raise RuntimeError("SECRET_KEY must be a unique value of at least 32 characters in production")
    if CORS_ORIGINS == ["*"]:
        raise RuntimeError("CORS_ORIGINS must explicitly list trusted origins in production")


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

DOCUMENT_SYNC_ENABLED = os.getenv("DOCUMENT_SYNC_ENABLED", "true").lower() == "true"
DOCUMENT_SYNC_ALLOWED_ROOTS = [
    item.strip() for item in os.getenv("DOCUMENT_SYNC_ALLOWED_ROOTS", str(RAW_DIR)).split(",") if item.strip()
]
DOCUMENT_SYNC_SCAN_INTERVAL_SECONDS = int(os.getenv("DOCUMENT_SYNC_SCAN_INTERVAL_SECONDS", "300"))
DOCUMENT_SYNC_WEBHOOK_MAX_AGE_SECONDS = int(os.getenv("DOCUMENT_SYNC_WEBHOOK_MAX_AGE_SECONDS", "300"))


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
# Langfuse 监控配置
# ---------------------------------------------------------------------------

class LangfuseConfig(_CompatBaseModel):
    enabled: bool = Field(default_factory=lambda: os.getenv("LANGFUSE_ENABLED", "true").lower() == "true")
    public_key: str = Field(default_factory=lambda: os.getenv("LANGFUSE_PUBLIC_KEY", ""))
    secret_key: str = Field(default_factory=lambda: os.getenv("LANGFUSE_SECRET_KEY", ""))
    host: str = Field(default_factory=lambda: os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com"))


LANGFUSE_CONFIG = LangfuseConfig()


class ObservabilityConfig(_CompatBaseModel):
    enabled: bool = Field(default_factory=lambda: os.getenv("OTEL_ENABLED", "true").lower() == "true")
    required: bool = Field(default_factory=lambda: os.getenv("OTEL_REQUIRED", "false").lower() == "true")
    service_name: str = Field(default_factory=lambda: os.getenv("OTEL_SERVICE_NAME", "rag-api"))
    environment: str = Field(default_factory=lambda: os.getenv("ENVIRONMENT", "development"))
    hash_key: str = Field(default_factory=lambda: os.getenv("OBSERVABILITY_HASH_KEY", ""))
    encryption_key: str = Field(default_factory=lambda: os.getenv("OBSERVABILITY_ENCRYPTION_KEY", ""))
    log_level: str = Field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))
    sensitive_retention_days: int = Field(default_factory=lambda: int(os.getenv("OBSERVABILITY_SENSITIVE_RETENTION_DAYS", "30")), ge=1)
    summary_retention_days: int = Field(default_factory=lambda: int(os.getenv("OBSERVABILITY_SUMMARY_RETENTION_DAYS", "90")), ge=1)
    grafana_url: str = Field(default_factory=lambda: os.getenv("GRAFANA_PUBLIC_URL", "http://localhost:3000"))


OBSERVABILITY_CONFIG = ObservabilityConfig()


class TaskConfig(_CompatBaseModel):
    enabled: bool = Field(default_factory=lambda: os.getenv("CELERY_ENABLED", "false").lower() == "true")
    broker_url: str = Field(default_factory=lambda: os.getenv("CELERY_BROKER_URL", "redis://localhost:6379/1"))
    result_backend: str = Field(default_factory=lambda: os.getenv("CELERY_RESULT_BACKEND", "redis://localhost:6379/2"))
    always_eager: bool = Field(default_factory=lambda: os.getenv("CELERY_TASK_ALWAYS_EAGER", "false").lower() == "true")
    ingestion_queue: str = Field(default_factory=lambda: os.getenv("CELERY_INGESTION_QUEUE", "ingestion"))
    evaluation_queue: str = Field(default_factory=lambda: os.getenv("CELERY_EVALUATION_QUEUE", "evaluation"))
    maintenance_queue: str = Field(default_factory=lambda: os.getenv("CELERY_MAINTENANCE_QUEUE", "maintenance"))


TASK_CONFIG = TaskConfig()


# ---------------------------------------------------------------------------
# 业务可观测告警阈值（基础设施告警仍由 Prometheus/Alertmanager 管理）
# ---------------------------------------------------------------------------

class ObservabilityAlertThresholds(_CompatBaseModel):
    error_rate: float = Field(default_factory=lambda: float(os.getenv("ALERT_ERROR_RATE", "0.05")))
    empty_retrieval_rate: float = Field(default_factory=lambda: float(os.getenv("ALERT_EMPTY_RETRIEVAL", "0.15")))
    faithfulness_warning: float = Field(default_factory=lambda: float(os.getenv("ALERT_FAITHFULNESS_WARN", "0.80")))
    faithfulness_critical: float = Field(default_factory=lambda: float(os.getenv("ALERT_FAITHFULNESS_CRIT", "0.60")))
    p95_latency_ms: float = Field(default_factory=lambda: float(os.getenv("ALERT_P95_LATENCY_MS", "10000")))
    daily_token_budget: int = Field(default_factory=lambda: int(os.getenv("ALERT_DAILY_TOKEN_BUDGET", "500000")))
    token_warning_ratio: float = Field(default_factory=lambda: float(os.getenv("ALERT_TOKEN_WARNING_RATIO", "0.80")))
    dislike_rate: float = Field(default_factory=lambda: float(os.getenv("ALERT_DISLIKE_RATE", "0.30")))
    minimum_feedback_count: int = Field(default_factory=lambda: int(os.getenv("ALERT_MIN_FEEDBACK_COUNT", "5")))
    pending_feedback: int = Field(default_factory=lambda: int(os.getenv("ALERT_PENDING_FEEDBACK", "20")))


OBSERVABILITY_ALERT_THRESHOLDS = ObservabilityAlertThresholds()

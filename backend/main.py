"""
FastAPI 入口：注册路由、中间件、启动初始化。

在 lifespan 中初始化所有 RAG 组件并挂载到 app.state，
替代 chat.py 中的全局单例模式。
"""

from __future__ import annotations

import traceback
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse

from backend.config.settings import CORS_ORIGINS
from backend.db.session import init_db
from backend.api.knowledge_base import router as kb_router
from backend.api.chat import router as chat_router
from backend.api.evaluation import router as eval_router
from backend.api.auth import router as auth_router
from backend.api.admin import router as admin_router
from backend.api.dashboard import router as dashboard_router
from backend.api.monitoring import router as monitoring_router
from backend.middleware.metrics import MetricsMiddleware
from backend.utils.logger import get_logger
import backend.models  # noqa: F401  # 确保所有 ORM 表注册

logger = get_logger(__name__)

STATIC_DIR = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期：启动时初始化数据库和 RAG 组件。"""
    # 初始化数据库
    init_db()

    # ── 初始化 RAG 组件 ──────────────────────────────────
    from backend.config.settings import (
        EMBEDDING_CONFIG, EMBEDDING_CACHE_CONFIG,
        VECTOR_STORE_CONFIG, RERANKER_CONFIG,
        RETRIEVAL_CONFIG, CONVERSATION_CONFIG, GENERATOR_CONFIG,
    )
    from backend.core.embedding import EmbeddingService
    from backend.core.vector_store import create_vector_store
    from backend.core.retrieval import HybridRetriever
    from backend.core.reranker import create_reranker
    from backend.core.generator import AnswerGenerator
    from backend.core.conversation import ConversationManager
    from backend.core.rag_graph import build_rag_graph
    from backend.db.session import SessionLocal

    # Embedding 服务
    embedding_svc = EmbeddingService(
        provider=EMBEDDING_CONFIG["provider"],
        config=EMBEDDING_CONFIG,
        cache_config=EMBEDDING_CACHE_CONFIG,
    )

    # 向量存储
    vector_store = create_vector_store(
        VECTOR_STORE_CONFIG["provider"], VECTOR_STORE_CONFIG,
    )

    # 混合检索器
    retriever = HybridRetriever(
        vector_store=vector_store,
        embedding_service=embedding_svc,
        config={
            "initial_top_k": RETRIEVAL_CONFIG["initial_top_k"],
            "final_top_k": RETRIEVAL_CONFIG["final_top_k"],
            "bm25_db_session_factory": SessionLocal,
            "query_expansion": RETRIEVAL_CONFIG.get("query_expansion", {}),
        },
    )

    # 重排序器
    reranker = create_reranker(RERANKER_CONFIG["provider"], RERANKER_CONFIG)

    # 回答生成器
    generator = AnswerGenerator(GENERATOR_CONFIG)

    # 对话管理器
    conv_mgr = ConversationManager(CONVERSATION_CONFIG)

    # 构建 LangGraph RAG 工作流图
    rag_graph = build_rag_graph({
        "conversation_manager": conv_mgr,
        "retriever": retriever,
        "reranker": reranker,
        "generator": generator,
    })

    # 挂载到 app.state（路由通过 request.app.state 访问）
    app.state.embedding_service = embedding_svc
    app.state.vector_store = vector_store
    app.state.retriever = retriever
    app.state.reranker = reranker
    app.state.generator = generator
    app.state.conversation_manager = conv_mgr
    app.state.rag_graph = rag_graph

    yield


app = FastAPI(
    title="RAG 智能问答系统",
    description="基于检索增强生成的多用户知识库问答系统",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS 中间件（通过环境变量 CORS_ORIGINS 配置，默认 "*" 兼容开发模式）
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True if CORS_ORIGINS != ["*"] else False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Security Headers 中间件（注入基本安全响应头）
@app.middleware("http")
async def security_headers_middleware(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-XSS-Protection"] = "1; mode=block"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    return response

# 全局异常处理器：将未捕获异常转为安全 JSON 响应，避免泄露内部细节
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(
        "未处理的异常 | %s %s | %s: %s\n%s",
        request.method, request.url.path,
        type(exc).__name__, str(exc),
        traceback.format_exc()[-2000:],
    )
    return JSONResponse(
        status_code=500,
        content={"detail": "服务器内部错误，请稍后重试"},
    )

# HTTP 请求指标中间件
app.add_middleware(MetricsMiddleware)

# 注册路由
app.include_router(auth_router)
app.include_router(kb_router)
app.include_router(chat_router)
app.include_router(eval_router)
app.include_router(admin_router)
app.include_router(dashboard_router)
app.include_router(monitoring_router)


@app.get("/api/health")
def health_check():
    return {"status": "ok"}


# 托管前端静态文件（生产模式）
if STATIC_DIR.exists():
    app.mount("/assets", StaticFiles(directory=STATIC_DIR / "assets"), name="static-assets")

    @app.get("/{full_path:path}")
    async def serve_spa(full_path: str):
        """SPA 回退：非 API 路径统一返回 index.html。"""
        file_path = STATIC_DIR / full_path
        if file_path.is_file():
            return FileResponse(file_path)
        return FileResponse(STATIC_DIR / "index.html")

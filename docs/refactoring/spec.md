# LangChain + LangGraph 重构规格说明书

> **状态**: ✅ 已完成

## 1. 项目背景

当前 RAG 智能问答系统采用手工编排的模块化单体架构，核心管线（检索→重排序→生成）在 `backend/api/chat.py` 路由函数中线性编排。随着功能增长，存在以下问题：

- **chat.py 职责过重**：权限校验、会话管理、问题改写、检索、重排序、生成、日志记录全部耦合在一个 523 行的路由函数中
- **全局单例模式**：6 个组件通过 `global` 变量管理，无法依赖注入、单元测试困难
- **配置无类型约束**：所有配置都是 `dict[str, Any]`，运行时才暴露类型错误
- **缺乏编排抽象**：RAG 管线是硬编码的线性流程，无法轻松添加条件分支、并行节点或回退逻辑

## 2. 重构目标

1. 用 **LangChain** 替换底层组件抽象（LLM / Embedding / VectorStore / Retriever / Reranker）
2. 用 **LangGraph** 将 RAG 管线重构为有状态图工作流
3. 简化 API 层，chat.py 从 ~500 行缩减到 ~100 行
4. 将全局单例改为 FastAPI 依赖注入
5. 配置类型化为 Pydantic BaseModel
6. **保持所有外部接口不变**（REST API、SSE 协议、数据库结构），前端零改动

## 3. 现有架构分析

### 3.1 核心模块清单

| 模块 | 文件 | 行数 | 职责 |
|------|------|------|------|
| Embedding | `backend/core/embedding.py` | 533 | 多 Provider 嵌入 + 双层缓存 + 归一化 |
| Generator | `backend/core/generator.py` | 488 | LLM 生成 + 上下文窗口管理 + 引用解析 |
| Reranker | `backend/core/reranker.py` | 597 | 4 种重排序策略 + 工厂模式 |
| VectorStore | `backend/core/vector_store.py` | 502 | ChromaDB 抽象 + per-kb collection |
| Retrieval | `backend/core/retrieval.py` | 754 | 混合检索 + BM25 + 查询扩展 + RRF 融合 |
| Conversation | `backend/core/conversation.py` | 527 | 多轮对话 + 问题改写 + 历史截断 |
| Chat API | `backend/api/chat.py` | 523 | RAG 编排入口 + SSE 流式 |
| Settings | `backend/config/settings.py` | 255 | 全部配置（dict 格式） |
| Main | `backend/main.py` | 79 | FastAPI 入口 + 路由注册 |

### 3.2 当前 RAG 编排流程（chat.py）

```
用户请求 → 权限校验 → 会话管理 → 问题改写 → 检索 → 重排序 → 生成 → 日志记录
```

全部在一个 `async def chat()` 函数中线性执行，流式/非流式分支逻辑大量重复。

### 3.3 外部服务交互

| 服务 | 使用模块 | 协议 |
|------|----------|------|
| LLM Chat API | generator, retrieval(HyDE), reranker, conversation(rewriter) | AsyncOpenAI (OpenAI 兼容) |
| Embedding API | embedding | AsyncOpenAI.embeddings |
| ChromaDB | vector_store | chromadb SDK |
| BM25 | retrieval | rank_bm25 + pickle/SQLite |
| SiliconFlow Rerank | reranker(BgeReranker 云端) | aiohttp HTTP |
| Cohere API | reranker(CohereReranker) | cohere SDK |
| sentence-transformers | embedding(本地), reranker(本地) | 本地推理 |

### 3.4 关键发现

1. **所有 LLM/Embedding 调用都走 OpenAI 兼容协议**，可直接用 `ChatOpenAI` / `OpenAIEmbeddings` 替换
2. **向量库已有清晰的抽象接口** (`BaseVectorStore`)，可适配 LangChain `VectorStore`
3. **BM25 是自实现的**，需保留或替换为 LangChain `BM25Retriever`
4. **file_parser.py 有 OCR/EML 等特殊格式**，LangChain 无对应，必须保留自定义实现
5. **SSE 协议有严格的前端约定**：`data: [SOURCES]{json}`、`data: [DONE]`、`X-Session-Id` 响应头

## 4. LangChain 组件映射

### 4.1 Embedding 映射

| 现有实现 | LangChain 替换 |
|----------|----------------|
| `_OpenAICompatibleEmbedding` (6 个子类) | `langchain_openai.OpenAIEmbeddings` |
| `SentenceTransformerEmbedding` | `langchain_community.embeddings.HuggingFaceEmbeddings` |
| `BAAIEmbedding` (本地/云端双模式) | 条件切换 `HuggingFaceEmbeddings` / `OpenAIEmbeddings` |
| `EmbeddingService` (主服务外壳) | **保留**，内部委托给 LangChain |
| `EmbeddingCache` (内存+SQLite) | **保留**（LangChain 不内置） |
| `_normalize_vector()` | **保留**（LangChain 不内置 L2 归一化） |

### 4.2 LLM 映射

| 现有实现 | LangChain 替换 |
|----------|----------------|
| `AsyncOpenAI` 直接调用 | `langchain_openai.ChatOpenAI` |
| `build_messages()` 手动构建 | `ChatPromptTemplate.from_messages()` |
| `ContextWindowManager` | **保留**（LangChain 不内置上下文窗口管理） |
| `AnswerGenerator.generate()` | `ChatOpenAI.ainvoke()` |
| `AnswerGenerator.generate_stream()` | `ChatOpenAI.astream()` |
| `parse_cited_sources()` | **保留**（业务逻辑） |
| `post_process_answer()` | **保留**（业务逻辑） |

### 4.3 Reranker 映射

| 现有实现 | LangChain 替换 |
|----------|----------------|
| `BgeReranker` 本地模式 | `langchain.retrievers.document_compressors.CrossEncoderReranker` |
| `BgeReranker` 云端模式 | 保留自定义（SiliconFlow API 无 LangChain 集成） |
| `CohereReranker` | `langchain_cohere.CohereRerank` |
| `LLMPointwiseReranker` | **保留自定义**（LangChain 无内置） |
| `LLMPairwiseReranker` | **保留自定义**（LangChain 无内置） |
| `RerankInput` / `RerankResult` 数据类 | **保留** |

### 4.4 VectorStore 映射

| 现有实现 | LangChain 替换 |
|----------|----------------|
| `ChromaVectorStore` (自定义封装) | `langchain_chroma.Chroma` |
| `BaseVectorStore` 抽象接口 | **保留**，作为 LangChain Chroma 的包装 |
| per-kb collection 模式 | **保留**（LangChain Chroma 支持 `collection_name` 参数） |
| `SearchFilter` / `SearchResult` | **保留** |

### 4.5 不变的模块

| 模块 | 原因 |
|------|------|
| `backend/utils/file_parser.py` | OCR/EML 等特殊格式，LangChain 无对应 |
| `backend/utils/text_splitter.py` | 语义/层级分块策略是自定义的 |
| `backend/core/conversation.py` | 对话存储 + 问题改写逻辑独立，无需替换 |
| `backend/core/retrieval.py` | 内部逻辑保持不变，仅被 LangGraph 调用 |
| `backend/models/` | ORM 模型不变 |
| `backend/db/` | 数据库操作不变 |
| `backend/api/` 其他路由 | 不涉及 RAG 管线 |
| `frontend/` | API 接口兼容，零改动 |

## 5. LangGraph 工作流设计

### 5.1 图状态定义

```python
class RAGState(TypedDict):
    # 输入
    question: str
    session_id: str | None
    kb_id: int | None
    user_id: int
    strategy: str           # dense / sparse / hybrid
    top_k: int | None
    stream: bool

    # 中间状态
    search_query: str       # 改写后的检索查询
    rewritten: bool         # 是否经过改写
    retrieved_docs: list    # 检索结果
    reranked_docs: list     # 重排序结果
    history: list           # 对话历史

    # 输出
    answer: str
    sources: list
    model: str
    token_usage: dict

    # 指标
    retrieval_ms: int
    rerank_ms: int
    generation_ms: int
    faithfulness_score: float | None
    utilization_rate: float | None
    hallucination_rate: float | None
```

### 5.2 图节点

| 节点 | 输入 | 输出 | 调用的现有组件 |
|------|------|------|----------------|
| `rewrite` | question, session_id | search_query, rewritten, history | `ConversationManager.process_query()` |
| `retrieve` | search_query, kb_id, strategy | retrieved_docs, retrieval_ms | `HybridRetriever.retrieve()` |
| `rerank` | search_query, retrieved_docs, top_k | reranked_docs, rerank_ms | `BaseReranker.rerank()` |
| `generate` | original_query, reranked_docs, history | answer, sources, model, token_usage, generation_ms | `AnswerGenerator.generate()` / `generate_stream()` |
| `log` | 全部状态 | (持久化日志) | `QueryLogger.log()` |

### 5.3 图边

```
START → rewrite → retrieve → rerank → generate → log → END
```

### 5.4 流式支持

通过 LangGraph 的 `astream_events` 实现 SSE 流式输出：

```python
async for event in graph.astream_events(state, version="v2"):
    if event["event"] == "on_chat_model_stream":
        yield f"data: {event['data']['chunk'].content}\n\n"
```

## 6. API 层改造

### 6.1 chat.py 简化

**改造前** (~523 行):
- 权限校验 + 会话管理 + 问题改写 + 检索 + 重排序 + 生成 + 日志，全部耦合

**改造后** (~100 行):
- 权限校验（保留）
- 构建初始 `RAGState`
- 调用 `rag_graph.ainvoke()` 或 `rag_graph.astream_events()`
- 返回结果

### 6.2 依赖注入

```python
# main.py 启动时初始化
@app.on_event("startup")
async def startup():
    app.state.rag_graph = build_rag_graph(...)
    app.state.conversation_manager = ConversationManager(...)

# chat.py 路由中使用
@router.post("")
async def chat(data: ChatRequest, request: Request, ...):
    graph = request.app.state.rag_graph
    ...
```

## 7. 配置类型化

```python
from pydantic import BaseModel

class EmbeddingConfig(BaseModel):
    provider: str = "mimo"
    api_key: str = ""
    base_url: str = ""
    model: str = "mimo-embed"
    dimensions: int = 2048
    batch_size: int = 32
    # ...

class LLMConfig(BaseModel):
    provider: str = "mimo"
    api_key: str = ""
    base_url: str = ""
    model: str = "mimo-chat"
    temperature: float = 0.3
    max_tokens: int = 2048
    # ...
```

环境变量加载逻辑不变，只是输出从 `dict` 变为 Pydantic model。

## 8. 依赖变更

### 新增

```
langchain>=0.3,<0.4
langchain-openai>=0.2,<0.3
langchain-community>=0.3,<0.4
langchain-chroma>=0.2,<0.3
langchain-cohere>=0.3,<0.4
langgraph>=0.2,<0.3
```

### 保留不变

```
openai, chromadb, sentence-transformers, rank_bm25, jieba, tiktoken, cohere, aiohttp, ...
```

## 9. 接口兼容性约束

| 接口 | 约束 |
|------|------|
| REST API 路径 | 不变 |
| 请求/响应 JSON 格式 | 不变 |
| SSE 协议 | `data: {token}`, `data: [SOURCES]{json}`, `data: [DONE]`, `X-Session-Id` 响应头 |
| 数据库 schema | 不变 |
| 环境变量名 | 不变 |
| 前端代码 | 零改动 |

## 10. 风险与缓解

| 风险 | 缓解 |
|------|------|
| LangChain 版本更新 API 变化 | 锁定版本范围 `>=0.3,<0.4` |
| LangGraph 流式与 SSE 协议不兼容 | 在 `stream_from_graph()` 中做协议转换 |
| LangChain Chroma 封装丢失自定义功能 | 保留 `ChromaVectorStore` 外壳，混合使用 |
| 性能回退 | 关键路径（embedding cache、BM25）保留自定义实现 |
| file_parser 特殊格式无 LangChain 对应 | 保留自定义解析器 |

# LangChain + LangGraph 重构实施计划

## 总体策略

采用**渐进式替换**策略：先替换底层组件（Phase 1-2），再构建 LangGraph 编排层（Phase 3），然后简化 API 层（Phase 4），最后优化配置和文档（Phase 5）。每个 Phase 独立可测试，可分阶段合并。

---

## Phase 1: 替换底层组件为 LangChain

### 1.1 重构 `backend/core/embedding.py`

**目标**: 内部实现替换为 LangChain Embeddings，`EmbeddingService` 公共 API 不变

**变更内容**:
- `_create_provider()` 工厂：返回 LangChain `Embeddings` 实例
  - OpenAI 兼容 Provider (openai/deepseek/zhipu/qwen/mimo) → `OpenAIEmbeddings(model=..., base_url=..., api_key=...)`
  - sentence-transformers/bge-large → `HuggingFaceEmbeddings(model_name=..., model_kwargs={"device": ...})`
  - baai (本地) → `HuggingFaceEmbeddings`；baai (云端) → `OpenAIEmbeddings`
- `EmbeddingService.embed()` 内部：
  - 调用 `langchain_embeddings.embed_documents(texts)` 替代 `provider.embed(texts)`
  - 保留缓存逻辑 (`EmbeddingCache`)
  - 保留归一化逻辑 (`_normalize_vector`)
- `EmbeddingService.embed_query()` 内部：
  - 调用 `langchain_embeddings.embed_query(query)` 替代 `provider.embed([query])`
- 保留 `EmbeddingResult` 数据类（上游依赖）
- 保留 `EmbeddingCache` 类（LangChain 不内置）
- 删除所有 `_OpenAICompatibleEmbedding` 子类（`OpenAIEmbedding`, `DeepSeekEmbedding`, `ZhipuEmbedding`, `QwenEmbedding`, `MiMoEmbedding`）
- 删除 `SentenceTransformerEmbedding` 类
- 删除 `BAAIEmbedding` 类
- 删除 `BaseEmbeddingProvider` 抽象基类

**不变更**:
- `EmbeddingService.__init__` 签名 `(provider, config, cache_config)`
- `EmbeddingService.embed()` 签名 `(texts, use_cache) -> EmbeddingResult`
- `EmbeddingService.embed_query()` 签名 `(query, use_cache) -> list[float]`
- `EmbeddingService.dimensions` / `model_name` 属性
- `EmbeddingResult` 数据类
- `EmbeddingCache` 类
- `_normalize_vector()` 函数

### 1.2 重构 `backend/core/generator.py`

**目标**: 内部 LLM 调用替换为 `ChatOpenAI`，保留业务逻辑

**变更内容**:
- `AnswerGenerator.__init__` 内部：
  - 创建 `ChatOpenAI(model=..., base_url=..., api_key=..., temperature=..., max_tokens=...)` 替代 `AsyncOpenAI`
  - 使用 `ChatPromptTemplate.from_messages()` 替代 `build_messages()` 手动构建
- `AnswerGenerator.generate()` 内部：
  - `context, sources = self._context_manager.build_context(documents)` （不变）
  - `prompt = self._prompt_template.format(context=context, history_section=..., question=question)` （不变）
  - `response = await self._llm.ainvoke([SystemMessage(prompt), HumanMessage(question)])` 替代 `self._client.chat.completions.create()`
  - `answer = response.content` 替代 `resp.choices[0].message.content`
  - `usage = {"prompt": response.usage_metadata.input_tokens, ...}` 替代 `resp.usage`
- `AnswerGenerator.generate_stream()` 内部：
  - `async for chunk in self._llm.astream([...]):` 替代 `self._client.chat.completions.create(stream=True)`
  - `chunk.content` 替代 `chunk.choices[0].delta.content`
- 保留 `ContextWindowManager` 类
- 保留 `build_messages()` 函数（供 Prompt 模板构建使用）
- 保留 `parse_cited_sources()` 函数
- 保留 `post_process_answer()` / `_tokenize_context()` 函数
- 保留 `Source` / `GenerationResult` 数据类
- 保留 `DEFAULT_PROMPT` / `CONTEXT_ITEM_TEMPLATE` / `HISTORY_TEMPLATE` 常量

**不变更**:
- `AnswerGenerator` 的公共 API (`generate`, `generate_stream`, `model_name`, `context_limit`)

### 1.3 重构 `backend/core/reranker.py`

**目标**: `BgeReranker` 本地模式和 `CohereReranker` 替换为 LangChain 实现

**变更内容**:
- `BgeReranker` 本地模式内部：
  - 使用 `langchain_community.cross_encoder.CrossEncoderReranker` + `sentence_transformers.CrossEncoder`
  - 或直接保留 `CrossEncoder` 调用（LangChain 封装没有显著优势）
  - **决策**: 保留现有 `_local_rerank` 实现（直接用 CrossEncoder 更简洁）
- `BgeReranker` 云端模式：保留自定义 `aiohttp` 调用（SiliconFlow API 无 LangChain 集成）
- `CohereReranker` 内部：
  - 使用 `langchain_cohere.CohereRerank` 替代 `cohere.AsyncClient`
  - `compressor.compress_documents()` 替代 `client.rerank()`
- `LLMPointwiseReranker`：保留自定义（LangChain 无内置 LLM 逐点评分）
- `LLMPairwiseReranker`：保留自定义（LangChain 无内置 LLM 成对比较）

**不变更**:
- `BaseReranker` 抽象基类
- `RerankInput` / `RerankResult` 数据类
- `create_reranker()` 工厂函数签名
- 所有 reranker 的公共 API (`rerank`, `model_name`)

### 1.4 重构 `backend/core/vector_store.py`

**目标**: `ChromaVectorStore` 内部使用 `langchain_chroma.Chroma`

**变更内容**:
- `ChromaVectorStore.__init__` 内部：
  - 创建 `langchain_chroma.Chroma(collection_name=..., embedding_function=..., persist_directory=..., collection_metadata={"hnsw:space": "cosine"})`
  - 注意：`langchain_chroma.Chroma` 需要 `embedding_function` 参数，但我们使用预计算的 embedding，所以传一个 dummy 或 None
  - **决策**: 保留直接使用 `chromadb` SDK（因为我们需要 `upsert` 预计算 embeddings，LangChain Chroma 的 `add_documents` 会自动调用 embedding function）
- `ChromaVectorStore.add_chunks()` 内部：
  - 将 `Chunk` 转换为 LangChain `Document` 对象
  - 调用 `Chroma.add_documents(documents, embeddings=precomputed_embeddings)`
  - 或保留 `collection.upsert()` 直接调用
- `ChromaVectorStore.search()` 内部：
  - 调用 `Chroma.similarity_search_by_vector_with_relevance_scores(query_embedding, k=top_k)`
  - 或保留 `collection.query()` 直接调用

**最终决策**: 由于 LangChain Chroma 封装在以下场景不够灵活：
1. `upsert` 预计算 embeddings（需要自定义 embedding function）
2. per-kb collection 动态切换（需要按 kb_id 动态获取 collection）
3. 自定义 where 条件（LangChain 的 filter 格式与 ChromaDB 原生不同）

**方案**: 保留 `ChromaVectorStore` 的 `chromadb` 直接调用，但添加一个辅助方法返回 LangChain `VectorStore` 接口供 Retriever 使用。

**不变更**:
- `BaseVectorStore` 抽象接口
- `SearchFilter` / `SearchResult` 数据类
- `create_vector_store()` 工厂函数
- per-kb collection 模式

---

## Phase 2: 构建 LangGraph RAG 工作流图

### 2.1 新增 `backend/core/rag_graph.py`

**职责**: 定义 LangGraph 状态图，编排 RAG 管线

**内容**:
- `RAGState` TypedDict 定义
- `build_rag_graph(components)` 函数，接收已初始化的组件，返回编译后的图
- 5 个节点函数：`rewrite_node`, `retrieve_node`, `rerank_node`, `generate_node`, `log_node`
- 图定义：`START → rewrite → retrieve → rerank → generate → log → END`
- `stream_from_graph(graph, state)` 异步生成器，将图的流式输出转换为 SSE 格式

### 2.2 节点实现细节

**rewrite_node(state)**:
```python
conv_mgr = components["conversation_manager"]
search_query, original_query, was_rewritten = await conv_mgr.process_query(
    state["question"], state["session_id"]
)
history = await conv_mgr.get_truncated_history(state["session_id"])
return {
    "search_query": search_query,
    "rewritten": was_rewritten,
    "history": [{"role": m.role, "content": m.content} for m in history],
}
```

**retrieve_node(state)**:
```python
retriever = components["retriever"]
search_filter = SearchFilter(kb_id=state["kb_id"]) if state["kb_id"] else None
start = time.time()
results = await retriever.retrieve(query=state["search_query"], search_filter=search_filter, ...)
return {"retrieved_docs": results, "retrieval_ms": int((time.time() - start) * 1000)}
```

**rerank_node(state)**:
```python
reranker = components["reranker"]
rerank_inputs = [RerankInput.from_retrieval_result(r) for r in state["retrieved_docs"]]
start = time.time()
results = await reranker.rerank(state["search_query"], rerank_inputs, top_k=state["top_k"])
return {"reranked_docs": results, "rerank_ms": int((time.time() - start) * 1000)}
```

**generate_node(state)**:
```python
generator = components["generator"]
start = time.time()
if state["stream"]:
    # 流式：通过 astream_events 逐 token 输出
    ...
else:
    result = await generator.generate(state["question"], state["reranked_docs"], state["history"])
    return {"answer": result.answer, "sources": ..., "generation_ms": ...}
```

**log_node(state)**:
```python
# 计算质量指标
# 写入 QueryLogger
# 保存对话消息
```

---

## Phase 3: 重构 API 层

### 3.1 简化 `backend/api/chat.py`

**改造**:
- 删除 6 个 `_get_xxx()` 全局单例函数
- 删除 `_stream_response()` 函数（移到 `rag_graph.py` 的 `stream_from_graph`）
- `chat()` 路由函数简化为：
  1. 权限校验（保留）
  2. 会话创建/获取（保留）
  3. 构建 `initial_state = RAGState(...)`
  4. 流式: `StreamingResponse(stream_from_graph(graph, state), ...)`
  5. 非流式: `result = await graph.ainvoke(initial_state)` → `ChatResponse(...)`
- 保留 `ChatRequest`, `SourceResponse`, `ChatResponse`, `HistoryResponse` Pydantic 模型
- 保留 `get_chat_history`, `delete_chat_history`, `list_chat_sessions` 路由

### 3.2 依赖注入改造 `backend/main.py`

**改造**:
- 在 `lifespan` 中初始化所有组件并挂载到 `app.state`
- 删除 chat.py 中的全局单例

```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    # 初始化组件
    embedding_svc = EmbeddingService(EMBEDDING_CONFIG["provider"], EMBEDDING_CONFIG, EMBEDDING_CACHE_CONFIG)
    vector_store = create_vector_store(VECTOR_STORE_CONFIG["provider"], VECTOR_STORE_CONFIG)
    retriever = HybridRetriever(vector_store, embedding_svc, config=RETRIEVAL_CONFIG)
    reranker = create_reranker(RERANKER_CONFIG["provider"], RERANKER_CONFIG)
    generator = AnswerGenerator(GENERATOR_CONFIG)
    conv_mgr = ConversationManager(CONVERSATION_CONFIG)
    rag_graph = build_rag_graph({
        "embedding_service": embedding_svc,
        "vector_store": vector_store,
        "retriever": retriever,
        "reranker": reranker,
        "generator": generator,
        "conversation_manager": conv_mgr,
    })
    app.state.rag_graph = rag_graph
    app.state.conversation_manager = conv_mgr
    yield
```

---

## Phase 4: 重构 Ingestion 管线

### 4.1 适配 LangChain Document 格式

**文件**: `backend/core/ingestion.py`

**改造**:
- `ingest_file()` / `ingest_text()` 输出的 `Chunk` 对象添加 `to_langchain_document()` 方法
- 或在 `vector_store.add_chunks()` 内部做转换
- **决策**: 在 `vector_store.add_chunks()` 内部转换（最小改动）

### 4.2 文件解析器和文本分块器

**保留不变**:
- `backend/utils/file_parser.py` — OCR/EML 等特殊格式
- `backend/utils/text_splitter.py` — 语义/层级分块策略

---

## Phase 5: 配置类型化和文档更新

### 5.1 配置类型化 `backend/config/settings.py`

**改造**:
- 定义 Pydantic BaseModel：`EmbeddingConfig`, `LLMConfig`, `RerankerConfig`, `ConversationConfig`, `GeneratorConfig`, `VectorStoreConfig`, `RetrievalConfig`, `AuthConfig`
- 环境变量加载逻辑不变，输出从 `dict` 变为 model instance
- 保持向后兼容：config 对象支持 `dict` 式访问（Pydantic model 默认支持 `.dict()`）

### 5.2 更新 `requirements.txt`

新增：
```
langchain>=0.3,<0.4
langchain-openai>=0.2,<0.3
langchain-community>=0.3,<0.4
langgraph>=0.2,<0.3
```

可选（仅 Cohere reranker 需要）：
```
langchain-cohere>=0.3,<0.4
```

### 5.3 更新 `CLAUDE.md`

反映新的架构：
- 添加 LangGraph RAG 工作流图说明
- 更新模块描述
- 更新依赖说明

---

## 文件变更汇总

| 操作 | 文件 | Phase |
|------|------|-------|
| **重写** | `backend/core/embedding.py` | 1.1 |
| **重写** | `backend/core/generator.py` | 1.2 |
| **修改** | `backend/core/reranker.py` | 1.3 |
| **修改** | `backend/core/vector_store.py` | 1.4 |
| **新增** | `backend/core/rag_graph.py` | 2.1 |
| **重写** | `backend/api/chat.py` | 3.1 |
| **修改** | `backend/main.py` | 3.2 |
| **修改** | `backend/core/ingestion.py` | 4.1 |
| **重写** | `backend/config/settings.py` | 5.1 |
| **修改** | `requirements.txt` | 5.2 |
| **修改** | `CLAUDE.md` | 5.3 |
| **不变** | `backend/core/retrieval.py` | — |
| **不变** | `backend/core/conversation.py` | — |
| **不变** | `backend/utils/file_parser.py` | — |
| **不变** | `backend/utils/text_splitter.py` | — |
| **不变** | `backend/models/` | — |
| **不变** | `backend/db/` | — |
| **不变** | `backend/api/auth.py` | — |
| **不变** | `backend/api/knowledge_base.py` | — |
| **不变** | `backend/api/evaluation.py` | — |
| **不变** | `backend/api/admin.py` | — |
| **不变** | `backend/api/dashboard.py` | — |
| **不变** | `frontend/` | — |

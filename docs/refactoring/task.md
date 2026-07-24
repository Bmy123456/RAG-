# 重构任务清单

## 任务依赖关系

```
T1 (embedding) ──┐
T2 (generator) ──┤
T3 (reranker) ───┼──→ T5 (rag_graph) ──→ T6 (chat.py) ──→ T8 (settings) ──→ T9 (CLAUDE.md)
T4 (vector_store)┘                                  │
                                              T7 (main.py) ──┘
```

- T1-T4 可并行执行（无相互依赖）
- T5 依赖 T1-T4 全部完成
- T6 依赖 T5
- T7 依赖 T5（可与 T6 并行）
- T8 依赖 T6、T7
- T9 依赖 T8

---

## T1: 重构 embedding.py

**文件**: `backend/core/embedding.py`
**依赖**: 无
**阻塞**: T5

### 子任务

- [ ] T1.1 删除 `BaseEmbeddingProvider` 抽象基类
- [ ] T1.2 删除 `_OpenAICompatibleEmbedding` 及其 6 个子类 (`OpenAIEmbedding`, `DeepSeekEmbedding`, `ZhipuEmbedding`, `QwenEmbedding`, `MiMoEmbedding`)
- [ ] T1.3 删除 `SentenceTransformerEmbedding` 类
- [ ] T1.4 删除 `BAAIEmbedding` 类
- [ ] T1.5 重写 `EmbeddingService._create_provider()`：
  - openai/deepseek/zhipu/qwen/mimo → `OpenAIEmbeddings(model=..., base_url=..., api_key=...)`
  - sentence-transformers/bge-large → `HuggingFaceEmbeddings(model_name=..., model_kwargs={"device": ...})`
  - baai (有 api_key) → `OpenAIEmbeddings(base_url="https://api.siliconflow.cn/v1")`
  - baai (无 api_key) → `HuggingFaceEmbeddings`
- [ ] T1.6 重写 `EmbeddingService.embed()`：内部调用 `langchain_embeddings.embed_documents(texts)`，保留缓存和归一化
- [ ] T1.7 重写 `EmbeddingService.embed_query()`：内部调用 `langchain_embeddings.embed_query(query)`
- [ ] T1.8 更新 `_PROVIDER_REGISTRY`（不再需要，或简化为 provider → LangChain class 映射）
- [ ] T1.9 验证：`EmbeddingService` 的公共 API 签名不变，上游 `retrieval.py` / `chat.py` 无感知

### 验收标准

- `EmbeddingService(provider="mimo", config=EMBEDDING_CONFIG).embed(["test"])` 返回 `EmbeddingResult`
- `EmbeddingService.embed_query("test")` 返回 `list[float]`
- `EmbeddingCache` 缓存命中/未命中逻辑正常
- `_normalize_vector()` 归一化正常
- 上游 `retrieval.py` 中 `self._embedding_service.embed_query(q)` 无需修改

---

## T2: 重构 generator.py

**文件**: `backend/core/generator.py`
**依赖**: 无
**阻塞**: T5

### 子任务

- [ ] T2.1 在 `AnswerGenerator.__init__` 中创建 `ChatOpenAI` 实例替代 `AsyncOpenAI`
- [ ] T2.2 重写 `AnswerGenerator.generate()`：使用 `ChatOpenAI.ainvoke()` + `ChatPromptTemplate`
- [ ] T2.3 重写 `AnswerGenerator.generate_stream()`：使用 `ChatOpenAI.astream()`
- [ ] T2.4 处理 `token_usage`：从 LangChain `response.usage_metadata` 提取
- [ ] T2.5 保留 `ContextWindowManager`、`build_messages`、`parse_cited_sources`、`post_process_answer`
- [ ] T2.6 验证：流式输出的 `__SOURCES__` 标记格式不变

### 验收标准

- `AnswerGenerator(GENERATOR_CONFIG).generate("test", [])` 返回 `GenerationResult`
- `generate_stream()` 逐 token yield，最后 yield `__SOURCES__{json}`
- `parse_cited_sources()` 引用解析正常
- 上游 `chat.py` 中 `generator.generate()` / `generator.generate_stream()` 无需修改调用方式

---

## T3: 重构 reranker.py

**文件**: `backend/core/reranker.py`
**依赖**: 无
**阻塞**: T5

### 子任务

- [ ] T3.1 `CohereReranker` 内部替换为 `langchain_cohere.CohereRerank`（如果安装了 langchain-cohere）
- [ ] T3.2 `BgeReranker` 本地模式保留现有 `CrossEncoder` 调用（LangChain 封装无显著优势）
- [ ] T3.3 `BgeReranker` 云端模式保留自定义 `aiohttp` 调用
- [ ] T3.4 `LLMPointwiseReranker` 和 `LLMPairwiseReranker` 保留自定义
- [ ] T3.5 验证：`create_reranker()` 工厂函数签名不变

### 验收标准

- `create_reranker("cohere", {"api_key": "..."}).rerank(query, docs)` 正常工作
- `create_reranker("bge-reranker", {...}).rerank(query, docs)` 正常工作
- `RerankInput` / `RerankResult` 数据类不变
- 上游 `chat.py` 中 `reranker.rerank()` 无需修改调用方式

---

## T4: 重构 vector_store.py

**文件**: `backend/core/vector_store.py`
**依赖**: 无
**阻塞**: T5

### 子任务

- [ ] T4.1 评估 LangChain `langchain_chroma.Chroma` 是否满足需求（预计算 embeddings、per-kb collection、自定义 where）
- [ ] T4.2 如果 LangChain Chroma 不够灵活，保留现有 `chromadb` 直接调用
- [ ] T4.3 如果可以使用 LangChain Chroma，重写 `ChromaVectorStore` 内部实现
- [ ] T4.4 添加辅助方法 `as_langchain_retriever()` 返回 LangChain `VectorStoreRetriever`（供 Retriever 使用）
- [ ] T4.5 验证：`BaseVectorStore` 公共 API 不变

### 验收标准

- `create_vector_store("chroma", config)` 返回 `ChromaVectorStore`
- `add_chunks()`, `search()`, `delete()`, `count()`, `get_by_ids()` 正常工作
- per-kb collection 模式正常
- `SearchFilter` / `SearchResult` 数据类不变

---

## T5: 构建 LangGraph RAG 工作流图

**文件**: `backend/core/rag_graph.py` (新增)
**依赖**: T1, T2, T3, T4
**阻塞**: T6, T7

### 子任务

- [ ] T5.1 定义 `RAGState` TypedDict
- [ ] T5.2 实现 `rewrite_node(state)` — 调用 `ConversationManager.process_query()`
- [ ] T5.3 实现 `retrieve_node(state)` — 调用 `HybridRetriever.retrieve()`
- [ ] T5.4 实现 `rerank_node(state)` — 调用 `BaseReranker.rerank()`
- [ ] T5.5 实现 `generate_node(state)` — 调用 `AnswerGenerator.generate()` / `generate_stream()`
- [ ] T5.6 实现 `log_node(state)` — 调用 `QueryLogger.log()` + `ConversationManager.add_assistant_message()`
- [ ] T5.7 实现 `build_rag_graph(components)` — 构建 `StateGraph`，定义节点和边
- [ ] T5.8 实现 `stream_from_graph(graph, state)` — 将 LangGraph 流式输出转换为 SSE 格式
- [ ] T5.9 处理 `generate_node` 的流式模式：通过 `astream_events` 逐 token 输出
- [ ] T5.10 确保 SSE 协议兼容：`data: {token}`, `data: [SOURCES]{json}`, `data: [DONE]`, `X-Session-Id`

### 验收标准

- `build_rag_graph(components)` 返回可执行的 `CompiledGraph`
- `graph.ainvoke(initial_state)` 非流式执行返回完整 `RAGState`
- `stream_from_graph(graph, state)` 异步生成器逐行 yield SSE 格式数据
- SSE 输出格式与现有 `chat.py` 的 `_stream_response()` 完全一致

---

## T6: 简化 chat.py

**文件**: `backend/api/chat.py`
**依赖**: T5
**阻塞**: T8

### 子任务

- [ ] T6.1 删除 6 个 `_get_xxx()` 全局单例函数
- [ ] T6.2 删除 `_stream_response()` 函数
- [ ] T6.3 重写 `chat()` 路由：从 `request.app.state` 获取 `rag_graph` 和 `conversation_manager`
- [ ] T6.4 `chat()` 路由简化为：权限校验 → 构建 RAGState → 调用图 → 返回结果
- [ ] T6.5 保留 `_check_session_owner()` 工具函数
- [ ] T6.6 保留 `get_chat_history`, `delete_chat_history`, `list_chat_sessions` 路由（它们直接调用 `conversation_manager`）

### 验收标准

- `POST /api/chat` 流式和非流式模式正常工作
- SSE 输出格式不变
- `GET /api/chat/history/{session_id}` 正常工作
- `DELETE /api/chat/history/{session_id}` 正常工作
- `GET /api/chat/sessions` 正常工作
- chat.py 行数从 ~523 行缩减到 ~100 行

---

## T7: 依赖注入改造 main.py

**文件**: `backend/main.py`
**依赖**: T5
**阻塞**: T8

### 子任务

- [ ] T7.1 在 `lifespan` 中初始化所有组件：`EmbeddingService`, `VectorStore`, `HybridRetriever`, `Reranker`, `AnswerGenerator`, `ConversationManager`
- [ ] T7.2 调用 `build_rag_graph(components)` 创建 RAG 图
- [ ] T7.3 将组件挂载到 `app.state`
- [ ] T7.4 确保 `app.state` 在所有路由中可访问

### 验收标准

- `app.state.rag_graph` 在启动时初始化
- `app.state.conversation_manager` 在启动时初始化
- 所有路由通过 `request.app.state` 访问组件
- 启动无异常

---

## T8: 配置类型化

**文件**: `backend/config/settings.py`
**依赖**: T6, T7
**阻塞**: T9

### 子任务

- [ ] T8.1 定义 `EmbeddingConfig(BaseModel)` 及其字段
- [ ] T8.2 定义 `LLMConfig(BaseModel)` 及其字段
- [ ] T8.3 定义 `RerankerConfig(BaseModel)` 及其字段
- [ ] T8.4 定义 `ConversationConfig(BaseModel)` 及其字段
- [ ] T8.5 定义 `GeneratorConfig(BaseModel)` 及其字段
- [ ] T8.6 定义 `VectorStoreConfig(BaseModel)` 及其字段
- [ ] T8.7 定义 `RetrievalConfig(BaseModel)` 及其字段
- [ ] T8.8 定义 `AuthConfig(BaseModel)` 及其字段
- [ ] T8.9 将现有 dict 赋值改为 model 实例化
- [ ] T8.10 确保环境变量加载逻辑不变
- [ ] T8.11 确保上游代码通过 `config["key"]` 或 `config.key` 均可访问

### 验收标准

- `EMBEDDING_CONFIG["provider"]` 返回 `"mimo"`
- `EMBEDDING_CONFIG.provider` 返回 `"mimo"`
- `EMBEDDING_CONFIG.dict()` 返回 dict
- 所有环境变量正常加载
- 上游代码无需修改（Pydantic model 支持 `[]` 访问）

---

## T9: 更新文档和依赖

**文件**: `CLAUDE.md`, `requirements.txt`
**依赖**: T8
**阻塞**: 无

### 子任务

- [ ] T9.1 更新 `requirements.txt`：新增 langchain/openai/community/chroma/graph 依赖
- [ ] T9.2 更新 `CLAUDE.md`：添加 LangGraph RAG 工作流图说明
- [ ] T9.3 更新 `CLAUDE.md`：更新模块描述（embedding/generator/reranker/vector_store 改用 LangChain）
- [ ] T9.4 更新 `CLAUDE.md`：更新依赖说明
- [ ] T9.5 更新 `docs/refactoring/spec.md`：标记重构完成

### 验收标准

- `pip install -r requirements.txt` 成功安装所有依赖
- `CLAUDE.md` 准确反映新架构
- 项目可正常启动

---

## 总任务数: 9 个主任务，42 个子任务

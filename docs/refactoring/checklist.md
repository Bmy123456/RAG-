# 重构验证清单

每个任务完成后，按此清单逐项验证。

---

## T1: embedding.py 重构验证

### 功能验证
- [ ] `EmbeddingService("mimo", EMBEDDING_CONFIG, EMBEDDING_CACHE_CONFIG)` 初始化无异常
- [ ] `embed(["测试文本"])` 返回 `EmbeddingResult`，`embeddings` 非空
- [ ] `embed_query("测试查询")` 返回 `list[float]`，长度 = `dimensions`
- [ ] `dimensions` 属性返回正确值（mimo: 2048）
- [ ] `model_name` 属性返回正确值（"mimo-embed"）

### 缓存验证
- [ ] 第二次调用 `embed(["相同文本"])` 命中缓存（检查 `_cache.get` 返回非 None）
- [ ] `use_cache=False` 跳过缓存
- [ ] SQLite 缓存文件 `data/embedding_cache.db` 正常写入

### 归一化验证
- [ ] 返回的向量 L2 范数 ≈ 1.0（`sum(x**2 for x in vec) ** 0.5 ≈ 1.0`）

### 兼容性验证
- [ ] `backend/core/retrieval.py` 中 `self._embedding_service.embed_query(q)` 无需修改
- [ ] `backend/api/chat.py` 中 `_get_embedding_service()` 无需修改（Phase 3 才改）

---

## T2: generator.py 重构验证

### 功能验证
- [ ] `AnswerGenerator(GENERATOR_CONFIG)` 初始化无异常
- [ ] `generate("什么是AI?", [])` 返回 `GenerationResult`，`answer` 非空
- [ ] `model_name` 属性返回正确值
- [ ] `context_limit` 属性返回正确值

### 流式验证
- [ ] `generate_stream("什么是AI?", [])` 异步生成器正常 yield
- [ ] 最后一个 chunk 以 `__SOURCES__` 开头
- [ ] `__SOURCES__` 后面是合法 JSON

### 引用解析验证
- [ ] `parse_cited_sources("根据文档[1]和[2]...", sources)` 正确提取被引用的 sources
- [ ] 无引用标记时返回全部 sources

### ContextWindowManager 验证
- [ ] `build_context(documents)` 返回 `(context_str, sources_list)`
- [ ] 超长文档自动截断（token 数不超过 `get_context_limit()`）

### 兼容性验证
- [ ] `backend/api/chat.py` 中 `generator.generate()` / `generator.generate_stream()` 无需修改调用方式

---

## T3: reranker.py 重构验证

### 功能验证
- [ ] `create_reranker("bge-reranker", config)` 返回 `BgeReranker` 实例
- [ ] `create_reranker("cohere", config)` 返回 `CohereReranker` 实例
- [ ] `create_reranker("llm-pointwise", config)` 返回 `LLMPointwiseReranker` 实例
- [ ] `create_reranker("mimo", config)` 自动映射到 `LLMPointwiseReranker`

### rerank 验证
- [ ] `rerank("查询", [RerankInput(...)], top_k=3)` 返回 `list[RerankResult]`
- [ ] 结果按 `score` 降序排列
- [ ] 结果长度 ≤ `top_k`
- [ ] `score_threshold` 过滤正常

### 数据类验证
- [ ] `RerankInput.from_retrieval_result(r)` 转换正常
- [ ] `RerankResult` 字段完整（chunk_id, content, metadata, score, original_score）

### 兼容性验证
- [ ] `backend/api/chat.py` 中 `reranker.rerank()` 无需修改调用方式

---

## T4: vector_store.py 重构验证

### 功能验证
- [ ] `create_vector_store("chroma", VECTOR_STORE_CONFIG)` 返回 `ChromaVectorStore` 实例
- [ ] `add_chunks(chunks, embeddings)` 正常写入
- [ ] `search(query_embedding, top_k=10)` 返回 `list[SearchResult]`
- [ ] `delete(delete_filter)` 正常删除
- [ ] `count()` 返回正确数量
- [ ] `get_by_ids(chunk_ids)` 正常获取

### per-kb collection 验证
- [ ] 不同 `kb_id` 的 chunks 写入不同的 collection（`kb_1`, `kb_2`, ...）
- [ ] `search` 指定 `search_filter.kb_id` 时只搜对应 collection

### 兼容性验证
- [ ] `backend/core/retrieval.py` 中 `self._vector_store.search()` 无需修改
- [ ] `SearchFilter` / `SearchResult` 数据类不变

---

## T5: LangGraph RAG 图验证

### 图构建验证
- [ ] `build_rag_graph(components)` 返回 `CompiledGraph` 实例
- [ ] 图包含 5 个节点：rewrite, retrieve, rerank, generate, log
- [ ] 图边正确：START → rewrite → retrieve → rerank → generate → log → END

### 非流式执行验证
- [ ] `graph.ainvoke(initial_state)` 返回完整 `RAGState`
- [ ] `state["answer"]` 非空
- [ ] `state["sources"]` 非空
- [ ] `state["retrieval_ms"]` > 0
- [ ] `state["rerank_ms"]` > 0
- [ ] `state["generation_ms"]` > 0

### 流式执行验证
- [ ] `stream_from_graph(graph, state)` 异步生成器正常 yield
- [ ] yield 的行格式为 `data: {token}\n\n`
- [ ] 包含 `data: [SOURCES]{json}\n\n`
- [ ] 以 `data: [DONE]\n\n` 结束
- [ ] `X-Session-Id` 响应头正确

### 质量指标验证
- [ ] `state["faithfulness_score"]` 在 0~1 范围内
- [ ] `state["utilization_rate"]` 在 0~1 范围内
- [ ] `state["hallucination_rate"]` 在 0~1 范围内

---

## T6: chat.py 简化验证

### 功能验证
- [ ] `POST /api/chat` 流式模式正常返回 SSE
- [ ] `POST /api/chat` 非流式模式正常返回 `ChatResponse` JSON
- [ ] `GET /api/chat/history/{session_id}` 正常返回历史
- [ ] `DELETE /api/chat/history/{session_id}` 正常删除
- [ ] `GET /api/chat/sessions` 正常列出会话

### 权限验证
- [ ] 未登录用户调用 `POST /api/chat` 返回 401
- [ ] 普通用户访问他人知识库返回 403
- [ ] 管理员可访问所有知识库

### SSE 协议验证（前端兼容性）
- [ ] `data: {token}` 格式正确
- [ ] `data: [SOURCES]{json}` 格式正确，JSON 可解析
- [ ] `data: [DONE]` 标记正确
- [ ] 响应头包含 `X-Session-Id`
- [ ] 响应头包含 `Content-Type: text/event-stream`

### 代码质量
- [ ] chat.py 行数 ≤ 150 行
- [ ] 无全局单例变量
- [ ] 无 `_get_xxx()` 函数

---

## T7: main.py 依赖注入验证

### 启动验证
- [ ] `uvicorn backend.main:app` 启动无异常
- [ ] `GET /api/health` 返回 `{"status": "ok"}`
- [ ] 启动日志显示组件初始化成功

### app.state 验证
- [ ] `app.state.rag_graph` 已初始化
- [ ] `app.state.conversation_manager` 已初始化
- [ ] 路由中 `request.app.state.rag_graph` 可访问

---

## T8: 配置类型化验证

### 类型验证
- [ ] `EMBEDDING_CONFIG` 是 `EmbeddingConfig` 实例
- [ ] `EMBEDDING_CONFIG.provider` 返回 `"mimo"`
- [ ] `EMBEDDING_CONFIG["provider"]` 返回 `"mimo"`（Pydantic model 支持 `[]` 访问）
- [ ] `EMBEDDING_CONFIG.dict()` 返回 dict

### 环境变量验证
- [ ] 设置 `EMBEDDING_PROVIDER=openai` 后 `EMBEDDING_CONFIG.provider` = `"openai"`
- [ ] 设置 `LLM_TEMPERATURE=0.5` 后 `LLM_CONFIG.temperature` = `0.5`
- [ ] 所有环境变量正常加载

### 兼容性验证
- [ ] 上游代码通过 `config["key"]` 访问正常
- [ ] 上游代码通过 `config.key` 访问正常

---

## T9: 文档和依赖验证

### 依赖验证
- [ ] `pip install -r requirements.txt` 成功
- [ ] `python -c "import langchain; print(langchain.__version__)"` 正常
- [ ] `python -c "import langgraph; print(langgraph.__version__)"` 正常
- [ ] `python -c "from langchain_openai import ChatOpenAI"` 正常

### 文档验证
- [ ] `CLAUDE.md` 包含 LangGraph RAG 工作流图说明
- [ ] `CLAUDE.md` 模块描述准确反映新架构
- [ ] `requirements.txt` 包含所有新增依赖

### 端到端验证
- [ ] 启动后端：`uvicorn backend.main:app --reload --port 8000`
- [ ] 启动前端：`cd frontend && pnpm dev`
- [ ] 浏览器访问 `http://localhost:5173`
- [ ] 登录系统
- [ ] 创建知识库
- [ ] 上传文档
- [ ] 发送对话消息，验证流式回答
- [ ] 验证引用来源显示正确
- [ ] 验证会话历史正常
- [ ] 验证反馈功能正常

---

## 最终验收

- [ ] 所有 9 个主任务完成
- [ ] 所有 42 个子任务完成
- [ ] 所有验证清单通过
- [ ] 前端功能正常（零改动）
- [ ] 后端启动无异常
- [ ] API 接口兼容性验证通过
- [ ] SSE 流式输出格式验证通过

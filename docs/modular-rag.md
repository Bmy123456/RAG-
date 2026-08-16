# Modular RAG

项目将 RAG 拆成可替换模块，并通过 `ModularRAGComponents` 组装运行时：

- 文档解析：`BaseDocumentParser` / `register_parser`
- 切块：`BaseChunker` / `register_chunker`
- Embedding：`BaseEmbedder` / `register_embedder`
- 查询改写：`BaseQueryRewriter` / `register_query_rewriter`
- 检索：`BaseRetrievalStrategy` / `register_retrieval_strategy`
- 重排：`BaseReranker`，由 `create_reranker` 工厂创建
- 生成：`BaseGenerator` / `register_generator`

## 替换模块

自定义模块实现对应接口后注册：

```python
from backend.core.strategy_registry import BaseQueryRewriter, register_query_rewriter

@register_query_rewriter("my-rewriter")
class MyRewriter(BaseQueryRewriter):
    strategy_name = "my-rewriter"

    async def rewrite(self, query, history=None):
        return query.strip(), False
```

运行时可直接构造 `ModularRAGComponents`，替换任意字段，再交给
`ModularRAGAssembler(...).build()` 编译 LangGraph。文档同步服务同样通过
`ingestion`、`embedding_service`、`vector_store`、`retriever` 注入，解析/切块/向量化不会绑定到同步流程。

## 分层缓存

`LayeredCache` 提供 L1 进程内存和 L2 SQLite 两层缓存，当前缓存：

- 查询改写结果
- 检索结果
- 重排结果
- 最终问答结果
- Embedding 继续使用原有 Embedding 专用缓存

缓存键包含知识库命名空间和处理指纹。文档版本、Embedding 模型或切块参数发生变化时，文档同步流程会清理对应知识库缓存，避免复用旧答案或旧索引结果。

环境变量：

```env
RAG_CACHE_ENABLED=true
RAG_CACHE_BACKEND=both       # memory / disk / both
RAG_ANSWER_CACHE_TTL=3600
RAG_RETRIEVAL_CACHE_TTL=900
```

SQLite 文件默认写入 `data/rag_cache.db`。缓存仅用于非流式问答的最终结果及中间结果；流式输出仍实时调用生成器，以保持 token 级输出体验。

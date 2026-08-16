# RAG 可观测、追踪与质量评估

## 架构

- FastAPI、LangGraph 与 Celery 使用 OpenTelemetry 生成 Trace、Metrics、Logs。
- Collector 对错误、慢请求和正确性失败全量保留，普通成功请求按 10% 尾采样。
- Prometheus 保存性能指标，Tempo 保存调用链，Loki 保存 JSON 日志，Grafana 提供通用仪表盘和告警。
- Langfuse 保存 Prompt、LLM Generation、Token、成本和质量评分。
- PostgreSQL 只保存租户隔离的业务摘要、最终 Top-50 召回结果、质量评估、文档处理和实验数据。
- 自定义管理页 `/observability` 统一展示业务总览、质量趋势、RAG Trace、文档版本更新和实验对比；`/dashboard` 仅重定向到该页面。
- 业务监控 API 统一为 `/api/observability/*`。旧 `/api/dashboard` 与 `/api/monitoring` 已删除，不再使用进程内监控存储。
- Langfuse 仅作为外部 Provider 上报，不保存本地 SQLite 副本；未配置或不可用时仍由 OpenTelemetry 与 PostgreSQL 提供完整业务可观测能力。

## 本地启动

1. 根据 `.env.example` 配置 `SECRET_KEY`、模型凭证、`OBSERVABILITY_HASH_KEY`。
2. 生产环境额外设置 `OBSERVABILITY_ENCRYPTION_KEY`、Grafana、Langfuse 和 SMTP/Webhook 密钥。
3. 启动：`docker compose up -d --build`。
4. 应用：`http://localhost:8000`；Grafana：`http://localhost:3000`；Langfuse：`http://localhost:3001`。
5. Prometheus：`http://localhost:9090`；Alertmanager：`http://localhost:9093`。

## 数据库迁移

- SQLite 开发环境仍可使用启动时 `create_all` 兼容模式。
- PostgreSQL 生产环境执行：`alembic upgrade head`。
- 新增表包括 `rag_query_runs`、`rag_retrieval_results`、`rag_evaluations`、`ingestion_runs`、评估集与实验表。

## 安全与保留

- Prometheus Label 不包含用户、KB、文档、Chunk、URL、问题或正文。
- `user_id_hash` 使用 `HMAC-SHA256(tenant_id:user_id, OBSERVABILITY_HASH_KEY)`。
- 日志自动清理 Authorization、API Key、密码、邮箱和手机号。
- 可选敏感内容使用 AES-256-GCM 加密；30 天后清除密文，业务摘要与评估默认保留 90 天。
- 所有 `/api/observability/*` 接口仅允许租户管理员访问，并在 SQL 查询层强制 `tenant_id` 过滤。

## 数据源职责

- PostgreSQL：`rag_query_runs`、`rag_retrieval_results`、`rag_evaluations`、`ingestion_runs` 与反馈摘要，是管理前端的唯一数据源。
- Prometheus：QPS、错误、阶段耗时、Token、缓存和基础设施指标，不存问题、Chunk 或用户等高基数字段。
- Tempo/Loki：完整分布式调用链和结构化日志。
- Langfuse：Prompt、Generation、Token、成本和评分的 Provider 视图，不承担本地业务查询。

## 运行检查

- API 指标：`GET /metrics`。
- 健康检查：`GET /api/health`。
- 后端测试：`python -m pytest -q -p no:cacheprovider`。
- 前端构建：在 `frontend` 执行 `pnpm build`。
- Compose 校验：`docker compose config`。

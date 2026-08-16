# 项目审计报告

## 范围

本次审计覆盖后端、前端、测试、数据库迁移、Docker Compose 与可观测性部署配置，重点检查重复文件、死代码、安全边界、租户隔离、性能、任务调度和部署完整性。

## 已修复

- 删除无引用的旧文档处理链，所有上传、重建、扫描和 Webhook 同步统一通过本地后台任务或 Celery 调度。
- BM25 持久化由不安全的 Pickle 改为带格式版本和结构校验的 JSON，损坏或旧格式数据会拒绝加载并安全重建。
- 生产环境启动时校验 `SECRET_KEY` 和 `CORS_ORIGINS`，阻止开发默认密钥和通配 CORS。
- PostgreSQL 不再执行运行时拼接的自动迁移；容器先运行 Alembic，应用启动时检查 schema 漂移。
- 文档同步监控记录真实 Embedding 缓存命中数和实际模型调用数；单次运行计数保持并发隔离。
- Celery 文档失败会触发重试；同一父 Trace 下按文档生成稳定运行 ID，避免批量任务唯一键冲突。
- 同步源磁盘根路径仅向知识库管理者暴露，普通阅读成员无法查看服务器路径。
- 离线检索评估在一次运行中复用 Embedding、VectorStore、Retriever 和事件循环。
- 前端路由采用懒加载，主入口由单个约 3 MB Bundle 拆分为按页面加载的 Chunk。
- Docker 镜像固定 pnpm 版本，使用无需 curl 的健康检查，复制 Alembic 文件并在应用启动前迁移，同时增加 `.dockerignore`。
- 移除版本库中的 `frontend/dist` 构建产物；镜像和本地部署均从源码构建。
- 明确 Qdrant、Weaviate 当前仅为扩展占位，避免配置文档误报为已实现。
- 将原 `/dashboard` 与 `/observability` 融合为单一“可观测中心”；旧前端路径仅做路由重定向，不再维护重复页面。
- 删除旧 `/api/dashboard`、`/api/monitoring`、进程内 deque、告警/性能单例和 Langfuse SQLite 双写层，PostgreSQL 可观测表成为唯一业务监控数据源。
- 移除 `@ant-design/charts` 及 AntV 依赖树，趋势图使用无额外运行时依赖的原生 SVG。

## 设计评估

- **租户与权限**：Dense、Sparse、FAQ、历史版本、Neighbor 和 Provenance 均要求服务端安全上下文；检索过滤已下推，方向正确。
- **模块化**：策略注册、Modular RAG、Agent 工具与后端注册表提供了清晰扩展点；组合根仍集中在 `backend/main.py`，但属于可接受的装配职责。
- **一致性**：文档更新执行先删后增、版本快照、索引校验与缓存失效；删除路径覆盖 Active、History、Sparse、快照和 FAQ 证据。
- **可观测性**：OpenTelemetry、Prometheus、PostgreSQL 摘要和 Langfuse 分工合理，详细内容未放入高基数 Prometheus Label。
- **安全工具**：Web 与代码工具使用显式授权、分类预算和服务端运行上下文；检索资料不能充当授权凭证。

## 监控数据边界

- `/api/observability` 仅查询带 `tenant_id` 过滤的 PostgreSQL 业务摘要、质量评估、召回结果、文档处理和用户反馈。
- `/metrics` 仅输出 Prometheus 运行时指标；Grafana、Tempo 与 Loki 承载通用性能、调用链和日志能力。
- Langfuse 仅作为外部 LLM Trace Provider，不再创建本地 SQLite 业务查询库。

## 后续建议

1. 将 `backend/api/knowledge_base.py` 按 Documents、FAQ、Sources 拆分路由，并把同步服务构造移到独立 composition/factory 模块。
2. 将 `backend/core/rag_graph.py` 的 SSE 展示和节点埋点拆成独立适配器，进一步降低图编排文件体积。
3. 为 Alembic 建立后续增量迁移规范，禁止继续依赖 `Base.metadata.create_all` 生成生产 schema。
4. 在具备 Docker CLI 的 CI 中执行 `docker compose config`、镜像构建和健康检查；本机当前无法执行 Docker 验证。

## 验收基线

- 后端：完整 `pytest`。
- 静态检查：`compileall`、`git diff --check`。
- 前端：TypeScript project build 与 Vite production build。
- 部署配置：Compose、OpenTelemetry、Prometheus、Loki、Tempo、Alertmanager 和 Grafana YAML/JSON 解析。

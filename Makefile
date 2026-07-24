# ============================================================
# K8s 知识库一键构建 Makefile
#
# 用法：
#   make k8s-all          # 完整流程：更新文档 → 入库 → 补建记录 → 验证
#   make k8s-update       # 仅拉取 K8s 最新文档
#   make k8s-ingest       # 仅入库（不更新文档）
#   make k8s-verify       # 仅验证质量
#   make k8s-clean        # 清理旧数据
#   make k8s-rebuild      # 清理 + 全量重建
#
# 自定义参数：
#   make k8s-ingest LANG="en zh-cn" CATEGORIES="concepts tasks" MAX_FILES=100
#   make k8s-ingest KB_NAME="K8s-v1.35" SPLIT_LEVEL=2
# ============================================================

# ── 默认参数 ──────────────────────────────────────────────
# K8s 文档 Git 仓库路径
K8S_REPO_DIR   ?= data/k8s/website

# K8s 版本分支（更新时修改）
K8S_BRANCH     ?= main

# 入库参数
LANG           ?= en
CATEGORIES     ?= concepts tasks tutorials reference
MAX_FILES      ?= 0
SPLIT_LEVEL    ?= 3
BATCH_SIZE     ?= 32
KB_ID          ?= 6
KB_NAME        ?= K8s-latest
KB_DESC        ?= Kubernetes official documentation

# ChromaDB 路径
CHROMA_DIR     ?= data/chroma_db

# Python
PYTHON         ?= python

# ── 颜色 ─────────────────────────────────────────────────
GREEN  := \033[0;32m
YELLOW := \033[0;33m
RED    := \033[0;31m
NC     := \033[0m

# ============================================================
# 主流程
# ============================================================

.PHONY: k8s-all k8s-update k8s-ingest k8s-verify k8s-clean k8s-rebuild k8s-info

## k8s-all: 完整流程（更新 → 入库 → 补建记录 → 验证）
k8s-all: k8s-update k8s-ingest k8s-post-db k8s-verify
	@echo ""
	@echo "$(GREEN)========================================$(NC)"
	@echo "$(GREEN) K8s 知识库构建完成$(NC)"
	@echo "$(GREEN)========================================$(NC)"
	@echo "  版本:   $(KB_NAME)"
	@echo "  语言:   $(LANG)"
	@echo "  类别:   $(CATEGORIES)"
	@echo "  分块:   h$(SPLIT_LEVEL)"
	@echo "========================================"

# ============================================================
# 单步操作
# ============================================================

## k8s-update: 拉取 K8s 最新文档
k8s-update:
	@echo "$(YELLOW)[1/4] 拉取 K8s 最新文档...$(NC)"
	@if [ -d "$(K8S_REPO_DIR)/.git" ]; then \
		cd "$(K8S_REPO_DIR)" && git fetch --all && git checkout $(K8S_BRANCH) && git pull origin $(K8S_BRANCH); \
		echo "  已更新到最新版本"; \
		echo "  当前 commit: $$(cd "$(K8S_REPO_DIR)" && git log --oneline -1)"; \
	else \
		echo "$(RED)  错误: $(K8S_REPO_DIR) 不是 Git 仓库$(NC)"; \
		echo "  请先克隆 K8s 文档仓库:"; \
		echo "    git clone https://github.com/kubernetes/website.git $(K8S_REPO_DIR)"; \
		exit 1; \
	fi

## k8s-ingest: 解析 + 质量过滤 + 向量化入库
k8s-ingest:
	@echo "$(YELLOW)[2/4] 解析并入库...$(NC)"
	@echo "  参数: lang=$(LANG) categories=$(CATEGORIES) split=h$(SPLIT_LEVEL) max=$(MAX_FILES)"
	$(PYTHON) scripts/ingest_k8s.py \
		--lang $(LANG) \
		--category $(CATEGORIES) \
		--max-files $(MAX_FILES) \
		--split-level $(SPLIT_LEVEL) \
		--kb-id $(KB_ID) \
		--kb-name "$(KB_NAME)" \
		--kb-desc "$(KB_DESC)" \
		--batch-size $(BATCH_SIZE) \
		--kb-public

## k8s-post-db: 补建 SQLite 文档记录 + 更新文件大小
k8s-post-db:
	@echo "$(YELLOW)[3/4] 补建文档记录...$(NC)"
	$(PYTHON) -c "\
	import asyncio; \
	from backend.db.session import SessionLocal; \
	from backend.db.crud import list_documents, create_document, update_document_status; \
	from backend.core.vector_store import create_vector_store; \
	from backend.config.settings import VECTOR_STORE_CONFIG; \
	from pathlib import Path; \
	from collections import Counter; \
	\
	async def main(): \
	    db = SessionLocal(); \
	    old_docs = list_documents(db, $(KB_ID)); \
	    for d in old_docs: db.delete(d); \
	    db.commit(); \
	    print(f'  删除 {len(old_docs)} 条旧记录'); \
	    \
	    vs = create_vector_store(VECTOR_STORE_CONFIG['provider'], VECTOR_STORE_CONFIG); \
	    coll = vs._get_client().get_collection('kb_$(KB_ID)'); \
	    all_data = coll.get(include=['metadatas']); \
	    files = Counter(); \
	    for m in all_data['metadatas']: \
	        fn = m.get('filename', ''); \
	        if fn: files[fn] += 1; \
	    \
	    content_root = Path('data/k8s/website/content'); \
	    created = 0; \
	    for filename, chunk_count in files.items(): \
	        ft = filename.rsplit('.', 1)[-1] if '.' in filename else 'md'; \
	        full_path = content_root / Path(filename); \
	        size = full_path.stat().st_size if full_path.exists() else 0; \
	        doc = create_document(db, kb_id=$(KB_ID), filename=filename, file_type=ft, file_size=size, file_path=str(full_path)); \
	        update_document_status(db, doc.id, 'completed', chunk_count=chunk_count, progress=100); \
	        created += 1; \
	    db.commit(); \
	    print(f'  创建 {created} 条文档记录'); \
	    db.close(); \
	\
	asyncio.run(main())"

## k8s-verify: 验证入库质量
k8s-verify:
	@echo "$(YELLOW)[4/4] 验证入库质量...$(NC)"
	$(PYTHON) scripts/verify_k8s_quality.py --kb-id $(KB_ID)

## k8s-clean: 清理指定 kb_id 的 ChromaDB 数据
k8s-clean:
	@echo "$(RED)清理 kb_$(KB_ID)...$(NC)"
	$(PYTHON) -c "\
	import chromadb; \
	client = chromadb.PersistentClient(path='$(CHROMA_DIR)'); \
	collections = [c.name if hasattr(c, 'name') else str(c) for c in client.list_collections()]; \
	name = 'kb_$(KB_ID)'; \
	if name in collections: \
	    count = client.get_collection(name).count(); \
	    client.delete_collection(name); \
	    print(f'  已删除 {name}: {count} chunks'); \
	else: \
	    print(f'  {name} 不存在')"

## k8s-vacuum: 压缩 ChromaDB SQLite 文件
k8s-vacuum:
	@echo "$(YELLOW)压缩 ChromaDB...$(NC)"
	$(PYTHON) -c "\
	import sqlite3, os; \
	db_path = '$(CHROMA_DIR)/chroma.sqlite3'; \
	before = os.path.getsize(db_path); \
	conn = sqlite3.connect(db_path); \
	conn.execute('VACUUM'); \
	conn.close(); \
	after = os.path.getsize(db_path); \
	print(f'  压缩: {before/1024/1024:.1f} MB -> {after/1024/1024:.1f} MB (释放 {(before-after)/1024/1024:.1f} MB)')"

## k8s-rebuild: 清理 + 全量重建
k8s-rebuild: k8s-clean k8s-ingest k8s-post-db k8s-verify
	@echo ""
	@echo "$(GREEN)全量重建完成: $(KB_NAME)$(NC)"

## k8s-info: 显示当前配置和状态
k8s-info:
	@echo "当前配置:"
	@echo "  K8S_REPO_DIR = $(K8S_REPO_DIR)"
	@echo "  K8S_BRANCH   = $(K8S_BRANCH)"
	@echo "  LANG         = $(LANG)"
	@echo "  CATEGORIES   = $(CATEGORIES)"
	@echo "  MAX_FILES    = $(MAX_FILES) (0=不限)"
	@echo "  SPLIT_LEVEL  = $(SPLIT_LEVEL)"
	@echo "  BATCH_SIZE   = $(BATCH_SIZE)"
	@echo "  KB_ID        = $(KB_ID)"
	@echo "  KB_NAME      = $(KB_NAME)"
	@echo ""
	@echo "K8s 文档版本:"
	@if [ -d "$(K8S_REPO_DIR)/.git" ]; then \
		echo "  branch: $$(cd "$(K8S_REPO_DIR)" && git branch --show-current)"; \
		echo "  commit: $$(cd "$(K8S_REPO_DIR)" && git log --oneline -1)"; \
	else \
		echo "  $(K8S_REPO_DIR) 不是 Git 仓库"; \
	fi
	@echo ""
	@echo "ChromaDB 状态:"
	@$(PYTHON) -c "\
	import chromadb; \
	client = chromadb.PersistentClient(path='$(CHROMA_DIR)'); \
	collections = client.list_collections(); \
	for c in collections: \
	    name = c.name if hasattr(c, 'name') else str(c); \
	    count = client.get_collection(name).count(); \
	    print(f'  {name}: {count} chunks')"
	@echo ""
	@echo "SQLite 知识库:"
	@$(PYTHON) -c "\
	from backend.db.session import SessionLocal; \
	from backend.db.crud import list_kbs; \
	db = SessionLocal(); \
	kbs = list_kbs(db, user_id=None, include_public=True); \
	for kb in kbs: \
	    print(f'  ID={kb.id} | {kb.name} | public={kb.is_public}'); \
	db.close()"

## help: 显示帮助
help:
	@echo "K8s 知识库构建命令:"
	@echo ""
	@grep -E '^## ' $(MAKEFILE_LIST) | sed 's/^## /  /' | column -t -s ':'
	@echo ""
	@echo "示例:"
	@echo "  make k8s-all                                    # 完整流程"
	@echo "  make k8s-all KB_NAME=K8s-v1.35                  # 指定版本名"
	@echo "  make k8s-ingest LANG='en zh-cn' MAX_FILES=50    # 中英文前50文件"
	@echo "  make k8s-rebuild KB_NAME=K8s-v1.35              # 清理+重建"
	@echo "  make k8s-info                                   # 查看当前状态"

"""
K8s 文档批量入库脚本。

流程：
  1. 用 K8sMarkdownParser 解析 Markdown → K8sChunk
  2. 质量过滤（长度、内容、去重）
  3. 转换为标准 Chunk 格式
  4. 批量向量化（EmbeddingService）
  5. 写入向量数据库（VectorStore）

用法：
  # 默认：英文 concepts + tasks，前 50 个文件
  python scripts/ingest_k8s.py

  # 指定语言、类别、文件数
  python scripts/ingest_k8s.py --lang en zh-cn --category concepts tasks tutorials --max-files 200

  # 全量入库（慎用，文件数过万）
  python scripts/ingest_k8s.py --lang en --category concepts tasks tutorials reference --max-files 0

  # 仅解析不入库（调试）
  python scripts/ingest_k8s.py --dry-run --max-files 10

  # 指定知识库 ID（默认自动创建）
  python scripts/ingest_k8s.py --kb-id 3
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from backend.core.ingestion import QualityFilter, QualityFilterConfig

# 项目根目录
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


# ---------------------------------------------------------------------------
# K8sChunk → 标准 Chunk 转换
# ---------------------------------------------------------------------------

def convert_to_standard_chunks(k8s_chunks: list, dataset_source: str = "k8s", kb_id: int | None = None) -> list:
    """将 K8sChunk 转换为标准 Chunk 格式（供 EmbeddingService 使用）。

    K8s 特有元数据通过 dataset_source 字段携带（JSON 编码），
    确保入库后可通过 ChromaDB metadata 过滤查询。
    """
    from backend.core.ingestion import Chunk, ChunkMetadata
    import tiktoken

    enc = tiktoken.get_encoding("cl100k_base")
    std_chunks = []

    for kc in k8s_chunks:
        meta = kc.metadata
        token_count = len(enc.encode(kc.text))

        # 将 K8s 特有元数据打包到 dataset_source（JSON 格式）
        k8s_meta = {
            "source": dataset_source,
            "language": meta.language,
            "content_type": meta.content_type,
            "doc_category": meta.doc_category,
            "filepath": meta.filepath,
            "url_path": meta.url_path,
            "heading_path": meta.heading_path,
            "heading_level": meta.heading_level,
            "has_code_block": meta.has_code_block,
            "has_table": meta.has_table,
            "code_languages": meta.code_languages,
            "tags": meta.tags,
            "title": meta.title,
        }

        std_meta = ChunkMetadata(
            filename=meta.filepath or f"k8s/{meta.language}/{meta.content_type}",
            file_type="md",
            chunk_index=meta.chunk_index,
            page=None,
            section_title=meta.section_title or meta.title,
            start_char=0,
            end_char=len(kc.text),
            token_count=token_count,
            parent_id=None,
            chunk_level="child",
            dataset_source=json.dumps(k8s_meta, ensure_ascii=False),
        )

        chunk = Chunk(
            chunk_id=kc.chunk_id,
            text=kc.text,
            metadata=std_meta,
        )

        # 附加 kb_id 和 doc_type 到 metadata 对象（ChromaDB 过滤需要）
        chunk.metadata.kb_id = kb_id
        chunk.metadata.doc_type = meta.content_type or meta.doc_category or "unknown"

        std_chunks.append(chunk)

    return std_chunks


# ---------------------------------------------------------------------------
# 入库管线
# ---------------------------------------------------------------------------

async def ingest_k8s_docs(
    languages: list[str],
    categories: list[str],
    max_files: int | None,
    kb_id: int | None,
    kb_name: str,
    kb_description: str,
    is_public: bool,
    quality_config: QualityFilterConfig,
    dry_run: bool,
    batch_size: int,
    dataset_source: str,
    split_level: int = 3,
):
    """K8s 文档批量入库主函数。"""
    from data_processing.k8s_parser import K8sMarkdownParser
    from backend.core.embedding import EmbeddingService
    from backend.core.vector_store import create_vector_store
    from backend.config.settings import (
        EMBEDDING_CONFIG, EMBEDDING_CACHE_CONFIG, VECTOR_STORE_CONFIG,
    )
    from backend.db.session import SessionLocal
    from backend.db.crud import create_kb, get_kb

    print("=" * 60)
    print("K8s 文档批量入库")
    print("=" * 60)
    print(f"  语言:     {languages}")
    print(f"  类别:     {categories}")
    print(f"  最大文件: {max_files or '不限'}")
    print(f"  分块层级: h{split_level}")
    print(f"  知识库:   {kb_name} (ID={kb_id or '自动创建'})")
    print(f"  干运行:   {dry_run}")
    print(f"  批量大小: {batch_size}")
    print()

    # ── Step 1: 解析 ──────────────────────────────────────
    print("[1/5] 解析 Markdown 文档...")
    t0 = time.time()

    parser = K8sMarkdownParser()
    k8s_chunks = parser.parse_all(
        languages=languages,
        categories=categories,
        max_files=max_files,
        split_level=split_level,
    )

    parse_time = time.time() - t0
    print(f"  解析完成: {len(k8s_chunks)} 个 Chunk, 耗时 {parse_time:.1f}s")

    if not k8s_chunks:
        print("  没有解析到任何 Chunk，退出。")
        return

    # ── Step 2: 质量过滤 ──────────────────────────────────
    print("\n[2/5] 质量过滤...")
    t0 = time.time()

    qf = QualityFilter(quality_config)
    filtered_chunks = qf.filter_chunks(k8s_chunks)
    qf.print_stats()

    filter_time = time.time() - t0
    print(f"  过滤耗时: {filter_time:.1f}s")

    if not filtered_chunks:
        print("  过滤后没有剩余 Chunk，退出。")
        return

    # ── Step 3: 转换格式 ──────────────────────────────────
    print("\n[3/5] 转换为标准 Chunk 格式...")
    std_chunks = convert_to_standard_chunks(filtered_chunks, dataset_source=dataset_source)
    print(f"  转换完成: {len(std_chunks)} 个标准 Chunk")

    if dry_run:
        print("\n[DRY RUN] 跳过向量化和入库。")
        _print_sample_chunks(std_chunks)
        return

    # ── Step 4: 确保知识库存在 ────────────────────────────
    print("\n[4/5] 准备知识库...")
    db = SessionLocal()
    try:
        if kb_id is None:
            # 自动创建知识库
            kb = create_kb(db, name=kb_name, description=kb_description, user_id=1, is_public=is_public)
            kb_id = kb.id
            print(f"  创建知识库: {kb_name} (ID={kb_id})")
        else:
            kb = get_kb(db, kb_id)
            if not kb:
                print(f"  知识库 ID={kb_id} 不存在，自动创建...")
                kb = create_kb(db, name=kb_name, description=kb_description, user_id=1, is_public=is_public)
                kb_id = kb.id
            print(f"  使用知识库: {kb.name} (ID={kb_id})")
    finally:
        db.close()

    # 为所有 chunk 设置 kb_id（ChromaDB per-kb 模式需要）
    for c in std_chunks:
        c.metadata.kb_id = kb_id

    # ── Step 5: 批量向量化 + 入库 ─────────────────────────
    print(f"\n[5/5] 批量向量化 + 入库 (batch_size={batch_size})...")
    t0 = time.time()

    embedding_svc = EmbeddingService(
        provider=EMBEDDING_CONFIG["provider"],
        config=EMBEDDING_CONFIG,
        cache_config=EMBEDDING_CACHE_CONFIG,
    )
    vector_store = create_vector_store(VECTOR_STORE_CONFIG["provider"], VECTOR_STORE_CONFIG)

    total = len(std_chunks)
    success = 0
    errors = 0

    for i in range(0, total, batch_size):
        batch = std_chunks[i:i + batch_size]
        batch_num = i // batch_size + 1
        total_batches = (total + batch_size - 1) // batch_size

        try:
            # 向量化
            texts = [c.text for c in batch]
            emb_result = await embedding_svc.embed(texts)

            # 入库
            await vector_store.add_chunks(batch, emb_result.embeddings)
            success += len(batch)

            # 进度
            pct = min(100, (i + len(batch)) * 100 // total)
            print(f"  批次 {batch_num}/{total_batches}: {len(batch)} chunks 向量化完成 [{pct}%]")

        except Exception as e:
            errors += len(batch)
            print(f"  batch {batch_num}/{total_batches}: ERROR - {e}")

    embed_time = time.time() - t0
    print(f"\n  入库完成: 成功 {success}, 失败 {errors}, 耗时 {embed_time:.1f}s")

    # ── 汇总 ──────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"入库汇总:")
    print(f"  解析:     {len(k8s_chunks)} chunks")
    print(f"  过滤后:   {len(filtered_chunks)} chunks")
    print(f"  入库成功: {success} chunks")
    print(f"  入库失败: {errors} chunks")
    print(f"  知识库ID: {kb_id}")
    print(f"  总耗时:   {parse_time + filter_time + embed_time:.1f}s")
    print(f"{'='*60}")

    # 保存统计到文件
    stats = {
        "parsed": len(k8s_chunks),
        "filtered": len(filtered_chunks),
        "ingested": success,
        "errors": errors,
        "kb_id": kb_id,
        "languages": languages,
        "categories": categories,
        "filter_stats": qf.stats,
        "parse_time_s": round(parse_time, 1),
        "filter_time_s": round(filter_time, 1),
        "embed_time_s": round(embed_time, 1),
    }
    stats_path = ROOT / "data" / "k8s_ingest_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n统计已保存到: {stats_path}")


def _print_sample_chunks(chunks, n=5):
    """打印样例 Chunk（调试用）。"""
    print(f"\n样例 Chunk (前 {min(n, len(chunks))} 个):")
    for i, c in enumerate(chunks[:n]):
        m = c.metadata
        # 处理可能的编码问题
        title = _safe_str(m.section_title or "")
        fname = _safe_str(m.filename or "")
        text_preview = _safe_str(c.text[:200])
        print(f"\n  [{i+1}] chunk_id={c.chunk_id[:12]}...")
        print(f"      filename={fname}")
        print(f"      section={title}")
        print(f"      tokens={m.token_count}")
        print(f"      text[:200]={text_preview}")


def _safe_str(s: str) -> str:
    """安全字符串输出（处理终端编码问题）。"""
    try:
        s.encode(sys.stdout.encoding or "utf-8")
        return s
    except (UnicodeEncodeError, LookupError):
        # 替换无法编码的字符
        return s.encode(sys.stdout.encoding or "utf-8", errors="replace").decode(sys.stdout.encoding or "utf-8", errors="replace")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="K8s 文档批量入库脚本",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python scripts/ingest_k8s.py --lang en --category concepts --max-files 20
  python scripts/ingest_k8s.py --lang en zh-cn --category concepts tasks --max-files 100
  python scripts/ingest_k8s.py --dry-run --max-files 5
  python scripts/ingest_k8s.py --kb-id 3 --batch-size 32
        """,
    )
    parser.add_argument("--lang", nargs="+", default=["en"],
                        help="语言列表，默认 ['en']")
    parser.add_argument("--category", nargs="+",
                        default=["concepts", "tasks", "tutorials", "reference", "setup", "contribute", "blog"],
                        help="文档类别，默认全部")
    parser.add_argument("--max-files", type=int, default=0,
                        help="最大文件数，0 表示不限，默认 0（全量）")
    parser.add_argument("--split-level", type=int, default=3,
                        help="分块标题层级，2=按 ## 分，3=按 ### 分，默认 3")
    parser.add_argument("--kb-id", type=int, default=None,
                        help="指定知识库 ID，默认自动创建")
    parser.add_argument("--kb-name", default="Kubernetes 官方文档",
                        help="知识库名称")
    parser.add_argument("--kb-desc", default="Kubernetes 官方文档（自动入库）",
                        help="知识库描述")
    parser.add_argument("--kb-public", action="store_true", default=True,
                        help="知识库是否公开")
    parser.add_argument("--batch-size", type=int, default=16,
                        help="向量化批量大小，默认 16")
    parser.add_argument("--dataset-source", default="k8s",
                        help="数据集来源标记")
    parser.add_argument("--dry-run", action="store_true",
                        help="仅解析不入库（调试用）")

    # 质量过滤参数
    parser.add_argument("--min-text-len", type=int, default=50,
                        help="最短文本长度，默认 50")
    parser.add_argument("--max-text-len", type=int, default=8000,
                        help="最长文本长度，默认 8000")
    parser.add_argument("--min-alpha-ratio", type=float, default=0.3,
                        help="最低字母占比，默认 0.3")

    args = parser.parse_args()

    max_files = args.max_files if args.max_files > 0 else None

    quality_config = QualityFilterConfig(
        min_text_length=args.min_text_len,
        max_text_length=args.max_text_len,
        min_alpha_ratio=args.min_alpha_ratio,
    )

    asyncio.run(ingest_k8s_docs(
        languages=args.lang,
        categories=args.category,
        max_files=max_files,
        kb_id=args.kb_id,
        kb_name=args.kb_name,
        kb_description=args.kb_desc,
        is_public=args.kb_public,
        quality_config=quality_config,
        dry_run=args.dry_run,
        batch_size=args.batch_size,
        dataset_source=args.dataset_source,
        split_level=args.split_level,
    ))


if __name__ == "__main__":
    main()

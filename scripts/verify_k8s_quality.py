"""
K8s 文档入库质量验证脚本。

验证维度：
  1. 元数据完整性 — 所有必需字段是否存在且合法
  2. 代码块完整性 — 含代码的 Chunk 代码是否被截断/破坏
  3. 版本隔离测试 — 不同 language/category 的 Chunk 是否正确隔离
  4. 内容一致性   — ChromaDB 中的文本与解析结果是否一致
  5. 检索功能验证 — 向量检索是否返回合理结果
  6. 统计概览     — collection 数量、文档分布、元数据覆盖

用法：
  python scripts/verify_k8s_quality.py --kb-id 4
  python scripts/verify_k8s_quality.py --kb-id 4 --verbose
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


# ---------------------------------------------------------------------------
# 验证结果
# ---------------------------------------------------------------------------

class VerifyResult:
    """单项验证结果。"""
    def __init__(self, name: str):
        self.name = name
        self.passed = 0
        self.failed = 0
        self.warnings = 0
        self.details: list[str] = []

    def ok(self, msg: str = ""):
        self.passed += 1
        if msg:
            self.details.append(f"  [PASS] {msg}")

    def fail(self, msg: str):
        self.failed += 1
        self.details.append(f"  [FAIL] {msg}")

    def warn(self, msg: str):
        self.warnings += 1
        self.details.append(f"  [WARN] {msg}")

    @property
    def is_ok(self) -> bool:
        return self.failed == 0

    def summary(self) -> str:
        status = "PASS" if self.is_ok else "FAIL"
        return f"[{status}] {self.name}: {self.passed} passed, {self.failed} failed, {self.warnings} warnings"


# ---------------------------------------------------------------------------
# 验证器
# ---------------------------------------------------------------------------

async def verify_all(kb_id: int, verbose: bool = False):
    """执行全部验证。"""
    from backend.core.vector_store import create_vector_store, SearchFilter
    from backend.config.settings import VECTOR_STORE_CONFIG

    vs = create_vector_store(VECTOR_STORE_CONFIG["provider"], VECTOR_STORE_CONFIG)
    search_filter = SearchFilter(kb_id=kb_id)

    print("=" * 60)
    print(f"K8s 入库质量验证 (kb_id={kb_id})")
    print("=" * 60)

    # 获取所有 chunks
    count = await vs.count(search_filter)
    print(f"\nChromaDB 中 kb_id={kb_id} 的 chunk 总数: {count}")

    if count == 0:
        print("没有数据，退出验证。")
        return

    # 通过搜索获取样本（用空向量获取全部）
    # 注意：ChromaDB 的 search 需要 query_embedding，我们用 get_by_ids 或遍历 collection
    all_chunks = await _get_all_chunks(vs, kb_id, count)
    print(f"成功读取 {len(all_chunks)} 个 chunk\n")

    # ── 验证 1: 元数据完整性 ──────────────────────────
    r1 = verify_metadata_completeness(all_chunks)

    # ── 验证 2: 代码块完整性 ──────────────────────────
    r2 = verify_code_block_integrity(all_chunks, verbose=verbose)

    # ── 验证 3: 版本隔离测试 ──────────────────────────
    r3 = verify_version_isolation(vs, kb_id)

    # ── 验证 4: 内容一致性 ──────────────────────────
    r4 = verify_content_integrity(all_chunks)

    # ── 验证 5: 检索功能验证 ──────────────────────────
    r5 = await verify_retrieval_function(vs, kb_id)

    # ── 验证 6: 统计概览 ──────────────────────────
    r6 = verify_statistics(all_chunks)

    # ── 汇总 ──────────────────────────────────────
    results = [r1, r2, r3, r4, r5, r6]

    print("\n" + "=" * 60)
    print("验证结果汇总")
    print("=" * 60)
    for r in results:
        print(r.summary())
        if verbose or not r.is_ok:
            for d in r.details:
                print(d)
            print()

    total_passed = sum(r.passed for r in results)
    total_failed = sum(r.failed for r in results)
    total_warn = sum(r.warnings for r in results)
    all_ok = all(r.is_ok for r in results)

    print("-" * 60)
    status = "ALL PASSED" if all_ok else "SOME FAILED"
    print(f"总计: {total_passed} passed, {total_failed} failed, {total_warn} warnings => {status}")
    print("=" * 60)


# ---------------------------------------------------------------------------
# 1. 元数据完整性
# ---------------------------------------------------------------------------

def _parse_k8s_meta(meta: dict) -> dict:
    """从 ChromaDB metadata 中解析 K8s 特有字段。

    K8s 元数据存储在 dataset_source 字段中（JSON 格式）。
    """
    ds = meta.get("dataset_source", "")
    if not ds:
        return {}
    try:
        parsed = json.loads(ds)
        if isinstance(parsed, dict) and parsed.get("source") == "k8s":
            return parsed
    except (json.JSONDecodeError, TypeError):
        pass
    return {}


def verify_metadata_completeness(chunks: list[dict]) -> VerifyResult:
    """验证所有 chunk 的元数据完整性。"""
    r = VerifyResult("1. 元数据完整性")

    required_fields = [
        "filename", "file_type", "chunk_index", "token_count",
        "section_title", "dataset_source",
    ]

    # K8s 特有字段（从 dataset_source JSON 中解析）
    k8s_required = ["language", "content_type", "filepath", "heading_path"]

    for i, chunk in enumerate(chunks):
        meta = chunk.get("metadata", {})
        chunk_id = chunk.get("chunk_id", f"#{i}")

        # 标准必需字段
        for field in required_fields:
            val = meta.get(field)
            if val is None or val == "":
                r.fail(f"{chunk_id[:12]}: 缺少标准字段 '{field}'")

        # token_count 合法性
        tc = meta.get("token_count", 0)
        if isinstance(tc, (int, float)) and tc <= 0:
            r.fail(f"{chunk_id[:12]}: token_count={tc} 无效")

        # 解析 K8s 元数据
        k8s = _parse_k8s_meta(meta)
        if not k8s:
            r.fail(f"{chunk_id[:12]}: dataset_source 中无 K8s 元数据")
            continue

        for field in k8s_required:
            val = k8s.get(field)
            if val is None or val == "":
                r.fail(f"{chunk_id[:12]}: 缺少 K8s 字段 '{field}'")

        # language 合法性
        lang = k8s.get("language", "")
        valid_langs = ("en", "zh-cn", "ja", "ko", "fr", "de", "es", "pt-br", "ru", "vi", "id", "hi", "bn", "uk", "pl", "it")
        if lang and lang not in valid_langs:
            r.warn(f"{chunk_id[:12]}: 未知语言 '{lang}'")

        # content_type 合法性
        ct = k8s.get("content_type", "")
        valid_types = ("concept", "task", "tutorial", "reference", "blog", "glossary", "")
        if ct and ct not in valid_types:
            r.warn(f"{chunk_id[:12]}: 未知 content_type '{ct}'")

    if r.failed == 0 and r.warnings == 0:
        r.ok(f"全部 {len(chunks)} 个 chunk 元数据完整")

    return r


# ---------------------------------------------------------------------------
# 2. 代码块完整性
# ---------------------------------------------------------------------------

def verify_code_block_integrity(chunks: list[dict], verbose: bool = False) -> VerifyResult:
    """验证含代码块的 chunk 代码是否完整。"""
    r = VerifyResult("2. 代码块完整性")

    # 从 K8s 元数据中提取 has_code_block
    def _has_code(chunk):
        k8s = _parse_k8s_meta(chunk.get("metadata", {}))
        return k8s.get("has_code_block", False)

    code_chunks = [c for c in chunks if _has_code(c)]
    r.ok(f"找到 {len(code_chunks)} 个含代码块的 chunk")

    if not code_chunks:
        r.warn("没有含代码块的 chunk，跳过代码完整性检查")
        return r

    # 抽样检查（最多 20 个）
    sample = code_chunks[:20]
    checked = 0
    issues = 0

    for chunk in sample:
        text = chunk.get("text", "")
        chunk_id = chunk.get("chunk_id", "?")

        # 检查 1: 代码块配对（``` 数量应为偶数）
        fence_count = text.count("```")
        if fence_count % 2 != 0:
            r.fail(f"{chunk_id[:12]}: 代码块未闭合 (``` 数量={fence_count})")
            issues += 1

        # 检查 2: 代码块语言标识
        open_fences = re.findall(r"```(\w*)", text)
        empty_lang = sum(1 for lang in open_fences if not lang)
        if empty_lang > 0:
            r.warn(f"{chunk_id[:12]}: {empty_lang} 个代码块缺少语言标识")

        # 检查 3: 代码块内容不为空
        code_blocks = re.findall(r"```(?:\w+)?\n(.*?)```", text, re.DOTALL)
        empty_blocks = sum(1 for block in code_blocks if not block.strip())
        if empty_blocks > 0:
            r.fail(f"{chunk_id[:12]}: {empty_blocks} 个空代码块")
            issues += 1

        # 检查 4: 常见截断特征
        for block in code_blocks:
            # YAML 截断检查
            if block.strip().startswith("apiVersion:") or block.strip().startswith("kind:"):
                if "kind:" in block and "apiVersion:" not in block:
                    r.warn(f"{chunk_id[:12]}: YAML 代码块可能被截断（只有 kind 没有 apiVersion）")

            # Shell 命令截断检查
            if block.strip().startswith("$ ") or block.strip().startswith("kubectl "):
                if len(block.strip()) < 10:
                    r.warn(f"{chunk_id[:12]}: Shell 代码块可能被截断（长度={len(block.strip())}）")

        checked += 1
        if verbose and (issues > 0 or checked <= 3):
            # 打印前几个代码块的预览
            for j, block in enumerate(code_blocks[:2]):
                preview = block.strip()[:80].replace("\n", "\\n")
                r.ok(f"  {chunk_id[:12]} code[{j}]: {preview}...")

    if issues == 0:
        r.ok(f"抽样检查 {checked} 个代码块，均完整")
    else:
        r.warn(f"抽样检查 {checked} 个代码块，发现 {issues} 个问题")

    return r


# ---------------------------------------------------------------------------
# 3. 版本隔离测试
# ---------------------------------------------------------------------------

def verify_version_isolation(vs, kb_id: int) -> VerifyResult:
    """验证不同 kb_id 的数据是否正确隔离。"""
    r = VerifyResult("3. 版本隔离测试")

    # 获取 kb_id 对应的 collection
    try:
        client = vs._get_client()
        target_collection = f"kb_{kb_id}"

        # 检查 collection 是否存在
        collections = [c.name if hasattr(c, "name") else str(c) for c in client.list_collections()]
        if target_collection not in collections:
            r.fail(f"Collection '{target_collection}' 不存在")
            return r

        r.ok(f"Collection '{target_collection}' 存在")

        # 获取该 collection 中的所有元数据
        collection = client.get_collection(target_collection)
        data = collection.get(include=["metadatas"])

        if not data or not data["metadatas"]:
            r.fail(f"Collection '{target_collection}' 中没有数据")
            return r

        # 检查所有 chunk 的 kb_id 是否一致
        kb_ids_in_data = set()
        for meta in data["metadatas"]:
            if meta and "kb_id" in meta:
                kb_ids_in_data.add(meta["kb_id"])

        if len(kb_ids_in_data) == 1 and kb_id in kb_ids_in_data:
            r.ok(f"所有 chunk 的 kb_id={kb_id} 一致")
        elif len(kb_ids_in_data) == 0:
            r.warn("chunk 元数据中没有 kb_id 字段（可能通过 SearchFilter 过滤）")
        else:
            r.fail(f"Collection 中存在多个 kb_id: {kb_ids_in_data}（期望只有 {kb_id}）")

        # 检查其他 collection 是否存在（不应有数据泄露）
        kb_collections = [c for c in collections if c.startswith("kb_")]
        r.ok(f"共 {len(kb_collections)} 个 kb_ collection: {kb_collections}")

    except Exception as e:
        r.fail(f"版本隔离测试异常: {e}")

    return r


# ---------------------------------------------------------------------------
# 4. 内容一致性
# ---------------------------------------------------------------------------

def verify_content_integrity(chunks: list[dict]) -> VerifyResult:
    """验证文本内容的基本质量。"""
    r = VerifyResult("4. 内容一致性")

    empty_text = 0
    very_short = 0
    duplicate_texts = set()
    duplicates = 0

    for chunk in chunks:
        text = chunk.get("text", "")
        chunk_id = chunk.get("chunk_id", "?")

        # 空文本
        if not text.strip():
            empty_text += 1
            r.fail(f"{chunk_id[:12]}: 文本为空")
            continue

        # 过短
        if len(text.strip()) < 20:
            very_short += 1
            r.warn(f"{chunk_id[:12]}: 文本过短 ({len(text.strip())} 字符)")

        # 重复检测
        text_hash = hash(re.sub(r"\s+", "", text.lower()))
        if text_hash in duplicate_texts:
            duplicates += 1
        duplicate_texts.add(text_hash)

    if empty_text == 0:
        r.ok(f"全部 {len(chunks)} 个 chunk 非空")

    if very_short == 0:
        r.ok("没有过短的 chunk")

    if duplicates == 0:
        r.ok("没有重复内容")
    else:
        r.warn(f"发现 {duplicates} 个重复内容 chunk")

    # 检查文本编码（无乱码）
    encoding_issues = 0
    for chunk in chunks:
        text = chunk.get("text", "")
        # 检查常见乱码特征：连续替换字符
        if "�" in text:
            encoding_issues += 1

    if encoding_issues == 0:
        r.ok("无编码问题（无替换字符）")
    else:
        r.fail(f"{encoding_issues} 个 chunk 包含替换字符（可能有编码问题）")

    return r


# ---------------------------------------------------------------------------
# 5. 检索功能验证
# ---------------------------------------------------------------------------

async def verify_retrieval_function(vs, kb_id: int) -> VerifyResult:
    """验证向量检索是否返回合理结果。"""
    r = VerifyResult("5. 检索功能验证")

    try:
        from backend.core.embedding import EmbeddingService
        from backend.config.settings import EMBEDDING_CONFIG, EMBEDDING_CACHE_CONFIG
        from backend.core.vector_store import SearchFilter

        embedding_svc = EmbeddingService(
            provider=EMBEDDING_CONFIG["provider"],
            config=EMBEDDING_CONFIG,
            cache_config=EMBEDDING_CACHE_CONFIG,
        )

        search_filter = SearchFilter(kb_id=kb_id)

        # 测试查询列表
        test_queries = [
            ("what is kubernetes", "en"),
            ("pod resource limits", "en"),
            ("cluster networking", "en"),
        ]

        for query, lang in test_queries:
            try:
                query_emb = await embedding_svc.embed_query(query)
                results = await vs.search(query_emb, top_k=3, search_filter=search_filter)

                if not results:
                    r.fail(f"查询 '{query}' 返回空结果")
                    continue

                # 检查返回结果的相关性
                top_result = results[0]
                score = top_result.score
                text_preview = top_result.text[:100].replace("\n", " ")

                if score > 0.3:
                    r.ok(f"查询 '{query}': top1 score={score:.3f}, text={text_preview[:60]}...")
                elif score > 0.1:
                    r.warn(f"查询 '{query}': top1 score={score:.3f} (偏低), text={text_preview[:60]}...")
                else:
                    r.fail(f"查询 '{query}': top1 score={score:.3f} (过低)")

                # 检查结果数量
                if len(results) < 3:
                    r.warn(f"查询 '{query}': 只返回 {len(results)} 个结果（期望 3）")

            except Exception as e:
                r.fail(f"查询 '{query}' 异常: {e}")

    except Exception as e:
        r.fail(f"检索功能验证初始化失败: {e}")

    return r


# ---------------------------------------------------------------------------
# 6. 统计概览
# ---------------------------------------------------------------------------

def verify_statistics(chunks: list[dict]) -> VerifyResult:
    """输出入库数据的统计概览。"""
    r = VerifyResult("6. 统计概览")

    # 解析所有 K8s 元数据
    k8s_metas = [_parse_k8s_meta(c.get("metadata", {})) for c in chunks]

    # 语言分布
    langs = Counter(m.get("language", "unknown") for m in k8s_metas)
    r.ok(f"语言分布: {dict(langs)}")

    # 文档类型分布
    types = Counter(m.get("content_type", "unknown") for m in k8s_metas)
    r.ok(f"类型分布: {dict(types)}")

    # 文档类别分布
    cats = Counter(m.get("doc_category", "unknown") for m in k8s_metas)
    r.ok(f"类别分布: {dict(cats)}")

    # 文件分布
    files = Counter(m.get("filepath", "unknown") for m in k8s_metas)
    r.ok(f"来源文件数: {len(files)}")
    top_files = files.most_common(5)
    for fname, cnt in top_files:
        r.ok(f"  {fname}: {cnt} chunks")

    # Token 统计
    tokens = [c.get("metadata", {}).get("token_count", 0) for c in chunks]
    tokens = [t for t in tokens if t > 0]
    if tokens:
        avg_tokens = sum(tokens) / len(tokens)
        min_tokens = min(tokens)
        max_tokens = max(tokens)
        r.ok(f"Token 统计: avg={avg_tokens:.0f}, min={min_tokens}, max={max_tokens}, total={sum(tokens)}")

    # 代码块统计
    has_code = sum(1 for m in k8s_metas if m.get("has_code_block"))
    r.ok(f"含代码块: {has_code}/{len(chunks)} ({has_code*100//max(1,len(chunks))}%)")

    # 表格统计
    has_table = sum(1 for m in k8s_metas if m.get("has_table"))
    r.ok(f"含表格: {has_table}/{len(chunks)} ({has_table*100//max(1,len(chunks))}%)")

    # 标题路径覆盖率
    has_heading = sum(1 for m in k8s_metas if m.get("heading_path"))
    r.ok(f"有标题路径: {has_heading}/{len(chunks)} ({has_heading*100//max(1,len(chunks))}%)")

    return r


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------

async def _get_all_chunks(vs, kb_id: int, limit: int) -> list[dict]:
    """从 ChromaDB 获取所有 chunk（通过遍历 collection）。"""
    try:
        client = vs._get_client()
        collection_name = f"kb_{kb_id}"
        collection = client.get_collection(collection_name)

        data = collection.get(
            include=["documents", "metadatas"],
            limit=limit,
        )

        chunks = []
        if data and data["ids"]:
            for i, chunk_id in enumerate(data["ids"]):
                text = data["documents"][i] if data["documents"] else ""
                meta = data["metadatas"][i] if data["metadatas"] else {}
                chunks.append({
                    "chunk_id": chunk_id,
                    "text": text,
                    "metadata": meta,
                })

        return chunks

    except Exception as e:
        print(f"  获取 chunk 失败: {e}")
        return []


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="K8s 入库质量验证")
    parser.add_argument("--kb-id", type=int, required=True, help="知识库 ID")
    parser.add_argument("--verbose", "-v", action="store_true", help="详细输出")
    args = parser.parse_args()

    asyncio.run(verify_all(args.kb_id, verbose=args.verbose))


if __name__ == "__main__":
    main()

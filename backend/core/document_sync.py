"""Document fingerprints and stable chunk identity helpers."""

from __future__ import annotations

import hashlib
import json
import shutil
import re
from pathlib import Path
from typing import Iterable
from datetime import datetime, timedelta

from backend.core.ingestion import Chunk
from backend.config.settings import OBSERVABILITY_CONFIG
from backend.observability.context import current_context, uuid7
from backend.observability.metrics import INGESTION_CHUNKS, INGESTION_DURATION
from backend.observability.tracing import current_trace_id, observe_span


def compute_file_sha256(file_path: str | Path, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(file_path).open("rb") as source:
        while block := source.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def build_processing_fingerprint(
    embedding_model: str,
    embedding_dimensions: int,
    chunk_strategy: str,
    chunk_size: int,
    chunk_overlap: int,
    parent_chunk_size: int,
) -> str:
    payload = {
        "embedding_model": embedding_model,
        "embedding_dimensions": embedding_dimensions,
        "chunk_strategy": chunk_strategy,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "parent_chunk_size": parent_chunk_size,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_ingestion_trace_id(parent_trace_id: str, document_id: int) -> str:
    """Derive a stable per-document run id while preserving the parent trace link."""
    if not parent_trace_id:
        return uuid7().replace("-", "")
    return hashlib.sha256(f"{parent_trace_id}:{document_id}".encode("utf-8")).hexdigest()[:32]


def assign_document_chunk_identity(
    chunks: Iterable[Chunk],
    document_id: int,
    version: int,
    content_hash: str,
    tenant_id: int = 1,
    kb_id: int | None = None,
    processing_fingerprint: str = "",
    source_scope: str = "upload",
    source_key: str = "",
) -> list[str]:
    chunks = list(chunks)
    chunk_ids: list[str] = []
    parent_id_map: dict[str, str] = {}
    for index, chunk in enumerate(chunks):
        old_id = chunk.chunk_id
        level = chunk.metadata.chunk_level or "parent"
        chunk.chunk_id = f"doc-{document_id}:v{version}:{level}:{index:06d}"
        if level == "parent":
            parent_id_map[old_id] = chunk.chunk_id
        chunk.metadata.source_doc_id = document_id
        chunk.metadata.tenant_id = tenant_id
        if kb_id is not None:
            chunk.metadata.kb_id = kb_id
        chunk.metadata.document_version = version
        chunk.metadata.content_hash = content_hash
        chunk.metadata.processing_fingerprint = processing_fingerprint
        chunk.metadata.source_scope = source_scope
        chunk.metadata.source_key = source_key
        chunk.metadata.version_state = "active"
        chunk_ids.append(chunk.chunk_id)

    for chunk in chunks:
        if chunk.metadata.parent_id in parent_id_map:
            chunk.metadata.parent_id = parent_id_map[chunk.metadata.parent_id]
    for index, chunk in enumerate(chunks):
        chunk.metadata.prev_chunk_id = chunks[index - 1].chunk_id if index > 0 else None
        chunk.metadata.next_chunk_id = chunks[index + 1].chunk_id if index + 1 < len(chunks) else None
    return chunk_ids


class DocumentSyncService:
    """Owns document replacement, deletion, and index consistency rules."""

    def __init__(self, session_factory, ingestion, embedding_service, vector_store, retriever, processing_fingerprint: str, cache=None, object_storage=None):
        self._session_factory = session_factory
        self._ingestion = ingestion
        self._embedding_service = embedding_service
        self._vector_store = vector_store
        self._retriever = retriever
        self._processing_fingerprint = processing_fingerprint
        self._cache = cache
        self._object_storage = object_storage

    def _invalidate_cache(self, tenant_id: int, kb_id: int) -> None:
        if self._cache is not None:
            self._cache.invalidate_namespace(f"tenant:{tenant_id}:kb:{kb_id}")

    @staticmethod
    def _summary(filename: str, chunks: list[Chunk], limit: int = 1800) -> str:
        headings: list[str] = []
        representatives: list[str] = []
        for chunk in chunks:
            for heading in chunk.metadata.heading_path or []:
                if heading and heading not in headings:
                    headings.append(heading)
            if chunk.metadata.chunk_level == "parent" or not representatives:
                representatives.append(chunk.text.strip())
        keywords = []
        text = " ".join(item.text for item in chunks)
        for token in re.findall(r"[A-Za-z][A-Za-z0-9_.+-]{2,}|[\u4e00-\u9fff]{2,8}", text):
            normalized = token.casefold()
            if normalized not in keywords:
                keywords.append(normalized)
            if len(keywords) >= 20:
                break
        summary = "\n".join([
            f"文件: {filename}",
            f"章节: {' > '.join(headings[:16])}",
            f"关键词: {', '.join(keywords)}",
            "代表段落: " + "\n".join(representatives[:4]),
        ])
        return summary[:limit]

    def _snapshot_file(self, path: Path, tenant_id: int, kb_id: int, document_id: int, version_no: int) -> str:
        if self._object_storage is not None:
            from backend.core.object_storage import safe_object_key
            key = safe_object_key(
                f"tenant-{tenant_id}", f"kb-{kb_id}", "snapshots",
                f"doc-{document_id}", f"v{version_no}{path.suffix.lower()}",
            )
            return self._object_storage.put_file(path, key)
        from backend.config.settings import DATA_DIR
        target_dir = Path(DATA_DIR) / "snapshots" / f"doc-{document_id}"
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / f"v{version_no}{path.suffix.lower()}"
        shutil.copy2(path, target)
        return str(target)

    @staticmethod
    def _rebind_faqs(db, document_id: int, version_no: int) -> None:
        from backend.models.document import FAQEvidence, KnowledgeFAQ, DocumentChunkSnapshot
        evidences = db.query(FAQEvidence).filter(FAQEvidence.document_id == document_id).all()
        if not evidences:
            return
        snapshots = db.query(DocumentChunkSnapshot).filter(
            DocumentChunkSnapshot.document_id == document_id,
            DocumentChunkSnapshot.document_version == version_no,
        ).all()
        faq_status: dict[int, bool] = {}
        for evidence in evidences:
            expected_hash = hashlib.sha256(evidence.quote.encode("utf-8")).hexdigest()
            match = next((item for item in snapshots if evidence.quote in item.content and evidence.quote_hash == expected_hash), None)
            if match:
                meta = json.loads(match.metadata_json or "{}")
                offset = match.content.index(evidence.quote)
                evidence.document_version = version_no
                evidence.chunk_id = match.chunk_id
                evidence.start_char = int(meta.get("start_char") or 0) + offset
                evidence.end_char = evidence.start_char + len(evidence.quote)
                evidence.quote_hash = expected_hash
            faq_status[evidence.faq_id] = faq_status.get(evidence.faq_id, True) and match is not None
        for faq_id, all_bound in faq_status.items():
            faq = db.query(KnowledgeFAQ).filter(KnowledgeFAQ.id == faq_id).first()
            if faq:
                faq.stale = not all_bound

    async def sync_document(self, document_id: int, file_path: str, trigger: str = "upload") -> str:
        from backend.db.crud import get_active_document_version, get_document
        from backend.models.observability import IngestionRun

        started_at = datetime.utcnow()
        embedding_stats = {"cache_hits": 0, "generated_count": 0}
        run_db = self._session_factory()
        run = None
        try:
            document = get_document(run_db, document_id)
            if document is not None:
                previous_version = get_active_document_version(run_db, document_id)
                run_trace_id = build_ingestion_trace_id(current_trace_id(), document.id)
                run = run_db.query(IngestionRun).filter(IngestionRun.trace_id == run_trace_id).first()
                if run is None:
                    run = IngestionRun(
                        trace_id=run_trace_id,
                        request_id=current_context().request_id or None,
                        tenant_id=document.tenant_id,
                        kb_id=document.kb_id,
                        document_id=document.id,
                        old_version_id=previous_version.id if previous_version else None,
                        trigger=trigger,
                        processing_fingerprint=self._processing_fingerprint,
                        file_type=document.file_type,
                        file_size=document.file_size or 0,
                        expires_at=started_at + timedelta(days=OBSERVABILITY_CONFIG.summary_retention_days),
                    )
                    run_db.add(run)
                else:
                    run.status = "running"
                    run.error_type = None
                    run.error_message = None
                    run.completed_at = None
                run_db.commit()
                run_db.refresh(run)
            with observe_span("document.ingest", **{
                "document.id": document_id,
                "document.trigger": trigger,
                "document.processing_fingerprint": self._processing_fingerprint,
                "rag.tenant_id": getattr(document, "tenant_id", 0),
                "rag.kb_id": getattr(document, "kb_id", 0),
                "document.file_type": getattr(document, "file_type", ""),
                "document.file_size": getattr(document, "file_size", 0) or 0,
            }):
                result = await self._sync_document_impl(document_id, file_path, trigger, embedding_stats)
            if run is not None:
                refreshed = get_document(run_db, document_id)
                active_version = get_active_document_version(run_db, document_id) if refreshed else None
                old_count = 0
                if run.old_version_id:
                    from backend.models.document import DocumentVersion
                    old_version = run_db.query(DocumentVersion).filter(DocumentVersion.id == run.old_version_id).first()
                    old_count = old_version.chunk_count if old_version else 0
                new_count = refreshed.chunk_count if refreshed else 0
                run.new_version_id = active_version.id if active_version else None
                run.status = "unchanged" if result == "unchanged" else ("completed" if result in {"created", "updated"} else result)
                if run.status == "failed" and refreshed is not None:
                    run.error_type = "DocumentProcessingFailed"
                    run.error_message = (refreshed.error_msg or refreshed.sync_error or "document processing failed")[:1000]
                run.deleted_chunks = old_count if result == "updated" else 0
                run.added_chunks = new_count
                run.total_chunks = new_count
                run.embedding_cache_hits = embedding_stats["cache_hits"]
                run.actual_embedding_count = embedding_stats["generated_count"]
                run.dense_write_count = new_count if result in {"created", "updated"} else 0
                run.sparse_write_count = new_count if result in {"created", "updated"} else 0
                run.completed_at = datetime.utcnow()
                run.published_at = run.completed_at if run.status == "completed" else None
                run.duration_ms = int((run.completed_at - started_at).total_seconds() * 1000)
                run_db.commit()
                INGESTION_DURATION.labels(trigger=trigger, result=run.status).observe(run.duration_ms / 1000)
                INGESTION_CHUNKS.labels(change="added").inc(run.added_chunks)
                INGESTION_CHUNKS.labels(change="deleted").inc(run.deleted_chunks)
            return result
        except Exception as exc:
            if run is not None:
                run.status = "failed"
                run.error_type = type(exc).__name__
                run.error_message = str(exc)[:1000]
                run.completed_at = datetime.utcnow()
                run.duration_ms = int((run.completed_at - started_at).total_seconds() * 1000)
                run_db.commit()
                INGESTION_DURATION.labels(trigger=trigger, result="failed").observe(run.duration_ms / 1000)
            raise
        finally:
            run_db.close()

    async def _sync_document_impl(
        self, document_id: int, file_path: str, trigger: str = "upload",
        embedding_stats: dict[str, int] | None = None,
    ) -> str:
        from datetime import datetime
        from backend.db.crud import (
            create_document_version,
            get_active_document_version,
            get_document,
            update_document_status,
            update_document_version,
        )
        from backend.core.vector_store import SearchFilter

        db = self._session_factory()
        embedding_stats = embedding_stats if embedding_stats is not None else {"cache_hits": 0, "generated_count": 0}
        version = None
        materialized = None
        try:
            doc = get_document(db, document_id)
            if not doc:
                return "missing"

            if self._object_storage is not None and file_path.startswith("s3://"):
                materialized = self._object_storage.materialize(file_path)
                path = materialized.__enter__()
            else:
                path = Path(file_path)
            stat = path.stat()
            with observe_span("file.hash", **{"file.size": stat.st_size}):
                content_hash = compute_file_sha256(path)
            if (
                doc.status == "completed"
                and doc.content_hash == content_hash
                and doc.processing_fingerprint == self._processing_fingerprint
            ):
                doc.file_size = stat.st_size
                doc.source_mtime_ns = stat.st_mtime_ns
                doc.last_seen_at = datetime.utcnow()
                doc.missing_scan_count = 0
                db.commit()
                return "unchanged"

            old_version = get_active_document_version(db, document_id)
            old_chunk_ids = []
            if old_version and old_version.chunk_ids_json:
                old_chunk_ids = json.loads(old_version.chunk_ids_json)

            version_no = max(doc.current_version or 0, old_version.version_no if old_version else 0) + 1
            version = create_document_version(
                db, document_id, version_no, content_hash,
                self._processing_fingerprint, trigger,
            )
            with observe_span("cache.invalidate"):
                self._invalidate_cache(doc.tenant_id, doc.kb_id)
            update_document_status(db, document_id, "processing", error_msg="", progress=5, progress_msg="正在清理旧索引")

            if old_chunk_ids:
                with observe_span("dense.delete", **{"chunk.count": len(old_chunk_ids)}):
                    await self._vector_store.delete(SearchFilter(tenant_id=doc.tenant_id, kb_id=doc.kb_id, chunk_ids=old_chunk_ids))
            with observe_span("dense.delete", **{"document.id": document_id}):
                await self._vector_store.delete(SearchFilter(tenant_id=doc.tenant_id, kb_id=doc.kb_id, source_doc_id=document_id))
            if not old_version and not doc.current_version:
                await self._vector_store.delete(SearchFilter(tenant_id=doc.tenant_id, kb_id=doc.kb_id, filename=doc.filename))
            if await self._vector_store.count(SearchFilter(tenant_id=doc.tenant_id, kb_id=doc.kb_id, source_doc_id=document_id)):
                raise RuntimeError("old document vectors remain after deletion")
            if not old_version and not doc.current_version and await self._vector_store.count(SearchFilter(tenant_id=doc.tenant_id, kb_id=doc.kb_id, filename=doc.filename)):
                raise RuntimeError("old filename vectors remain after deletion")
            with observe_span("sparse.delete", **{"chunk.count": len(old_chunk_ids)}):
                self._retriever.remove_from_index(old_chunk_ids)

            with observe_span("document.parse", **{"document.file_type": doc.file_type}):
                chunks = await self._ingestion(file_path, doc, version_no, content_hash, self._processing_fingerprint)
            with observe_span("document.split", **{"chunk.count": len(chunks)}):
                pass
            with observe_span("chunk.normalize", **{"chunk.count": len(chunks)}):
                assign_document_chunk_identity(
                    chunks, document_id, version_no, content_hash,
                    doc.tenant_id, doc.kb_id, self._processing_fingerprint, doc.source_scope, doc.source_key,
                )
            with observe_span("chunk.diff", **{"chunk.old_count": len(old_chunk_ids), "chunk.new_count": len(chunks)}):
                pass
            update_document_status(db, document_id, "processing", progress=40, progress_msg=f"切割完成（{len(chunks)} 块），正在向量化")

            if chunks:
                with observe_span("embedding.cache_lookup", **{"embedding.requested": len(chunks)}):
                    pass
                with observe_span("embedding.generate", **{"embedding.requested": len(chunks)}):
                    result = await self._embedding_service.embed([chunk.text for chunk in chunks])
                embedding_stats["cache_hits"] += result.cache_hits
                embedding_stats["generated_count"] += result.generated_count
                with observe_span("dense.upsert", **{"chunk.count": len(chunks)}):
                    await self._vector_store.add_chunks(chunks, result.embeddings)
                try:
                    with observe_span("sparse.upsert", **{"chunk.count": len(chunks)}):
                        self._retriever.index_chunks(chunks)
                except Exception:
                    await self._vector_store.delete(SearchFilter(tenant_id=doc.tenant_id, kb_id=doc.kb_id, chunk_ids=[chunk.chunk_id for chunk in chunks]))
                    raise

                from backend.models.document import DocumentChunkSnapshot
                from backend.utils.data_utils import metadata_to_dict
                for chunk, embedding in zip(chunks, result.embeddings):
                    metadata = metadata_to_dict(chunk.metadata)
                    metadata["version_state"] = "history"
                    db.add(DocumentChunkSnapshot(
                        document_id=document_id,
                        document_version=version_no,
                        chunk_id=chunk.chunk_id,
                        content=chunk.text,
                        metadata_json=json.dumps(metadata, ensure_ascii=False),
                        embedding_json=json.dumps(embedding),
                    ))

            summary = self._summary(doc.filename, chunks)
            summary_embedding = []
            if summary:
                summary_result = await self._embedding_service.embed([summary])
                embedding_stats["cache_hits"] += summary_result.cache_hits
                embedding_stats["generated_count"] += summary_result.generated_count
                summary_embedding = summary_result.embeddings[0]
            with observe_span("file.store", **{"storage.operation": "snapshot"}):
                version.snapshot_path = self._snapshot_file(
                    path, doc.tenant_id, doc.kb_id, document_id, version_no,
                )
            version.summary = summary
            version.summary_embedding_json = json.dumps(summary_embedding)

            chunk_ids = [chunk.chunk_id for chunk in chunks]
            with observe_span("index.validate", **{"chunk.expected": len(chunk_ids)}):
                active_count = await self._vector_store.count(SearchFilter(
                    tenant_id=doc.tenant_id, kb_id=doc.kb_id, source_doc_id=document_id,
                ))
                if active_count != len(chunk_ids):
                    raise RuntimeError(f"active vector count mismatch: expected={len(chunk_ids)} actual={active_count}")
            with observe_span("version.publish", **{"document.version": version_no}):
                update_document_version(db, version.id, "active", chunk_ids=chunk_ids)
                if old_version:
                    update_document_version(db, old_version.id, "retired")
            doc = get_document(db, document_id)
            doc.content_hash = content_hash
            doc.file_size = stat.st_size
            doc.source_mtime_ns = stat.st_mtime_ns
            doc.last_seen_at = datetime.utcnow()
            doc.current_version = version_no
            doc.processing_fingerprint = self._processing_fingerprint
            doc.chunk_count = len(chunk_ids)
            doc.status = "completed"
            doc.progress = 100
            doc.progress_msg = "处理完成"
            doc.error_msg = ""
            doc.sync_error = ""
            doc.missing_scan_count = 0
            self._rebind_faqs(db, document_id, version_no)
            db.commit()
            return "updated" if old_version else "created"
        except Exception as exc:
            if version is not None:
                update_document_version(db, version.id, "failed", error_msg=f"{type(exc).__name__}: {exc}")
            update_document_status(db, document_id, "failed", error_msg=f"{type(exc).__name__}: {exc}", progress_msg="处理失败")
            return "failed"
        finally:
            if materialized is not None:
                materialized.__exit__(None, None, None)
            db.close()

    async def delete_document(self, document_id: int, trigger: str = "api") -> bool:
        from backend.db.crud import get_document, get_active_document_version
        from backend.core.vector_store import SearchFilter

        db = self._session_factory()
        try:
            doc = get_document(db, document_id)
            if not doc:
                return False
            self._invalidate_cache(doc.tenant_id, doc.kb_id)
            active = get_active_document_version(db, document_id)
            ids = json.loads(active.chunk_ids_json) if active and active.chunk_ids_json else []
            if ids:
                await self._vector_store.delete(SearchFilter(tenant_id=doc.tenant_id, kb_id=doc.kb_id, chunk_ids=ids))
            await self._vector_store.delete(SearchFilter(tenant_id=doc.tenant_id, kb_id=doc.kb_id, source_doc_id=document_id))
            if not active and not doc.current_version:
                await self._vector_store.delete(SearchFilter(tenant_id=doc.tenant_id, kb_id=doc.kb_id, filename=doc.filename))
            if await self._vector_store.count(SearchFilter(tenant_id=doc.tenant_id, kb_id=doc.kb_id, source_doc_id=document_id)):
                raise RuntimeError("document vectors remain after deletion")
            if not active and not doc.current_version and await self._vector_store.count(SearchFilter(tenant_id=doc.tenant_id, kb_id=doc.kb_id, filename=doc.filename)):
                raise RuntimeError("document filename vectors remain after deletion")
            self._retriever.remove_from_index(ids)
            from backend.models.document import DocumentVersion, DocumentChunkSnapshot, FAQEvidence, KnowledgeFAQ
            for item in db.query(DocumentVersion).filter(DocumentVersion.document_id == document_id).all():
                if item.snapshot_path:
                    if item.snapshot_path.startswith("s3://") and self._object_storage is not None:
                        self._object_storage.delete(item.snapshot_path)
                    else:
                        Path(item.snapshot_path).unlink(missing_ok=True)
            affected_faq_ids = [item[0] for item in db.query(FAQEvidence.faq_id).filter(
                FAQEvidence.document_id == document_id,
            ).distinct().all()]
            db.query(FAQEvidence).filter(FAQEvidence.document_id == document_id).delete(synchronize_session=False)
            db.query(DocumentChunkSnapshot).filter(
                DocumentChunkSnapshot.document_id == document_id,
            ).delete(synchronize_session=False)
            for faq_id in affected_faq_ids:
                remaining = db.query(FAQEvidence).filter(FAQEvidence.faq_id == faq_id).count()
                if not remaining:
                    faq = db.query(KnowledgeFAQ).filter(KnowledgeFAQ.id == faq_id).first()
                    if faq:
                        faq.stale = True
            if doc.file_path and doc.source_scope == "upload":
                if doc.file_path.startswith("s3://") and self._object_storage is not None:
                    self._object_storage.delete(doc.file_path)
                else:
                    Path(doc.file_path).unlink(missing_ok=True)
            db.delete(doc)
            db.commit()
            return True
        finally:
            db.close()


SUPPORTED_SOURCE_SUFFIXES = {
    ".pdf", ".docx", ".doc", ".xlsx", ".xls", ".pptx", ".ppt",
    ".txt", ".md", ".html", ".htm", ".eml", ".png", ".jpg", ".jpeg",
    ".bmp", ".tiff", ".tif",
}


def safe_source_path(root_path: str | Path, relative_path: str) -> Path:
    root = Path(root_path).resolve()
    candidate = (root / relative_path).resolve()
    if candidate != root and root not in candidate.parents:
        raise ValueError("source path escapes configured root")
    return candidate


def scan_source_files(root_path: str | Path) -> list[tuple[str, Path]]:
    root = Path(root_path).resolve()
    if not root.is_dir():
        raise FileNotFoundError(str(root))
    result = []
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SOURCE_SUFFIXES:
            result.append((path.relative_to(root).as_posix(), path))
    return sorted(result, key=lambda item: item[0])


def webhook_signature(secret: str, timestamp: str, body: bytes) -> str:
    import hmac
    payload = timestamp.encode("utf-8") + b"." + body
    return hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()


def verify_webhook_signature(secret: str, timestamp: str, signature: str, body: bytes, max_age_seconds: int = 300) -> bool:
    import hmac
    try:
        age = abs(datetime.utcnow().timestamp() - float(timestamp))
    except ValueError:
        return False
    if age > max_age_seconds:
        return False
    expected = webhook_signature(secret, timestamp, body)
    return hmac.compare_digest(expected, signature)

"""
知识库管理 API：知识库 CRUD + 文档上传/列表/删除/状态查询。

所有接口需要登录。
普通用户只能操作自己的知识库 + 读公共知识库。
管理员可操作所有知识库。
"""

from __future__ import annotations

import asyncio
import os
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, BackgroundTasks, Request
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.config.settings import (
    EMBEDDING_CONFIG, EMBEDDING_CACHE_CONFIG, VECTOR_STORE_CONFIG,
    RAW_DIR, MAX_UPLOAD_SIZE_MB, ALLOW_PUBLIC_KB,
)
from backend.core.access_control import build_security_context, can_manage_kb, can_read_kb
from backend.db.crud import (
    create_kb, list_kbs, get_kb, update_kb, delete_kb,
    create_document, list_documents, get_document, update_document_status,
    delete_document, count_documents, find_document_by_source, create_sync_job,
)
from backend.db.session import get_db
from backend.api.auth import require_user
from backend.models.user import User
from backend.models.document import Document, KnowledgeBaseMember
from backend.utils.logger import get_logger

router = APIRouter(prefix="/api/kb", tags=["knowledge-base"])
_logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# 请求/响应模型
# ---------------------------------------------------------------------------

class KBCreateRequest(BaseModel):
    name: str
    description: str = ""
    is_public: bool = False
    retrieval_backend: str = "retrieval-pipeline"


class KBUpdateRequest(BaseModel):
    name: str | None = None
    description: str | None = None
    is_public: bool | None = None
    retrieval_backend: str | None = None


class KBMemberRequest(BaseModel):
    user_id: int
    role: str = "reader"


class BatchDocRequest(BaseModel):
    doc_ids: list[int]


class RebuildRequest(BaseModel):
    confirm: bool = False


class SourceCreateRequest(BaseModel):
    root_path: str
    scan_interval_seconds: int = Field(default=300, ge=30, le=86400)
    webhook_secret: str = ""


class SourceEventRequest(BaseModel):
    event_id: str
    event_type: str = "upsert"
    relative_path: str


class KBResponse(BaseModel):
    id: int
    name: str
    description: str
    is_public: bool = False
    user_id: int | None = None
    doc_count: int = 0
    created_at: str | None = None
    updated_at: str | None = None
    retrieval_backend: str = "retrieval-pipeline"


class DocumentResponse(BaseModel):
    id: int
    kb_id: int
    filename: str
    file_type: str
    file_size: int
    status: str
    error_msg: str
    chunk_count: int
    progress: int = 0
    progress_msg: str = ""
    created_at: str | None = None
    source_scope: str = "upload"
    source_key: str = ""
    content_hash: str | None = None
    current_version: int = 0
    updated_at: str | None = None


class ChunkResponse(BaseModel):
    chunk_id: str
    text: str
    metadata: dict


class FAQEvidenceRequest(BaseModel):
    document_id: int
    document_version: int
    chunk_id: str
    quote: str


class FAQCreateRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    aliases: list[str] = Field(default_factory=list, max_length=20)
    answer: str = Field(min_length=1)
    enabled: bool = True
    evidences: list[FAQEvidenceRequest] = Field(min_length=1)


class FAQUpdateRequest(BaseModel):
    question: str | None = Field(default=None, min_length=1, max_length=1000)
    aliases: list[str] | None = Field(default=None, max_length=20)
    answer: str | None = Field(default=None, min_length=1)
    enabled: bool | None = None
    evidences: list[FAQEvidenceRequest] | None = None


def _build_document_sync_service():
    from backend.db.session import SessionLocal
    from backend.core.embedding import EmbeddingService
    from backend.core.pipeline_config import RAGPipelineConfig
    from backend.core.vector_store import create_vector_store
    from backend.core.document_sync import DocumentSyncService, build_processing_fingerprint
    from backend.core.retrieval import BM25Index
    from backend.core.layered_cache import get_shared_cache
    from backend.config.settings import RAG_CACHE_CONFIG

    chunker = RAGPipelineConfig().chunker
    embedding_service = EmbeddingService(
        provider=EMBEDDING_CONFIG["provider"],
        config=EMBEDDING_CONFIG,
        cache_config=EMBEDDING_CACHE_CONFIG,
    )
    vector_store = create_vector_store(VECTOR_STORE_CONFIG["provider"], VECTOR_STORE_CONFIG)
    bm25 = BM25Index(db_session_factory=SessionLocal)
    bm25.load()

    async def ingest_for_sync(path, doc, version, content_hash, fingerprint):
        from backend.core.ingestion import ingest_file
        chunks = await asyncio.to_thread(
            ingest_file,
            file_path=path,
            chunk_strategy=chunker.strategy,
            chunk_size=chunker.chunk_size,
            chunk_overlap=chunker.chunk_overlap,
            parent_chunk_size=chunker.parent_chunk_size,
        )
        for chunk in chunks:
            chunk.metadata.filename = doc.filename
            chunk.metadata.kb_id = doc.kb_id
        return chunks

    fingerprint = build_processing_fingerprint(
        EMBEDDING_CONFIG["model"], EMBEDDING_CONFIG["dimensions"],
        chunker.strategy, chunker.chunk_size, chunker.chunk_overlap,
        chunker.parent_chunk_size,
    )
    return DocumentSyncService(
        session_factory=SessionLocal,
        ingestion=ingest_for_sync,
        embedding_service=embedding_service,
        vector_store=vector_store,
        retriever=bm25,
        processing_fingerprint=fingerprint,
        cache=get_shared_cache(RAG_CACHE_CONFIG.model_dump()),
        object_storage=_object_storage(),
    )


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

def _check_kb_owner(kb, user: User, db: Session):
    """校验知识库管理权限：同租户管理员、owner 或 editor。"""
    if not can_manage_kb(db, kb, user):
        raise HTTPException(status_code=403, detail="无权操作此知识库")


def _check_kb_read_access(kb, user: User, db: Session):
    """校验知识库读取权限，公共范围仅限同一租户。"""
    if not can_read_kb(db, kb, user):
        raise HTTPException(status_code=403, detail="无权访问此知识库")


def _check_kb_member_admin(kb, user: User, db: Session):
    """成员管理仅允许同租户管理员、KB 所有者或 owner 成员。"""
    if kb is None or int(kb.tenant_id) != int(user.tenant_id):
        raise HTTPException(status_code=403, detail="无权管理知识库成员")
    if user.role == "admin" or kb.user_id == user.id:
        return
    owner_member = db.query(KnowledgeBaseMember.id).filter(
        KnowledgeBaseMember.tenant_id == user.tenant_id,
        KnowledgeBaseMember.kb_id == kb.id,
        KnowledgeBaseMember.user_id == user.id,
        KnowledgeBaseMember.role == "owner",
    ).first()
    if owner_member is None:
        raise HTTPException(status_code=403, detail="无权管理知识库成员")


def _get_document_kb(doc, db: Session):
    """获取文档所属知识库，避免孤立文档绕过权限检查。"""
    kb = get_kb(db, doc.kb_id)
    if not kb:
        raise HTTPException(status_code=404, detail="知识库不存在")
    return kb


def _invalidate_kb_cache(kb_id: int, tenant_id: int | None = None) -> None:
    from backend.config.settings import RAG_CACHE_CONFIG
    from backend.core.layered_cache import get_shared_cache
    namespace = f"tenant:{tenant_id}:kb:{kb_id}" if tenant_id is not None else f"kb:{kb_id}"
    get_shared_cache(RAG_CACHE_CONFIG.model_dump()).invalidate_namespace(namespace)


def _object_storage():
    from backend.config.settings import OBJECT_STORAGE_CONFIG
    from backend.core.object_storage import create_object_storage
    config = OBJECT_STORAGE_CONFIG.model_dump()
    if config.get("provider", "filesystem").lower() in {"filesystem", "local"}:
        config["root"] = os.getenv("OBJECT_STORAGE_ROOT") or str(RAW_DIR)
    return create_object_storage(config)


def _stored_file_exists(uri: str) -> bool:
    if not uri:
        return False
    if uri.startswith("s3://"):
        return _object_storage().exists(uri)
    return Path(uri).is_file()


def _delete_stored_file(uri: str, object_storage=None) -> None:
    if not uri:
        return
    if uri.startswith("s3://"):
        (object_storage or _object_storage()).delete(uri)
    else:
        Path(uri).unlink(missing_ok=True)


def _faq_payload(faq) -> dict:
    import json
    return {
        "id": faq.id,
        "kb_id": faq.kb_id,
        "question": faq.question,
        "normalized_question": faq.normalized_question,
        "aliases": json.loads(faq.aliases_json or "[]"),
        "answer": faq.answer,
        "enabled": faq.enabled,
        "stale": faq.stale,
        "maintainer_id": faq.maintainer_id,
        "created_at": faq.created_at.isoformat() if faq.created_at else None,
        "updated_at": faq.updated_at.isoformat() if faq.updated_at else None,
        "evidences": [
            {
                "id": item.id,
                "document_id": item.document_id,
                "document_version": item.document_version,
                "chunk_id": item.chunk_id,
                "quote": item.quote,
                "quote_hash": item.quote_hash,
                "start_char": item.start_char,
                "end_char": item.end_char,
            }
            for item in faq.evidences
        ],
    }


def _replace_faq_evidences(db: Session, faq, requests: list[FAQEvidenceRequest]) -> None:
    import hashlib
    import json
    from backend.models.document import DocumentChunkSnapshot, FAQEvidence
    if not requests:
        raise HTTPException(status_code=422, detail="FAQ 必须绑定至少一个有效 Chunk")
    validated = []
    for request in requests:
        snapshot = db.query(DocumentChunkSnapshot).filter(
            DocumentChunkSnapshot.document_id == request.document_id,
            DocumentChunkSnapshot.document_version == request.document_version,
            DocumentChunkSnapshot.chunk_id == request.chunk_id,
        ).first()
        document = get_document(db, request.document_id)
        if not snapshot or not document or document.kb_id != faq.kb_id:
            raise HTTPException(status_code=422, detail="FAQ 证据 Chunk 不存在或不属于当前知识库")
        quote = request.quote.strip()
        if not quote or quote not in snapshot.content:
            raise HTTPException(status_code=422, detail="FAQ quote 必须是 Chunk 原文的精确子串")
        metadata = json.loads(snapshot.metadata_json or "{}")
        start = int(metadata.get("start_char") or 0) + snapshot.content.index(quote)
        validated.append((request, quote, start))
    db.query(FAQEvidence).filter(FAQEvidence.faq_id == faq.id).delete(synchronize_session=False)
    for request, quote, start in validated:
        db.add(FAQEvidence(
            faq_id=faq.id,
            document_id=request.document_id,
            document_version=request.document_version,
            chunk_id=request.chunk_id,
            quote=quote,
            quote_hash=hashlib.sha256(quote.encode("utf-8")).hexdigest(),
            start_char=start,
            end_char=start + len(quote),
        ))
    faq.stale = False


async def _delete_vectors(search_filter) -> int:
    """删除匹配向量；失败时保留业务记录以便重试。"""
    from backend.core.vector_store import create_vector_store

    try:
        vector_store = create_vector_store(VECTOR_STORE_CONFIG["provider"], VECTOR_STORE_CONFIG)
        return await vector_store.delete(search_filter)
    except Exception as exc:
        _logger.exception("删除向量失败: %s", exc)
        raise HTTPException(status_code=503, detail="向量数据操作失败，请稍后重试") from exc

def _kb_to_response(kb, db: Session) -> KBResponse:
    doc_count = count_documents(db, kb_id=kb.id)
    return KBResponse(
        id=kb.id, name=kb.name, description=kb.description,
        is_public=kb.is_public, user_id=kb.user_id,
        doc_count=doc_count,
        created_at=kb.created_at.isoformat() if kb.created_at else None,
        updated_at=kb.updated_at.isoformat() if kb.updated_at else None,
        retrieval_backend=getattr(kb, "retrieval_backend", "retrieval-pipeline"),
    )


def _validate_retrieval_backend(request: Request, backend: str) -> None:
    registry = getattr(request.app.state, "knowledge_backend_registry", None)
    if registry is None or backend not in registry.names():
        raise HTTPException(status_code=400, detail=f"不支持的检索后端: {backend}")


def _document_to_response(doc) -> DocumentResponse:
    return DocumentResponse(
        id=getattr(doc, "id", 0), kb_id=getattr(doc, "kb_id", 0), filename=doc.filename,
        file_type=getattr(doc, "file_type", ""), file_size=getattr(doc, "file_size", 0),
        status=getattr(doc, "status", "pending"), error_msg=getattr(doc, "error_msg", "") or "",
        chunk_count=getattr(doc, "chunk_count", 0), progress=getattr(doc, "progress", 0),
        progress_msg=getattr(doc, "progress_msg", "") or "",
        created_at=(doc.created_at.isoformat() if getattr(doc, "created_at", None) else None),
        source_scope=getattr(doc, "source_scope", "upload") or "upload",
        source_key=getattr(doc, "source_key", None) or doc.filename,
        content_hash=getattr(doc, "content_hash", None),
        current_version=getattr(doc, "current_version", 0) or 0,
        updated_at=(doc.updated_at.isoformat() if getattr(doc, "updated_at", None) else None),
    )


# ---------------------------------------------------------------------------
# 知识库 CRUD
# ---------------------------------------------------------------------------

@router.post("", response_model=KBResponse)
def create_knowledge_base(
    data: KBCreateRequest,
    request: Request,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    """创建知识库（归当前用户所有）。"""
    _validate_retrieval_backend(request, data.retrieval_backend)
    kb = create_kb(
        db,
        data.name,
        data.description,
        user_id=user.id,
        is_public=data.is_public,
        tenant_id=user.tenant_id,
        retrieval_backend=data.retrieval_backend,
    )
    return _kb_to_response(kb, db)


@router.get("", response_model=list[KBResponse])
def list_knowledge_bases(
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    """列出当前租户内调用者可访问的知识库。"""
    kbs = list_kbs(db, user=user, include_public=ALLOW_PUBLIC_KB)
    return [_kb_to_response(kb, db) for kb in kbs]


@router.get("/{kb_id}/members")
def list_kb_members(
    kb_id: int,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    """列出知识库成员，仅成员管理员可访问。"""
    kb = get_kb(db, kb_id)
    if not kb:
        raise HTTPException(status_code=404, detail="知识库不存在")
    _check_kb_member_admin(kb, user, db)
    rows = (
        db.query(KnowledgeBaseMember, User)
        .join(User, User.id == KnowledgeBaseMember.user_id)
        .filter(
            KnowledgeBaseMember.tenant_id == kb.tenant_id,
            KnowledgeBaseMember.kb_id == kb.id,
            User.tenant_id == kb.tenant_id,
        )
        .order_by(KnowledgeBaseMember.created_at.asc())
        .all()
    )
    return [
        {
            "user_id": member.user_id,
            "username": member_user.username,
            "role": member.role,
            "created_at": member.created_at.isoformat() if member.created_at else None,
        }
        for member, member_user in rows
    ]


@router.post("/{kb_id}/members")
def upsert_kb_member(
    kb_id: int,
    data: KBMemberRequest,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    """新增或更新同租户知识库成员。"""
    if data.role not in {"reader", "editor", "owner"}:
        raise HTTPException(status_code=400, detail="成员角色只能是 reader、editor 或 owner")
    kb = get_kb(db, kb_id)
    if not kb:
        raise HTTPException(status_code=404, detail="知识库不存在")
    _check_kb_member_admin(kb, user, db)
    target = db.query(User).filter(
        User.id == data.user_id,
        User.tenant_id == kb.tenant_id,
        User.is_active == True,
    ).first()
    if target is None:
        raise HTTPException(status_code=404, detail="同租户有效用户不存在")
    if kb.user_id == target.id and data.role != "owner":
        raise HTTPException(status_code=400, detail="不能降级知识库原始所有者")
    member = db.query(KnowledgeBaseMember).filter(
        KnowledgeBaseMember.tenant_id == kb.tenant_id,
        KnowledgeBaseMember.kb_id == kb.id,
        KnowledgeBaseMember.user_id == target.id,
    ).first()
    if member is None:
        member = KnowledgeBaseMember(
            tenant_id=kb.tenant_id,
            kb_id=kb.id,
            user_id=target.id,
            role=data.role,
        )
        db.add(member)
    else:
        member.role = data.role
    db.commit()
    db.refresh(member)
    _invalidate_kb_cache(kb.id, kb.tenant_id)
    return {
        "user_id": member.user_id,
        "username": target.username,
        "role": member.role,
        "created_at": member.created_at.isoformat() if member.created_at else None,
    }


@router.delete("/{kb_id}/members/{member_user_id}")
def delete_kb_member(
    kb_id: int,
    member_user_id: int,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    """移除知识库成员，原始所有者不可移除。"""
    kb = get_kb(db, kb_id)
    if not kb:
        raise HTTPException(status_code=404, detail="知识库不存在")
    _check_kb_member_admin(kb, user, db)
    if kb.user_id == member_user_id:
        raise HTTPException(status_code=400, detail="不能移除知识库原始所有者")
    member = db.query(KnowledgeBaseMember).filter(
        KnowledgeBaseMember.tenant_id == kb.tenant_id,
        KnowledgeBaseMember.kb_id == kb.id,
        KnowledgeBaseMember.user_id == member_user_id,
    ).first()
    if member is None:
        raise HTTPException(status_code=404, detail="知识库成员不存在")
    db.delete(member)
    db.commit()
    _invalidate_kb_cache(kb.id, kb.tenant_id)
    return {"ok": True}


@router.get("/{kb_id}", response_model=KBResponse)
def get_knowledge_base(
    kb_id: int,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    """获取知识库详情（需是自己的或公共的，管理员任意）。"""
    kb = get_kb(db, kb_id)
    if not kb:
        raise HTTPException(status_code=404, detail="知识库不存在")
    _check_kb_read_access(kb, user, db)
    return _kb_to_response(kb, db)


@router.put("/{kb_id}", response_model=KBResponse)
def update_knowledge_base(
    kb_id: int,
    data: KBUpdateRequest,
    request: Request,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    """更新知识库（需是 owner 或管理员）。"""
    kb = get_kb(db, kb_id)
    if not kb:
        raise HTTPException(status_code=404, detail="知识库不存在")
    _check_kb_owner(kb, user, db)

    if data.retrieval_backend is not None:
        _validate_retrieval_backend(request, data.retrieval_backend)
    backend_changed = (
        data.retrieval_backend is not None
        and data.retrieval_backend != getattr(kb, "retrieval_backend", "retrieval-pipeline")
    )
    kb = update_kb(db, kb_id, data.name, data.description, data.retrieval_backend)
    if data.is_public is not None:
        kb.is_public = data.is_public
        db.commit()
        db.refresh(kb)
    if backend_changed:
        _invalidate_kb_cache(kb.id, kb.tenant_id)
    return _kb_to_response(kb, db)


@router.delete("/{kb_id}")
async def delete_knowledge_base(
    kb_id: int,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    """删除知识库（需是 owner 或管理员）。"""
    kb = get_kb(db, kb_id)
    if not kb:
        raise HTTPException(status_code=404, detail="知识库不存在")
    _check_kb_owner(kb, user, db)

    from backend.core.vector_store import SearchFilter
    await _delete_vectors(SearchFilter(tenant_id=kb.tenant_id, kb_id=kb_id))

    from backend.core.retrieval import BM25Index
    from backend.db.session import SessionLocal
    bm25 = BM25Index(db_session_factory=SessionLocal)
    bm25.load()
    kb_chunk_ids = [
        chunk_id for chunk_id, metadata in zip(bm25._chunk_ids, bm25._chunk_metadatas)
        if metadata.get("kb_id") == kb_id
    ]
    bm25.remove_from_index(kb_chunk_ids)

    delete_kb(db, kb_id)
    return {"ok": True}


# ---------------------------------------------------------------------------
# 文档管理
# ---------------------------------------------------------------------------

@router.post("/{kb_id}/upload", response_model=DocumentResponse)
async def upload_document(
    kb_id: int,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    """上传文档到知识库（需是 owner 或管理员）。"""
    kb = get_kb(db, kb_id)
    if not kb:
        raise HTTPException(status_code=404, detail="知识库不存在")
    _check_kb_owner(kb, user, db)

    # 只保留文件名，磁盘使用随机名称，避免目录穿越和同名覆盖。
    original_filename = Path((file.filename or "").replace("\\", "/")).name
    if not original_filename or original_filename in {".", ".."}:
        raise HTTPException(status_code=400, detail="文件名无效")

    suffix = Path(original_filename).suffix.lower().lstrip(".")
    file_type_map = {
        "pdf": "pdf", "docx": "docx", "doc": "docx",
        "xlsx": "xlsx", "xls": "xlsx",
        "pptx": "pptx", "ppt": "pptx",
        "txt": "txt", "md": "md",
        "html": "html", "htm": "html",
        "eml": "eml",
        "png": "image", "jpg": "image", "jpeg": "image",
        "bmp": "image", "tiff": "image", "tif": "image",
    }
    if suffix not in file_type_map:
        raise HTTPException(status_code=400, detail=f"不支持的文件类型: {suffix or '无扩展名'}")
    kb_dir = RAW_DIR / str(kb_id)
    kb_dir.mkdir(parents=True, exist_ok=True)
    file_path = kb_dir / f"{uuid4().hex}.{suffix}"
    max_bytes = MAX_UPLOAD_SIZE_MB * 1024 * 1024
    file_size = 0
    try:
        with file_path.open("xb") as output:
            while chunk := await file.read(1024 * 1024):
                file_size += len(chunk)
                if file_size > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"文件大小超过限制（最大 {MAX_UPLOAD_SIZE_MB}MB）",
                    )
                output.write(chunk)
    except Exception:
        file_path.unlink(missing_ok=True)
        raise

    from backend.config.settings import OBJECT_STORAGE_CONFIG
    from backend.core.object_storage import safe_object_key
    storage_config = OBJECT_STORAGE_CONFIG.model_dump()
    object_storage = _object_storage()
    if storage_config.get("provider", "filesystem").lower() in {"filesystem", "local"}:
        object_key = safe_object_key(str(kb_id), file_path.name)
    else:
        object_key = safe_object_key(
            f"tenant-{kb.tenant_id}", f"kb-{kb_id}", "uploads", file_path.name,
        )
    try:
        stored_uri = object_storage.put_file(file_path, object_key, file.content_type)
    except Exception:
        file_path.unlink(missing_ok=True)
        raise HTTPException(status_code=503, detail="对象存储写入失败")
    if Path(stored_uri) != file_path:
        file_path.unlink(missing_ok=True)

    file_type = file_type_map[suffix]
    doc = find_document_by_source(db, kb_id, "upload", original_filename)
    if doc:
        old_uri = getattr(doc, "file_path", "") or ""
        doc.filename = original_filename
        doc.file_type = file_type
        doc.file_size = file_size
        doc.file_path = stored_uri
        doc.status = "pending"
        doc.error_msg = ""
        db.commit()
        if old_uri and old_uri != stored_uri:
            _delete_stored_file(old_uri, object_storage)
    else:
        doc = create_document(
            db, kb_id=kb_id,
            filename=original_filename,
            file_type=file_type,
            file_size=file_size,
            file_path=stored_uri,
            source_scope="upload",
            source_key=original_filename,
        )

    _schedule_document_processing(background_tasks, doc.id, stored_uri, kb_id, getattr(doc, "tenant_id", kb.tenant_id))

    return _document_to_response(doc)


@router.get("/{kb_id}/documents", response_model=list[DocumentResponse])
def list_kb_documents(
    kb_id: int,
    status: str | None = None,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    """列出知识库下的文档（需能访问该知识库）。"""
    kb = get_kb(db, kb_id)
    if not kb:
        raise HTTPException(status_code=404, detail="知识库不存在")
    _check_kb_read_access(kb, user, db)

    docs = list_documents(db, kb_id, status)
    return [_document_to_response(d) for d in docs]


@router.get("/documents/{doc_id}/status")
def get_document_status(
    doc_id: int,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    """查询文档处理状态。"""
    doc = get_document(db, doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="文档不存在")
    _check_kb_read_access(_get_document_kb(doc, db), user, db)
    return {
        "id": doc.id,
        "status": doc.status,
        "error_msg": doc.error_msg or "",
        "chunk_count": doc.chunk_count,
        "progress": doc.progress,
        "progress_msg": doc.progress_msg or "",
    }


@router.post("/documents/{doc_id}/retry")
async def retry_document(
    doc_id: int,
    background_tasks: BackgroundTasks,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    """重新处理失败或已完成的文档（需是 KB owner 或管理员）。"""
    doc = get_document(db, doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="文档不存在")

    _check_kb_owner(_get_document_kb(doc, db), user, db)

    if not _stored_file_exists(doc.file_path):
        raise HTTPException(status_code=400, detail="原始文件不存在，无法重传")

    # 清除旧向量（避免重复）
    from backend.core.vector_store import SearchFilter
    await _delete_vectors(SearchFilter(tenant_id=doc.tenant_id, kb_id=doc.kb_id, filename=doc.filename))

    # 重置状态
    update_document_status(db, doc_id, "pending", error_msg="", chunk_count=0, progress=0, progress_msg="")

    # 重新触发后台处理
    _schedule_document_processing(background_tasks, doc.id, doc.file_path, doc.kb_id, doc.tenant_id)

    return {"ok": True, "message": "已重新提交处理"}


@router.delete("/documents/{doc_id}")
async def delete_kb_document(
    doc_id: int,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    """删除文档及对应向量（需是 KB owner 或管理员）。"""
    doc = get_document(db, doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="文档不存在")

    # 校验 KB 所有权
    _check_kb_owner(_get_document_kb(doc, db), user, db)

    service = _build_document_sync_service()
    if not await service.delete_document(doc_id):
        raise HTTPException(status_code=503, detail="文档索引清理失败，请稍后重试")
    return {"ok": True}


@router.post("/{kb_id}/documents/batch/delete")
async def batch_delete_documents(
    kb_id: int,
    data: BatchDocRequest,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    """批量删除文档及对应向量。"""
    kb = get_kb(db, kb_id)
    if not kb:
        raise HTTPException(status_code=404, detail="知识库不存在")
    _check_kb_owner(kb, user, db)

    deleted, failed = [], []
    for doc_id in data.doc_ids:
        doc = get_document(db, doc_id)
        if not doc or doc.kb_id != kb_id:
            failed.append(doc_id)
            continue
        try:
            if await _build_document_sync_service().delete_document(doc_id):
                deleted.append(doc_id)
            else:
                failed.append(doc_id)
        except Exception:
            failed.append(doc_id)

    return {"ok": True, "deleted": deleted, "failed": failed}


@router.post("/{kb_id}/documents/batch/retry")
async def batch_retry_documents(
    kb_id: int,
    data: BatchDocRequest,
    background_tasks: BackgroundTasks,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    """批量重传文档。"""
    kb = get_kb(db, kb_id)
    if not kb:
        raise HTTPException(status_code=404, detail="知识库不存在")
    _check_kb_owner(kb, user, db)

    retried, failed = [], []
    for doc_id in data.doc_ids:
        doc = get_document(db, doc_id)
        if not doc or doc.kb_id != kb_id:
            failed.append(doc_id)
            continue
        if not _stored_file_exists(doc.file_path):
            failed.append(doc_id)
            continue
        update_document_status(db, doc_id, "pending", error_msg="", chunk_count=0, progress=0, progress_msg="")
        _schedule_document_processing(background_tasks, doc.id, doc.file_path, doc.kb_id, doc.tenant_id)
        retried.append(doc_id)

    return {"ok": True, "retried": retried, "failed": failed}


@router.get("/documents/{doc_id}/chunks", response_model=list[ChunkResponse])
async def get_document_chunks(
    doc_id: int,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    """查看文档的文本块。"""
    doc = get_document(db, doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="文档不存在")

    _check_kb_read_access(_get_document_kb(doc, db), user, db)

    try:
        from backend.core.vector_store import create_vector_store, SearchFilter
        from backend.db.crud import get_active_document_version
        vs = create_vector_store(VECTOR_STORE_CONFIG["provider"], VECTOR_STORE_CONFIG)
        active = get_active_document_version(db, doc.id)
        chunk_ids = []
        if active and active.chunk_ids_json:
            import json
            chunk_ids = json.loads(active.chunk_ids_json)
        if not chunk_ids:
            chunk_ids = [f"{doc.filename}_chunk_{i}" for i in range(doc.chunk_count)]
        search_filter = SearchFilter.from_security_context(
            build_security_context(db, user, doc.kb_id), kb_id=doc.kb_id,
            filename=doc.filename,
        )
        results = await vs.get_by_ids(chunk_ids, search_filter=search_filter)
        if not results:
            results = await vs.search(
                query_embedding=[0.0] * EMBEDDING_CONFIG["dimensions"],
                top_k=doc.chunk_count,
                search_filter=search_filter,
            )
        return [
            ChunkResponse(
                chunk_id=r.chunk_id,
                text=r.text,
                metadata=r.metadata,
            )
            for r in results
        ]
    except Exception as exc:
        _logger.warning("读取文档分块失败 (doc_id=%s): %s", doc_id, exc)
        return []


# ---------------------------------------------------------------------------
# 后台异步处理
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# GET /api/kb/{kb_id}/verify — 知识库质量验证
# ---------------------------------------------------------------------------

@router.get("/{kb_id}/verify")
async def verify_kb_quality(
    kb_id: int,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    """验证知识库质量：元数据完整性、代码块完整性、内容一致性、检索功能。

    管理员可验证任意知识库，普通用户只能验证自己的知识库。
    """
    kb = get_kb(db, kb_id)
    if not kb:
        raise HTTPException(status_code=404, detail="知识库不存在")
    _check_kb_owner(kb, user, db)

    from backend.core.vector_store import create_vector_store, SearchFilter
    from backend.config.settings import VECTOR_STORE_CONFIG

    vs = create_vector_store(VECTOR_STORE_CONFIG["provider"], VECTOR_STORE_CONFIG)
    search_filter = SearchFilter(tenant_id=kb.tenant_id, kb_id=kb_id)

    total_chunks = await vs.count(search_filter)
    if total_chunks == 0:
        return {"kb_id": kb_id, "total_chunks": 0, "message": "知识库为空"}

    # 获取所有 chunks
    all_chunks = await _get_kb_chunks(vs, kb.tenant_id, kb_id, limit=min(total_chunks, 1000))

    results = {
        "kb_id": kb_id,
        "total_chunks": total_chunks,
        "checked_chunks": len(all_chunks),
        "metadata": _verify_metadata(all_chunks),
        "code_blocks": _verify_code_blocks(all_chunks),
        "content": _verify_content(all_chunks),
        "statistics": _verify_stats(all_chunks),
    }
    return results


def _verify_metadata(chunks: list[dict]) -> dict:
    required = ["filename", "file_type", "chunk_index", "section_title", "token_count"]
    issues = 0
    for c in chunks:
        meta = c.get("metadata", {})
        for field in required:
            val = meta.get(field)
            if val is None or val == "":
                issues += 1
    total = len(chunks) * len(required)
    return {"passed": total - issues, "failed": issues, "total_checks": total}


def _verify_code_blocks(chunks: list[dict]) -> dict:
    code_chunks = [c for c in chunks if "```" in c.get("text", "")]
    unclosed = 0
    for c in code_chunks:
        fence_count = c.get("text", "").count("```")
        if fence_count % 2 != 0:
            unclosed += 1
    return {
        "code_chunk_count": len(code_chunks),
        "unclosed_code_blocks": unclosed,
    }


def _verify_content(chunks: list[dict]) -> dict:
    empty = sum(1 for c in chunks if not c.get("text", "").strip())
    very_short = sum(1 for c in chunks if 0 < len(c.get("text", "").strip()) < 20)
    # 重复检测
    seen = set()
    dups = 0
    for c in chunks:
        text_hash = hash(c.get("text", "")[:200])
        if text_hash in seen:
            dups += 1
        seen.add(text_hash)
    return {
        "empty_chunks": empty,
        "very_short_chunks": very_short,
        "duplicate_chunks": dups,
    }


def _verify_stats(chunks: list[dict]) -> dict:
    from collections import Counter
    file_types = Counter(c.get("metadata", {}).get("file_type", "unknown") for c in chunks)
    tokens = [c.get("metadata", {}).get("token_count", 0) for c in chunks]
    tokens = [t for t in tokens if t > 0]
    return {
        "file_types": dict(file_types.most_common(10)),
        "avg_tokens": round(sum(tokens) / max(1, len(tokens)), 0) if tokens else 0,
        "min_tokens": min(tokens) if tokens else 0,
        "max_tokens": max(tokens) if tokens else 0,
    }


async def _get_kb_chunks(vs, tenant_id: int, kb_id: int, limit: int) -> list[dict]:
    """从向量库获取 KB 的所有 chunk。"""
    try:
        client = vs._get_client()
        collection_name = vs._get_collection_name(kb_id, tenant_id)
        collection = client.get_collection(collection_name)
        data = collection.get(include=["documents", "metadatas"], limit=limit)
        chunks = []
        if data and data["ids"]:
            for i, chunk_id in enumerate(data["ids"]):
                chunks.append({
                    "chunk_id": chunk_id,
                    "text": data["documents"][i] if data["documents"] else "",
                    "metadata": data["metadatas"][i] if data["metadatas"] else {},
                })
        return chunks
    except Exception:
        return []


def _task_headers(*, tenant_id: int, kb_id: int, document_id: int | None = None) -> dict:
    from backend.observability.context import current_context
    context = current_context()
    headers = {
        "request_id": context.request_id,
        "tenant_id": tenant_id,
        "kb_id": kb_id,
        "trace_id": context.trace_id,
    }
    if document_id is not None:
        headers["document_id"] = document_id
    try:
        from opentelemetry.propagate import inject
        inject(headers)
    except Exception:
        pass
    return headers


def _schedule_document_processing(background_tasks, doc_id: int, file_path: str, kb_id: int, tenant_id: int) -> None:
    from backend.config.settings import TASK_CONFIG
    if TASK_CONFIG.enabled:
        from backend.tasks.ingestion import process_document
        process_document.apply_async(
            kwargs={
                "doc_id": doc_id,
                "file_path": file_path,
                "kb_id": kb_id,
                "headers": _task_headers(tenant_id=tenant_id, kb_id=kb_id, document_id=doc_id),
            },
            queue=TASK_CONFIG.ingestion_queue,
        )
        return
    background_tasks.add_task(
        _process_document_background,
        doc_id=doc_id,
        file_path=file_path,
        kb_id=kb_id,
    )


def _schedule_source_scan(background_tasks, source_id: int, tenant_id: int, kb_id: int) -> None:
    from backend.config.settings import TASK_CONFIG
    if TASK_CONFIG.enabled:
        from backend.tasks.ingestion import scan_document_sources
        scan_document_sources.apply_async(
            kwargs={
                "source_id": source_id,
                "headers": _task_headers(tenant_id=tenant_id, kb_id=kb_id),
            },
            queue=TASK_CONFIG.ingestion_queue,
        )
        return
    background_tasks.add_task(_scan_document_source, source_id)


def _schedule_sync_job(
    background_tasks, doc_id: int, operation: str, job_id: int,
    tenant_id: int, kb_id: int,
) -> None:
    from backend.config.settings import TASK_CONFIG
    if TASK_CONFIG.enabled:
        from backend.tasks.ingestion import process_document_sync_job
        process_document_sync_job.apply_async(
            kwargs={
                "doc_id": doc_id,
                "operation": operation,
                "job_id": job_id,
                "headers": _task_headers(tenant_id=tenant_id, kb_id=kb_id, document_id=doc_id),
            },
            queue=TASK_CONFIG.ingestion_queue,
        )
        return
    background_tasks.add_task(_process_sync_job, doc_id, operation, job_id)


async def _process_document_background(doc_id: int, file_path: str, kb_id: int, trigger: str = "upload"):
    """Process a document through the versioned vector and BM25 workflow."""
    from backend.db.session import SessionLocal
    from backend.core.ingestion import ingest_file
    from backend.core.embedding import EmbeddingService
    from backend.core.pipeline_config import RAGPipelineConfig
    from backend.core.vector_store import create_vector_store
    from backend.core.document_sync import DocumentSyncService, build_processing_fingerprint
    from backend.core.retrieval import BM25Index
    from backend.core.layered_cache import get_shared_cache
    from backend.config.settings import RAG_CACHE_CONFIG

    chunker = RAGPipelineConfig().chunker
    embedding_service = EmbeddingService(
        provider=EMBEDDING_CONFIG["provider"],
        config=EMBEDDING_CONFIG,
        cache_config=EMBEDDING_CACHE_CONFIG,
    )
    vector_store = create_vector_store(VECTOR_STORE_CONFIG["provider"], VECTOR_STORE_CONFIG)
    bm25 = BM25Index(db_session_factory=SessionLocal)
    bm25.load()

    async def ingest_for_sync(path, doc, version, content_hash, fingerprint):
        chunks = await asyncio.to_thread(
            ingest_file,
            file_path=path,
            chunk_strategy=chunker.strategy,
            chunk_size=chunker.chunk_size,
            chunk_overlap=chunker.chunk_overlap,
            parent_chunk_size=chunker.parent_chunk_size,
        )
        for chunk in chunks:
            chunk.metadata.filename = doc.filename
            chunk.metadata.kb_id = doc.kb_id
        return chunks

    fingerprint = build_processing_fingerprint(
        EMBEDDING_CONFIG["model"], EMBEDDING_CONFIG["dimensions"],
        chunker.strategy, chunker.chunk_size, chunker.chunk_overlap,
        chunker.parent_chunk_size,
    )
    service = DocumentSyncService(
        session_factory=SessionLocal,
        ingestion=ingest_for_sync,
        embedding_service=embedding_service,
        vector_store=vector_store,
        retriever=bm25,
        processing_fingerprint=fingerprint,
        cache=get_shared_cache(RAG_CACHE_CONFIG.model_dump()),
        object_storage=_object_storage(),
    )
    return await service.sync_document(doc_id, file_path, trigger=trigger)


@router.get("/{kb_id}/faqs")
def list_faqs(
    kb_id: int,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    from backend.models.document import KnowledgeFAQ
    kb = get_kb(db, kb_id)
    if not kb:
        raise HTTPException(status_code=404, detail="知识库不存在")
    _check_kb_read_access(kb, user, db)
    rows = db.query(KnowledgeFAQ).filter(KnowledgeFAQ.kb_id == kb_id).order_by(KnowledgeFAQ.updated_at.desc()).all()
    return [_faq_payload(item) for item in rows]


@router.post("/{kb_id}/faqs")
def create_faq(
    kb_id: int,
    data: FAQCreateRequest,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    import json
    from backend.core.query_analysis import normalize_query
    from backend.models.document import KnowledgeFAQ
    kb = get_kb(db, kb_id)
    if not kb:
        raise HTTPException(status_code=404, detail="知识库不存在")
    _check_kb_owner(kb, user, db)
    normalized = normalize_query(data.question)
    if db.query(KnowledgeFAQ).filter(
        KnowledgeFAQ.kb_id == kb_id,
        KnowledgeFAQ.normalized_question == normalized,
    ).first():
        raise HTTPException(status_code=409, detail="标准问题已存在")
    faq = KnowledgeFAQ(
        kb_id=kb_id,
        question=data.question.strip(),
        normalized_question=normalized,
        aliases_json=json.dumps([normalize_query(item) for item in data.aliases], ensure_ascii=False),
        answer=data.answer.strip(),
        enabled=data.enabled,
        maintainer_id=user.id,
    )
    db.add(faq)
    db.flush()
    _replace_faq_evidences(db, faq, data.evidences)
    db.commit()
    db.refresh(faq)
    _invalidate_kb_cache(kb_id, kb.tenant_id)
    return _faq_payload(faq)


@router.post("/{kb_id}/rebuild")
async def rebuild_knowledge_base(
    kb_id: int,
    data: RebuildRequest,
    background_tasks: BackgroundTasks,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    """Queue a controlled rebuild after chunking or embedding architecture changes."""
    kb = get_kb(db, kb_id)
    if not kb:
        raise HTTPException(status_code=404, detail="知识库不存在")
    _check_kb_owner(kb, user, db)
    if not data.confirm:
        raise HTTPException(status_code=422, detail="全量重建必须显式 confirm=true")
    documents = db.query(Document).filter(
        Document.kb_id == kb_id,
        Document.status == "completed",
    ).all()
    queued = 0
    for document in documents:
        if not _stored_file_exists(document.file_path):
            continue
        document.processing_fingerprint = "force-rebuild"
        _schedule_document_processing(
            background_tasks, document.id, document.file_path, kb_id, document.tenant_id,
        )
        queued += 1
    db.commit()
    _invalidate_kb_cache(kb_id, kb.tenant_id)
    return {"ok": True, "queued": queued}


@router.put("/{kb_id}/faqs/{faq_id}")
def update_faq(
    kb_id: int,
    faq_id: int,
    data: FAQUpdateRequest,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    import json
    from backend.core.query_analysis import normalize_query
    from backend.models.document import KnowledgeFAQ
    kb = get_kb(db, kb_id)
    if not kb:
        raise HTTPException(status_code=404, detail="知识库不存在")
    _check_kb_owner(kb, user, db)
    faq = db.query(KnowledgeFAQ).filter(KnowledgeFAQ.id == faq_id, KnowledgeFAQ.kb_id == kb_id).first()
    if not faq:
        raise HTTPException(status_code=404, detail="FAQ 不存在")
    if data.question is not None:
        faq.question = data.question.strip()
        faq.normalized_question = normalize_query(data.question)
    if data.aliases is not None:
        faq.aliases_json = json.dumps([normalize_query(item) for item in data.aliases], ensure_ascii=False)
    if data.answer is not None:
        faq.answer = data.answer.strip()
    if data.enabled is not None:
        faq.enabled = data.enabled
    if data.evidences is not None:
        _replace_faq_evidences(db, faq, data.evidences)
    faq.maintainer_id = user.id
    db.commit()
    db.refresh(faq)
    _invalidate_kb_cache(kb_id, kb.tenant_id)
    return _faq_payload(faq)


@router.delete("/{kb_id}/faqs/{faq_id}")
def delete_faq(
    kb_id: int,
    faq_id: int,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    from backend.models.document import KnowledgeFAQ
    kb = get_kb(db, kb_id)
    if not kb:
        raise HTTPException(status_code=404, detail="知识库不存在")
    _check_kb_owner(kb, user, db)
    faq = db.query(KnowledgeFAQ).filter(KnowledgeFAQ.id == faq_id, KnowledgeFAQ.kb_id == kb_id).first()
    if not faq:
        raise HTTPException(status_code=404, detail="FAQ 不存在")
    db.delete(faq)
    db.commit()
    _invalidate_kb_cache(kb_id, kb.tenant_id)
    return {"ok": True}


@router.post("/{kb_id}/faqs/{faq_id}/rebind")
def rebind_faq(
    kb_id: int,
    faq_id: int,
    data: list[FAQEvidenceRequest],
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    from backend.models.document import KnowledgeFAQ
    kb = get_kb(db, kb_id)
    if not kb:
        raise HTTPException(status_code=404, detail="知识库不存在")
    _check_kb_owner(kb, user, db)
    faq = db.query(KnowledgeFAQ).filter(KnowledgeFAQ.id == faq_id, KnowledgeFAQ.kb_id == kb_id).first()
    if not faq:
        raise HTTPException(status_code=404, detail="FAQ 不存在")
    _replace_faq_evidences(db, faq, data)
    db.commit()
    db.refresh(faq)
    _invalidate_kb_cache(kb_id, kb.tenant_id)
    return _faq_payload(faq)


@router.get("/documents/{document_id}/versions/{version_no}/chunks/{chunk_id}/context")
def get_chunk_context(
    document_id: int,
    version_no: int,
    chunk_id: str,
    window: int = 1,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    import json
    from backend.models.document import DocumentChunkSnapshot, DocumentVersion
    document = get_document(db, document_id)
    if not document:
        raise HTTPException(status_code=404, detail="文档不存在")
    _check_kb_read_access(_get_document_kb(document, db), user, db)
    window = max(0, min(window, 3))
    version = db.query(DocumentVersion).filter(
        DocumentVersion.document_id == document_id,
        DocumentVersion.version_no == version_no,
    ).first()
    snapshot = db.query(DocumentChunkSnapshot).filter(
        DocumentChunkSnapshot.document_id == document_id,
        DocumentChunkSnapshot.document_version == version_no,
        DocumentChunkSnapshot.chunk_id == chunk_id,
    ).first()
    if not version or not snapshot:
        raise HTTPException(status_code=404, detail="版本 Chunk 不存在")
    all_rows = db.query(DocumentChunkSnapshot).filter(
        DocumentChunkSnapshot.document_id == document_id,
        DocumentChunkSnapshot.document_version == version_no,
    ).order_by(DocumentChunkSnapshot.id).all()
    position = next(index for index, item in enumerate(all_rows) if item.id == snapshot.id)

    def serialize(item):
        metadata = json.loads(item.metadata_json or "{}")
        return {
            "chunk_id": item.chunk_id,
            "quote": item.content,
            "page": metadata.get("page"),
            "section": metadata.get("section_title"),
            "heading_path": metadata.get("heading_path") or [],
            "start_char": metadata.get("start_char", 0),
            "end_char": metadata.get("end_char", 0),
        }
    neighbors = all_rows[max(0, position - window):position] + all_rows[position + 1:position + window + 1]
    return {
        "document_id": document_id,
        "document_version": version_no,
        "content_hash": version.content_hash,
        "filename": document.filename,
        **serialize(snapshot),
        "neighbors": [serialize(item) for item in neighbors],
    }


@router.post("/{kb_id}/sources")
def create_document_source(
    kb_id: int,
    data: SourceCreateRequest,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    from backend.models.document import DocumentSource
    from backend.config.settings import DOCUMENT_SYNC_ALLOWED_ROOTS

    kb = get_kb(db, kb_id)
    if not kb:
        raise HTTPException(status_code=404, detail="知识库不存在")
    _check_kb_owner(kb, user, db)
    root = Path(data.root_path).resolve()
    allowed = [Path(item).resolve() for item in DOCUMENT_SYNC_ALLOWED_ROOTS]
    if allowed and not any(root == item or item in root.parents for item in allowed):
        raise HTTPException(status_code=400, detail="目录不在允许的同步根目录内")
    if not root.is_dir():
        raise HTTPException(status_code=400, detail="同步目录不存在")
    source = DocumentSource(
        kb_id=kb_id, root_path=str(root),
        scan_interval_seconds=data.scan_interval_seconds,
        webhook_secret=data.webhook_secret,
    )
    db.add(source)
    db.commit()
    db.refresh(source)
    return {"id": source.id, "kb_id": source.kb_id, "root_path": source.root_path,
            "scan_interval_seconds": source.scan_interval_seconds, "enabled": source.enabled}


@router.get("/{kb_id}/sources")
def list_document_sources(
    kb_id: int,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    from backend.models.document import DocumentSource
    kb = get_kb(db, kb_id)
    if not kb:
        raise HTTPException(status_code=404, detail="知识库不存在")
    _check_kb_owner(kb, user, db)
    sources = db.query(DocumentSource).filter(DocumentSource.kb_id == kb_id).all()
    return [{"id": s.id, "kb_id": s.kb_id, "root_path": s.root_path,
             "scan_interval_seconds": s.scan_interval_seconds, "enabled": s.enabled,
             "last_scan_at": s.last_scan_at.isoformat() if s.last_scan_at else None,
             "last_scan_status": s.last_scan_status, "last_scan_error": s.last_scan_error or ""}
            for s in sources]


@router.post("/sources/{source_id}/scan")
async def scan_document_source(
    source_id: int,
    background_tasks: BackgroundTasks,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    from backend.models.document import DocumentSource
    source = db.query(DocumentSource).filter(DocumentSource.id == source_id).first()
    if not source:
        raise HTTPException(status_code=404, detail="同步源不存在")
    _check_kb_owner(get_kb(db, source.kb_id), user, db)
    kb = get_kb(db, source.kb_id)
    _schedule_source_scan(background_tasks, source_id, kb.tenant_id, source.kb_id)
    return {"ok": True, "status": "queued"}


@router.post("/sources/{source_id}/events")
async def document_source_webhook(
    source_id: int,
    request: Request,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
):
    from backend.models.document import DocumentSource
    from backend.core.document_sync import verify_webhook_signature, safe_source_path
    source = db.query(DocumentSource).filter(DocumentSource.id == source_id).first()
    if not source or not source.enabled:
        raise HTTPException(status_code=404, detail="同步源不存在")
    body = await request.body()
    timestamp = request.headers.get("X-RAG-Timestamp", "")
    signature = request.headers.get("X-RAG-Signature", "")
    if not source.webhook_secret or not verify_webhook_signature(source.webhook_secret, timestamp, signature, body):
        raise HTTPException(status_code=401, detail="Webhook 签名无效")
    try:
        data = SourceEventRequest.model_validate_json(body)
        path = safe_source_path(source.root_path, data.relative_path)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail="事件路径或请求体无效") from exc
    if data.event_type not in {"upsert", "delete"}:
        raise HTTPException(status_code=400, detail="不支持的事件类型")
    doc = find_document_by_source(db, source.kb_id, f"source:{source.id}", data.relative_path)
    if data.event_type == "upsert":
        if not path.is_file():
            raise HTTPException(status_code=404, detail="事件文件不存在")
        if not doc:
            doc = create_document(
                db, source.kb_id, Path(data.relative_path).name,
                file_type=Path(data.relative_path).suffix.lstrip("."),
                file_size=path.stat().st_size, file_path=str(path),
                source_scope=f"source:{source.id}", source_key=data.relative_path,
            )
        else:
            doc.file_path = str(path)
            db.commit()
        job = create_sync_job(db, doc.id, "upsert", "webhook", source.id, data.event_id)
    else:
        if doc:
            job = create_sync_job(db, doc.id, "delete", "webhook", source.id, data.event_id)
        else:
            job = None
    if doc and job and job.status == "pending":
        job.status = "queued"
        db.commit()
        _schedule_sync_job(
            background_tasks, doc.id, data.event_type, job.id, doc.tenant_id, doc.kb_id,
        )
    return {"ok": True, "status": "queued"}


async def _scan_document_source(source_id: int):
    from backend.db.session import SessionLocal
    from backend.models.document import DocumentSource
    from backend.core.document_sync import scan_source_files, safe_source_path
    db = SessionLocal()
    try:
        source = db.query(DocumentSource).filter(DocumentSource.id == source_id).first()
        if not source:
            return
        files = scan_source_files(source.root_path)
        seen = set()
        for relative_path, path in files:
            seen.add(relative_path)
            doc = find_document_by_source(db, source.kb_id, f"source:{source.id}", relative_path)
            if not doc:
                doc = create_document(
                    db, source.kb_id, path.name,
                    file_type=path.suffix.lstrip("."), file_size=path.stat().st_size,
                    file_path=str(safe_source_path(source.root_path, relative_path)),
                    source_scope=f"source:{source.id}", source_key=relative_path,
                )
            elif doc.source_mtime_ns == path.stat().st_mtime_ns and doc.file_size == path.stat().st_size:
                continue
            job = create_sync_job(db, doc.id, "upsert", "polling", source.id)
            job.status = "queued"
            db.commit()
            await _process_sync_job(doc.id, "upsert", job.id)
        source_docs = db.query(Document).filter(
            Document.kb_id == source.kb_id,
            Document.source_scope == f"source:{source.id}",
        ).all()
        for doc in source_docs:
            if doc.source_key in seen:
                doc.missing_scan_count = 0
                continue
            doc.missing_scan_count = (doc.missing_scan_count or 0) + 1
            if doc.missing_scan_count >= 2:
                job = create_sync_job(db, doc.id, "delete", "polling", source.id)
                job.status = "queued"
                db.commit()
                await _process_sync_job(doc.id, "delete", job.id)
        source.last_scan_at = datetime.utcnow()
        source.last_scan_status = "completed"
        source.last_scan_error = ""
        db.commit()
    except Exception as exc:
        source = db.query(DocumentSource).filter(DocumentSource.id == source_id).first()
        if source:
            source.last_scan_at = datetime.utcnow()
            source.last_scan_status = "failed"
            source.last_scan_error = str(exc)
            db.commit()
    finally:
        db.close()


async def _process_sync_job(doc_id: int, operation: str, job_id: int | None = None):
    from backend.db.session import SessionLocal
    from backend.db.crud import update_sync_job
    session = SessionLocal()
    try:
        if job_id:
            update_sync_job(session, job_id, "processing")
        doc = get_document(session, doc_id)
        if not doc:
            return
        if operation == "delete":
            await _build_document_sync_service().delete_document(doc.id, trigger="polling")
        else:
            result = await _process_document_background(doc.id, doc.file_path, doc.kb_id)
            if result == "failed":
                raise RuntimeError("document synchronization failed")
        if job_id:
            update_sync_job(session, job_id, "completed")
    except Exception as exc:
        if job_id:
            update_sync_job(session, job_id, "failed", str(exc))
        raise
    finally:
        session.close()

"""
数据模型：知识库和文档的 SQLAlchemy ORM 模型。
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import Column, Integer, String, Boolean, DateTime, ForeignKey, Text, UniqueConstraint, Index, Float
from sqlalchemy.orm import relationship

# 使用统一的 Base，避免多表注册冲突
from backend.models.user import Base


class KnowledgeBase(Base):
    """知识库"""
    __tablename__ = "knowledge_bases"

    tenant_id = Column(Integer, ForeignKey("tenants.id", ondelete="RESTRICT"), nullable=False, default=1, index=True)

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True, index=True)  # 所有者
    name = Column(String(200), nullable=False)
    description = Column(String(1000), default="")
    retrieval_backend = Column(String(100), default="retrieval-pipeline", nullable=False)
    is_public = Column(Boolean, default=False)  # 公共知识库：所有用户可读
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    documents = relationship("Document", back_populates="kb", cascade="all, delete-orphan")

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "tenant_id": self.tenant_id,
            "user_id": self.user_id,
            "name": self.name,
            "description": self.description,
            "retrieval_backend": self.retrieval_backend,
            "is_public": self.is_public,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


class Document(Base):
    """文档"""
    __tablename__ = "documents"

    tenant_id = Column(Integer, ForeignKey("tenants.id", ondelete="RESTRICT"), nullable=False, default=1, index=True)

    id = Column(Integer, primary_key=True, autoincrement=True)
    kb_id = Column(Integer, ForeignKey("knowledge_bases.id", ondelete="CASCADE"), nullable=False)
    filename = Column(String(500), nullable=False)
    file_type = Column(String(50), default="")
    file_size = Column(Integer, default=0)
    file_path = Column(String(1000), default="")
    status = Column(String(20), default="pending")  # pending / processing / completed / failed
    error_msg = Column(String(1000), default="")
    chunk_count = Column(Integer, default=0)
    progress = Column(Integer, default=0)  # 0-100 百分比
    progress_msg = Column(String(200), default="")  # 当前阶段描述
    created_at = Column(DateTime, default=datetime.utcnow)
    source_scope = Column(String(100), default="upload", nullable=False)
    source_key = Column(String(1000), default="", nullable=False)
    content_hash = Column(String(64), nullable=True, index=True)
    source_mtime_ns = Column(Integer, nullable=True)
    last_seen_at = Column(DateTime, nullable=True)
    current_version = Column(Integer, default=0, nullable=False)
    processing_fingerprint = Column(String(128), nullable=True)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    missing_scan_count = Column(Integer, default=0, nullable=False)
    sync_error = Column(String(1000), default="")

    kb = relationship("KnowledgeBase", back_populates="documents")

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "tenant_id": self.tenant_id,
            "kb_id": self.kb_id,
            "filename": self.filename,
            "file_type": self.file_type,
            "file_size": self.file_size,
            "status": self.status,
            "error_msg": self.error_msg,
            "chunk_count": self.chunk_count,
            "progress": self.progress,
            "progress_msg": self.progress_msg,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "source_scope": self.source_scope,
            "source_key": self.source_key,
            "content_hash": self.content_hash,
            "source_mtime_ns": self.source_mtime_ns,
            "last_seen_at": self.last_seen_at.isoformat() if self.last_seen_at else None,
            "current_version": self.current_version,
            "processing_fingerprint": self.processing_fingerprint,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
            "missing_scan_count": self.missing_scan_count,
            "sync_error": self.sync_error or "",
        }


class DocumentVersion(Base):
    __tablename__ = "document_versions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    document_id = Column(Integer, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True)
    version_no = Column(Integer, nullable=False)
    content_hash = Column(String(64), nullable=False, index=True)
    processing_fingerprint = Column(String(128), nullable=False)
    chunk_ids_json = Column(Text, default="[]", nullable=False)
    chunk_count = Column(Integer, default=0, nullable=False)
    status = Column(String(20), default="processing", nullable=False)
    trigger = Column(String(30), default="upload", nullable=False)
    error_msg = Column(String(1000), default="")
    created_at = Column(DateTime, default=datetime.utcnow)
    activated_at = Column(DateTime, nullable=True)
    snapshot_path = Column(String(1000), default="")
    summary = Column(Text, default="")
    summary_embedding_json = Column(Text, default="[]")

    __table_args__ = (
        UniqueConstraint("document_id", "version_no", name="uq_document_version"),
        Index("ix_document_version_status", "document_id", "status"),
    )


class DocumentSource(Base):
    __tablename__ = "document_sources"

    id = Column(Integer, primary_key=True, autoincrement=True)
    kb_id = Column(Integer, ForeignKey("knowledge_bases.id", ondelete="CASCADE"), nullable=False, index=True)
    root_path = Column(String(1000), nullable=False)
    scan_interval_seconds = Column(Integer, default=300, nullable=False)
    enabled = Column(Boolean, default=True, nullable=False)
    webhook_secret = Column(String(200), default="")
    last_scan_at = Column(DateTime, nullable=True)
    last_scan_status = Column(String(20), default="never")
    last_scan_error = Column(String(1000), default="")
    created_at = Column(DateTime, default=datetime.utcnow)


class DocumentSyncJob(Base):
    __tablename__ = "document_sync_jobs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    document_id = Column(Integer, ForeignKey("documents.id", ondelete="CASCADE"), nullable=True, index=True)
    source_id = Column(Integer, ForeignKey("document_sources.id", ondelete="SET NULL"), nullable=True)
    operation = Column(String(20), nullable=False)
    trigger = Column(String(30), nullable=False)
    event_id = Column(String(200), nullable=True, unique=True)
    target_hash = Column(String(64), nullable=True)
    status = Column(String(20), default="pending", nullable=False, index=True)
    attempts = Column(Integer, default=0, nullable=False)
    available_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    locked_at = Column(DateTime, nullable=True)
    error_msg = Column(String(1000), default="")
    created_at = Column(DateTime, default=datetime.utcnow)


class DocumentChunkSnapshot(Base):
    __tablename__ = "document_chunk_snapshots"

    id = Column(Integer, primary_key=True, autoincrement=True)
    document_id = Column(Integer, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True)
    document_version = Column(Integer, nullable=False, index=True)
    chunk_id = Column(String(200), nullable=False, unique=True, index=True)
    content = Column(Text, nullable=False)
    metadata_json = Column(Text, default="{}", nullable=False)
    embedding_json = Column(Text, default="[]", nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (Index("ix_chunk_snapshot_doc_version", "document_id", "document_version"),)


class KnowledgeFAQ(Base):
    __tablename__ = "knowledge_faqs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    kb_id = Column(Integer, ForeignKey("knowledge_bases.id", ondelete="CASCADE"), nullable=False, index=True)
    question = Column(String(1000), nullable=False)
    normalized_question = Column(String(1000), nullable=False, index=True)
    aliases_json = Column(Text, default="[]", nullable=False)
    answer = Column(Text, nullable=False)
    enabled = Column(Boolean, default=True, nullable=False)
    stale = Column(Boolean, default=False, nullable=False)
    maintainer_id = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    __table_args__ = (UniqueConstraint("kb_id", "normalized_question", name="uq_kb_faq_question"),)

    evidences = relationship("FAQEvidence", cascade="all, delete-orphan")


class FAQEvidence(Base):
    __tablename__ = "faq_evidence"

    id = Column(Integer, primary_key=True, autoincrement=True)
    faq_id = Column(Integer, ForeignKey("knowledge_faqs.id", ondelete="CASCADE"), nullable=False, index=True)
    document_id = Column(Integer, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True)
    document_version = Column(Integer, nullable=False)
    chunk_id = Column(String(200), nullable=False, index=True)
    quote = Column(Text, nullable=False)
    quote_hash = Column(String(64), nullable=False, index=True)
    start_char = Column(Integer, nullable=False)
    end_char = Column(Integer, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (UniqueConstraint("faq_id", "chunk_id", name="uq_faq_chunk_evidence"),)


class KnowledgeBaseMember(Base):
    __tablename__ = "knowledge_base_members"

    id = Column(Integer, primary_key=True, autoincrement=True)
    tenant_id = Column(Integer, ForeignKey("tenants.id", ondelete="CASCADE"), nullable=False, index=True)
    kb_id = Column(Integer, ForeignKey("knowledge_bases.id", ondelete="CASCADE"), nullable=False, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    role = Column(String(20), default="reader", nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (UniqueConstraint("kb_id", "user_id", name="uq_kb_member"),)

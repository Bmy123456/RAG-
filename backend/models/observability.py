from __future__ import annotations

from datetime import datetime

from sqlalchemy import Boolean, Column, DateTime, Float, Index, Integer, String, Text, UniqueConstraint

from backend.models.user import Base


class RAGQueryRun(Base):
    __tablename__ = "rag_query_runs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    trace_id = Column(String(32), nullable=False, unique=True, index=True)
    request_id = Column(String(36), nullable=False, unique=True, index=True)
    conversation_id = Column(String(100), nullable=True, index=True)
    tenant_id = Column(Integer, nullable=False, index=True)
    kb_id = Column(Integer, nullable=True, index=True)
    user_id_hash = Column(String(64), nullable=False, index=True)
    rag_mode = Column(String(20), default="standard", nullable=False)
    retrieval_strategy = Column(String(50), nullable=True)
    retrieval_backend = Column(String(100), default="retrieval-pipeline", nullable=False)
    pipeline_fingerprint = Column(String(128), nullable=True, index=True)
    model = Column(String(100), nullable=True)
    prompt_version = Column(String(100), nullable=True)
    status = Column(String(20), default="running", nullable=False, index=True)
    error_type = Column(String(100), nullable=True)
    total_duration_ms = Column(Integer, default=0, nullable=False)
    ttft_ms = Column(Integer, nullable=True)
    prompt_tokens = Column(Integer, default=0, nullable=False)
    completion_tokens = Column(Integer, default=0, nullable=False)
    total_tokens = Column(Integer, default=0, nullable=False)
    cost_usd = Column(Float, default=0.0, nullable=False)
    claim_count = Column(Integer, default=0, nullable=False)
    citation_count = Column(Integer, default=0, nullable=False)
    unsupported_claim_count = Column(Integer, default=0, nullable=False)
    abstained = Column(Boolean, default=False, nullable=False)
    cache_type = Column(String(30), nullable=True)
    question_redacted = Column(Text, nullable=True)
    answer_redacted = Column(Text, nullable=True)
    question_encrypted = Column(Text, nullable=True)
    answer_encrypted = Column(Text, nullable=True)
    metadata_json = Column(Text, default="{}", nullable=False)
    started_at = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)
    completed_at = Column(DateTime, nullable=True)
    sensitive_expires_at = Column(DateTime, nullable=True, index=True)
    expires_at = Column(DateTime, nullable=True, index=True)

    __table_args__ = (
        Index("ix_rag_query_runs_tenant_started", "tenant_id", "started_at"),
        Index("ix_rag_query_runs_tenant_status", "tenant_id", "status"),
    )


class RAGRetrievalResult(Base):
    __tablename__ = "rag_retrieval_results"

    id = Column(Integer, primary_key=True, autoincrement=True)
    query_run_id = Column(Integer, nullable=False, index=True)
    tenant_id = Column(Integer, nullable=False, index=True)
    kb_id = Column(Integer, nullable=True, index=True)
    rank = Column(Integer, nullable=False)
    document_id = Column(Integer, nullable=True, index=True)
    document_version = Column(Integer, nullable=True)
    content_hash = Column(String(64), nullable=True)
    chunk_id = Column(String(255), nullable=False)
    dense_rank = Column(Integer, nullable=True)
    dense_score = Column(Float, nullable=True)
    sparse_rank = Column(Integer, nullable=True)
    sparse_score = Column(Float, nullable=True)
    fusion_rank = Column(Integer, nullable=True)
    fusion_score = Column(Float, nullable=True)
    rerank_rank = Column(Integer, nullable=True)
    rerank_score = Column(Float, nullable=True)
    included_in_context = Column(Boolean, default=False, nullable=False)
    cited = Column(Boolean, default=False, nullable=False)
    neighbor = Column(Boolean, default=False, nullable=False)
    start_char = Column(Integer, nullable=True)
    end_char = Column(Integer, nullable=True)
    metadata_json = Column(Text, default="{}", nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    __table_args__ = (
        UniqueConstraint("query_run_id", "rank", name="uq_rag_retrieval_run_rank"),
        Index("ix_rag_retrieval_tenant_run", "tenant_id", "query_run_id"),
    )


class RAGEvaluation(Base):
    __tablename__ = "rag_evaluations"

    id = Column(Integer, primary_key=True, autoincrement=True)
    query_run_id = Column(Integer, nullable=True, index=True)
    evaluation_run_id = Column(Integer, nullable=True, index=True)
    tenant_id = Column(Integer, nullable=False, index=True)
    kb_id = Column(Integer, nullable=True, index=True)
    metric_name = Column(String(100), nullable=False, index=True)
    score = Column(Float, nullable=True)
    passed = Column(Boolean, nullable=True)
    evaluator = Column(String(100), nullable=False)
    evaluator_model = Column(String(100), nullable=True)
    prompt_version = Column(String(100), nullable=True)
    details_json = Column(Text, default="{}", nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)


class IngestionRun(Base):
    __tablename__ = "ingestion_runs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    trace_id = Column(String(32), nullable=False, unique=True, index=True)
    request_id = Column(String(36), nullable=True, index=True)
    tenant_id = Column(Integer, nullable=False, index=True)
    kb_id = Column(Integer, nullable=False, index=True)
    document_id = Column(Integer, nullable=True, index=True)
    old_version_id = Column(Integer, nullable=True)
    new_version_id = Column(Integer, nullable=True)
    trigger = Column(String(30), nullable=False)
    processing_fingerprint = Column(String(128), nullable=True, index=True)
    file_type = Column(String(50), nullable=True)
    file_size = Column(Integer, default=0, nullable=False)
    status = Column(String(20), default="running", nullable=False, index=True)
    failed_stage = Column(String(100), nullable=True)
    error_type = Column(String(100), nullable=True)
    error_message = Column(String(1000), nullable=True)
    added_chunks = Column(Integer, default=0, nullable=False)
    modified_chunks = Column(Integer, default=0, nullable=False)
    deleted_chunks = Column(Integer, default=0, nullable=False)
    reused_chunks = Column(Integer, default=0, nullable=False)
    total_chunks = Column(Integer, default=0, nullable=False)
    embedding_cache_hits = Column(Integer, default=0, nullable=False)
    actual_embedding_count = Column(Integer, default=0, nullable=False)
    dense_write_count = Column(Integer, default=0, nullable=False)
    sparse_write_count = Column(Integer, default=0, nullable=False)
    duration_ms = Column(Integer, default=0, nullable=False)
    metadata_json = Column(Text, default="{}", nullable=False)
    started_at = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)
    published_at = Column(DateTime, nullable=True)
    completed_at = Column(DateTime, nullable=True)
    expires_at = Column(DateTime, nullable=True, index=True)

    __table_args__ = (Index("ix_ingestion_runs_tenant_started", "tenant_id", "started_at"),)


class IngestionAttempt(Base):
    __tablename__ = "ingestion_attempts"

    id = Column(Integer, primary_key=True, autoincrement=True)
    ingestion_run_id = Column(Integer, nullable=False, index=True)
    attempt_no = Column(Integer, nullable=False)
    worker_id = Column(String(200), nullable=True)
    status = Column(String(20), nullable=False)
    failed_stage = Column(String(100), nullable=True)
    error_type = Column(String(100), nullable=True)
    error_message = Column(String(1000), nullable=True)
    started_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    completed_at = Column(DateTime, nullable=True)

    __table_args__ = (UniqueConstraint("ingestion_run_id", "attempt_no", name="uq_ingestion_attempt"),)


class EvaluationDataset(Base):
    __tablename__ = "evaluation_datasets"

    id = Column(Integer, primary_key=True, autoincrement=True)
    tenant_id = Column(Integer, nullable=False, index=True)
    kb_id = Column(Integer, nullable=True, index=True)
    name = Column(String(200), nullable=False)
    description = Column(Text, default="", nullable=False)
    version = Column(Integer, default=1, nullable=False)
    is_active = Column(Boolean, default=True, nullable=False)
    created_by = Column(Integer, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    __table_args__ = (UniqueConstraint("tenant_id", "name", "version", name="uq_eval_dataset_version"),)


class EvaluationDatasetItem(Base):
    __tablename__ = "evaluation_dataset_items"

    id = Column(Integer, primary_key=True, autoincrement=True)
    dataset_id = Column(Integer, nullable=False, index=True)
    question = Column(Text, nullable=False)
    reference_answer = Column(Text, nullable=True)
    relevant_document_ids_json = Column(Text, default="[]", nullable=False)
    relevant_chunk_ids_json = Column(Text, default="[]", nullable=False)
    metadata_json = Column(Text, default="{}", nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class EvaluationRun(Base):
    __tablename__ = "evaluation_runs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    tenant_id = Column(Integer, nullable=False, index=True)
    dataset_id = Column(Integer, nullable=False, index=True)
    name = Column(String(200), nullable=False)
    status = Column(String(20), default="pending", nullable=False, index=True)
    started_by = Column(Integer, nullable=True)
    pipeline_fingerprint = Column(String(128), nullable=True)
    configuration_json = Column(Text, default="{}", nullable=False)
    summary_json = Column(Text, default="{}", nullable=False)
    started_at = Column(DateTime, nullable=True)
    completed_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class EvaluationVariant(Base):
    __tablename__ = "evaluation_variants"

    id = Column(Integer, primary_key=True, autoincrement=True)
    evaluation_run_id = Column(Integer, nullable=False, index=True)
    name = Column(String(100), nullable=False)
    strategy = Column(String(100), nullable=False)
    configuration_json = Column(Text, default="{}", nullable=False)
    metrics_json = Column(Text, default="{}", nullable=False)
    latency_ms = Column(Integer, default=0, nullable=False)
    cost_usd = Column(Float, default=0.0, nullable=False)

    __table_args__ = (UniqueConstraint("evaluation_run_id", "name", name="uq_evaluation_variant"),)


class ExperimentRun(Base):
    __tablename__ = "experiment_runs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    tenant_id = Column(Integer, nullable=False, index=True)
    evaluation_run_id = Column(Integer, nullable=True, index=True)
    name = Column(String(200), nullable=False)
    baseline_variant_id = Column(Integer, nullable=True)
    candidate_variant_id = Column(Integer, nullable=True)
    status = Column(String(20), default="pending", nullable=False)
    comparison_json = Column(Text, default="{}", nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    completed_at = Column(DateTime, nullable=True)

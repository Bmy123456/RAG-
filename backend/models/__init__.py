# 统一导入所有 ORM 模型，确保 Base.metadata 包含全部表定义。
from backend.models.user import Base, User, Tenant
from backend.models.document import (
    KnowledgeBase, Document, DocumentVersion, DocumentSource, DocumentSyncJob,
    DocumentChunkSnapshot, KnowledgeFAQ, FAQEvidence, KnowledgeBaseMember,
)
from backend.models.feedback import Feedback, QueryLog
from backend.models.bm25 import BM25Persist
from backend.models.token_blacklist import TokenBlacklist
from backend.models.observability import (
    RAGQueryRun, RAGRetrievalResult, RAGEvaluation, IngestionRun, IngestionAttempt,
    EvaluationDataset, EvaluationDatasetItem, EvaluationRun, EvaluationVariant, ExperimentRun,
)

__all__ = [
    "Base", "User", "Tenant", "KnowledgeBase", "Document", "DocumentVersion", "DocumentSource", "DocumentSyncJob",
    "DocumentChunkSnapshot", "KnowledgeFAQ", "FAQEvidence", "KnowledgeBaseMember",
    "Feedback", "QueryLog", "BM25Persist", "TokenBlacklist",
    "RAGQueryRun", "RAGRetrievalResult", "RAGEvaluation", "IngestionRun", "IngestionAttempt",
    "EvaluationDataset", "EvaluationDatasetItem", "EvaluationRun", "EvaluationVariant", "ExperimentRun",
]

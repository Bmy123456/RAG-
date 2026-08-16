"""Coarse-to-fine, version-aware retrieval orchestration."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

from backend.core.access_control import RetrievalSecurityContext
from backend.core.query_analysis import QueryAnalysis, normalize_query, retrieval_weights
from backend.core.retrieval import RetrievalResult
from backend.core.vector_store import SearchFilter


@dataclass
class FAQMatch:
    faq_id: int
    answer: str
    evidence: list[RetrievalResult]


class AdvancedRetriever:
    def __init__(self, retriever, embedding_service, vector_store, session_factory):
        self._retriever = retriever
        self._embedding = embedding_service
        self._vector_store = vector_store
        self._session_factory = session_factory

    def match_faq(
        self,
        security_context: RetrievalSecurityContext | None,
        kb_id: int | None,
        query: str,
    ) -> FAQMatch | None:
        authorized_kb_id = _require_authorized_kb(security_context, kb_id)
        from backend.models.document import (
            Document,
            DocumentChunkSnapshot,
            FAQEvidence,
            KnowledgeBase,
            KnowledgeFAQ,
        )
        db = self._session_factory()
        try:
            normalized = normalize_query(query)
            rows = db.query(KnowledgeFAQ).join(
                KnowledgeBase, KnowledgeBase.id == KnowledgeFAQ.kb_id,
            ).filter(
                KnowledgeFAQ.kb_id == authorized_kb_id,
                KnowledgeBase.tenant_id == security_context.tenant_id,
                KnowledgeFAQ.enabled == True,
                KnowledgeFAQ.stale == False,
            ).all()
            faq = next((item for item in rows if normalized == item.normalized_question or normalized in json.loads(item.aliases_json or "[]")), None)
            if faq is None:
                return None
            results = []
            for evidence in db.query(FAQEvidence).filter(FAQEvidence.faq_id == faq.id).all():
                snapshot = db.query(DocumentChunkSnapshot).join(
                    Document, Document.id == DocumentChunkSnapshot.document_id,
                ).filter(
                    DocumentChunkSnapshot.document_id == evidence.document_id,
                    DocumentChunkSnapshot.document_version == evidence.document_version,
                    DocumentChunkSnapshot.chunk_id == evidence.chunk_id,
                    Document.tenant_id == security_context.tenant_id,
                    Document.kb_id == authorized_kb_id,
                ).first()
                if snapshot is None or evidence.quote not in snapshot.content:
                    faq.stale = True
                    db.commit()
                    return None
                metadata = json.loads(snapshot.metadata_json or "{}")
                metadata.update({"faq_id": faq.id, "faq_answer": faq.answer,
                                 "faq_evidence_quote": evidence.quote, "retrieval_score": 1.0,
                                 "tenant_id": security_context.tenant_id,
                                 "kb_id": authorized_kb_id})
                results.append(RetrievalResult(snapshot.chunk_id, snapshot.content, metadata, 1.0, "faq"))
            return FAQMatch(faq.id, faq.answer, results) if results else None
        finally:
            db.close()

    async def retrieve(
        self,
        analysis: QueryAnalysis,
        security_context: RetrievalSecurityContext | None,
        kb_id: int | None,
        top_k: int = 20,
    ) -> list[RetrievalResult]:
        authorized_kb_id = _require_authorized_kb(security_context, kb_id)
        if analysis.document_version is not None:
            return await self._history_search(analysis, security_context, authorized_kb_id, top_k)
        candidate_docs = await self._coarse_documents(
            analysis.corrected_query, security_context, authorized_kb_id, 5,
        )
        queries = list(dict.fromkeys(
            [analysis.corrected_query]
            + analysis.multi_queries[:3]
            + ([analysis.step_back_query] if analysis.step_back_query else [])
            + analysis.sub_queries[:4]
        ))
        dense_weight, sparse_weight = retrieval_weights(analysis.intent)
        dense: list[RetrievalResult] = []
        sparse: list[RetrievalResult] = []
        filters = [
            _authorized_search_filter(
                security_context,
                authorized_kb_id,
                source_doc_id=document_id,
                version_state="active",
            )
            for document_id in candidate_docs
        ]
        if not filters:
            filters = [
                _authorized_search_filter(
                    security_context, authorized_kb_id, version_state="active",
                )
            ]
        for query in queries:
            for search_filter in filters:
                if analysis.product_versions:
                    search_filter.product_version = analysis.product_versions[0]
                dense_results = await self._retriever.retrieve(
                    query, search_filter, top_k=top_k * 4, strategy="dense",
                )
                sparse_results = await self._retriever.retrieve(
                    query, search_filter, top_k=top_k * 4, strategy="sparse",
                )
                dense.extend(
                    item for item in dense_results
                    if _metadata_is_authorized(item.metadata, security_context, authorized_kb_id)
                )
                sparse.extend(
                    item for item in sparse_results
                    if _metadata_is_authorized(item.metadata, security_context, authorized_kb_id)
                )
        fused = _weighted_rrf(dense, sparse, dense_weight, sparse_weight)
        return await self._mmr(fused[: top_k * 4], top_k, 0.7)

    async def _coarse_documents(
        self,
        query: str,
        security_context: RetrievalSecurityContext | None,
        kb_id: int | None,
        top_k: int,
    ) -> list[int]:
        authorized_kb_id = _require_authorized_kb(security_context, kb_id)
        from backend.models.document import Document, DocumentVersion, KnowledgeBase
        query_embedding = await self._embedding.embed_query(query)
        db = self._session_factory()
        try:
            rows = db.query(DocumentVersion, Document).join(
                Document, Document.id == DocumentVersion.document_id,
            ).join(
                KnowledgeBase, KnowledgeBase.id == Document.kb_id,
            ).filter(
                Document.kb_id == authorized_kb_id,
                Document.tenant_id == security_context.tenant_id,
                KnowledgeBase.tenant_id == security_context.tenant_id,
                DocumentVersion.status == "active",
            ).all()
            scored = []
            for version, document in rows:
                vector = json.loads(version.summary_embedding_json or "[]")
                if vector:
                    scored.append((_cosine(query_embedding, vector), document.id))
            scored.sort(reverse=True)
            return [document_id for _, document_id in scored[:top_k]]
        finally:
            db.close()

    async def _history_search(
        self,
        analysis: QueryAnalysis,
        security_context: RetrievalSecurityContext | None,
        kb_id: int | None,
        top_k: int,
    ) -> list[RetrievalResult]:
        authorized_kb_id = _require_authorized_kb(security_context, kb_id)
        from backend.models.document import Document, DocumentChunkSnapshot, DocumentVersion, KnowledgeBase
        query_embedding = await self._embedding.embed_query(analysis.corrected_query)
        db = self._session_factory()
        try:
            versions = db.query(DocumentVersion, Document).join(
                Document, Document.id == DocumentVersion.document_id,
            ).join(
                KnowledgeBase, KnowledgeBase.id == Document.kb_id,
            ).filter(
                Document.kb_id == authorized_kb_id,
                Document.tenant_id == security_context.tenant_id,
                KnowledgeBase.tenant_id == security_context.tenant_id,
                DocumentVersion.version_no == analysis.document_version,
            ).all()
            matched = [document.id for version, document in versions if normalize_query(document.filename) in analysis.normalized_query]
            if matched:
                target_document_id = matched[0]
            else:
                scored = [
                    (_cosine(query_embedding, json.loads(version.summary_embedding_json or "[]")), document.id)
                    for version, document in versions
                ]
                target_document_id = max(scored, default=(0.0, None))[1]
            if target_document_id is None:
                return []
            rows = db.query(DocumentChunkSnapshot, Document).join(
                Document, Document.id == DocumentChunkSnapshot.document_id,
            ).filter(
                Document.kb_id == authorized_kb_id,
                Document.tenant_id == security_context.tenant_id,
                Document.id == target_document_id,
                DocumentChunkSnapshot.document_version == analysis.document_version,
            ).all()
            results = []
            for snapshot, _ in rows:
                metadata = json.loads(snapshot.metadata_json or "{}")
                if analysis.product_versions and metadata.get("product_version") not in analysis.product_versions:
                    continue
                score = _cosine(query_embedding, json.loads(snapshot.embedding_json or "[]"))
                metadata["retrieval_score"] = score
                metadata["version_state"] = "history"
                metadata["tenant_id"] = security_context.tenant_id
                metadata["kb_id"] = authorized_kb_id
                results.append(RetrievalResult(snapshot.chunk_id, snapshot.content, metadata, score, "history"))
            results.sort(key=lambda item: item.score, reverse=True)
            return await self._mmr(results[: top_k * 4], top_k, 0.7)
        finally:
            db.close()

    async def _mmr(self, candidates: list[RetrievalResult], top_k: int, lambda_value: float) -> list[RetrievalResult]:
        if len(candidates) <= top_k:
            return candidates
        embeddings = (await self._embedding.embed([item.content for item in candidates])).embeddings
        selected: list[int] = []
        remaining = set(range(len(candidates)))
        max_score = max((item.score for item in candidates), default=1.0) or 1.0
        while remaining and len(selected) < top_k:
            best_index = max(
                remaining,
                key=lambda index: lambda_value * (candidates[index].score / max_score)
                - (1 - lambda_value) * max((_cosine(embeddings[index], embeddings[chosen]) for chosen in selected), default=0.0),
            )
            selected.append(best_index)
            remaining.remove(best_index)
        return [candidates[index] for index in selected]

    async def expand_neighbors(
        self,
        documents: list[Any],
        security_context: RetrievalSecurityContext | None,
        kb_id: int | None,
        window: int = 1,
    ) -> list[Any]:
        authorized_kb_id = _require_authorized_kb(security_context, kb_id)
        window = max(0, min(window, 3))
        if not documents or not window:
            return documents
        from backend.core.reranker import RerankResult
        from backend.models.document import Document, DocumentChunkSnapshot
        authorized_documents = [
            item for item in documents
            if _metadata_is_authorized(item.metadata, security_context, authorized_kb_id)
        ]
        existing = {item.chunk_id for item in authorized_documents}
        expanded = list(authorized_documents)
        neighbor_filter = _authorized_search_filter(security_context, authorized_kb_id)
        for document in authorized_documents:
            frontier = [
                (document.metadata.get("prev_chunk_id"), "prev_chunk_id"),
                (document.metadata.get("next_chunk_id"), "next_chunk_id"),
            ]
            for _distance in range(window):
                next_frontier = []
                for neighbor_id, direction in frontier:
                    if not neighbor_id:
                        continue
                    if neighbor_id in existing:
                        continue
                    neighbor_filter.chunk_ids = [neighbor_id]
                    found = await self._vector_store.get_by_ids(
                        [neighbor_id], search_filter=neighbor_filter,
                    )
                    found = [
                        item for item in found
                        if _metadata_is_authorized(item.metadata, security_context, authorized_kb_id)
                    ]
                    if found:
                        item = found[0]
                        item.metadata["neighbor"] = True
                        expanded.append(RerankResult(item.chunk_id, item.text, item.metadata, document.score * 0.8, document.original_score))
                        existing.add(item.chunk_id)
                        next_frontier.append((item.metadata.get(direction), direction))
                        continue
                    db = self._session_factory()
                    try:
                        snapshot = db.query(DocumentChunkSnapshot).join(
                            Document, Document.id == DocumentChunkSnapshot.document_id,
                        ).filter(
                            DocumentChunkSnapshot.chunk_id == neighbor_id,
                            Document.tenant_id == security_context.tenant_id,
                            Document.kb_id == authorized_kb_id,
                        ).first()
                        if snapshot:
                            neighbor_meta = json.loads(snapshot.metadata_json or "{}")
                            neighbor_meta["neighbor"] = True
                            neighbor_meta["tenant_id"] = security_context.tenant_id
                            neighbor_meta["kb_id"] = authorized_kb_id
                            expanded.append(RerankResult(snapshot.chunk_id, snapshot.content, neighbor_meta, document.score * 0.8, document.original_score))
                            existing.add(snapshot.chunk_id)
                            next_frontier.append((neighbor_meta.get(direction), direction))
                    finally:
                        db.close()
                frontier = next_frontier
        return expanded


def _require_authorized_kb(
    security_context: RetrievalSecurityContext | None,
    kb_id: int | None,
) -> int:
    if security_context is None:
        raise PermissionError("retrieval security context is required")
    if security_context.tenant_id <= 0 or not security_context.allowed_kb_ids:
        raise PermissionError("retrieval security context is invalid")
    if kb_id is None or not security_context.can_access_kb(kb_id):
        raise PermissionError("knowledge base is not authorized for retrieval")
    return int(kb_id)


def _authorized_search_filter(
    security_context: RetrievalSecurityContext,
    kb_id: int,
    **kwargs: Any,
) -> SearchFilter:
    return SearchFilter.from_security_context(security_context, kb_id=kb_id, **kwargs)


def _metadata_is_authorized(
    metadata: dict[str, Any],
    security_context: RetrievalSecurityContext,
    kb_id: int,
) -> bool:
    try:
        metadata_tenant_id = int(metadata.get("tenant_id"))
        metadata_kb_id = int(metadata.get("kb_id"))
    except (TypeError, ValueError):
        return False
    return (
        metadata_tenant_id == security_context.tenant_id
        and metadata_kb_id == kb_id
        and metadata_kb_id in security_context.allowed_kb_ids
    )


def _weighted_rrf(dense, sparse, dense_weight: float, sparse_weight: float, k: int = 60):
    scores: dict[str, float] = {}
    items: dict[str, RetrievalResult] = {}
    for weight, results in ((dense_weight, dense), (sparse_weight, sparse)):
        for rank, item in enumerate(results):
            scores[item.chunk_id] = scores.get(item.chunk_id, 0.0) + weight / (k + rank + 1)
            items.setdefault(item.chunk_id, item)
    result = []
    for chunk_id, score in scores.items():
        item = items[chunk_id]
        metadata = dict(item.metadata)
        metadata["retrieval_score"] = score
        result.append(RetrievalResult(chunk_id, item.content, metadata, score, "hybrid"))
    return sorted(result, key=lambda item: item.score, reverse=True)


def _cosine(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    numerator = sum(a * b for a, b in zip(left, right))
    denominator = math.sqrt(sum(a * a for a in left)) * math.sqrt(sum(b * b for b in right))
    return max(0.0, numerator / denominator) if denominator else 0.0

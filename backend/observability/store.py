from __future__ import annotations

import json
from datetime import datetime, timedelta
from typing import Any

from backend.config.settings import OBSERVABILITY_CONFIG
from backend.models.observability import RAGEvaluation, RAGQueryRun, RAGRetrievalResult
from backend.observability.privacy import ContentCipher, redact_text


def persist_query_run(db, state: dict[str, Any], metrics: dict[str, float]) -> RAGQueryRun | None:
    trace_id = state.get("otel_trace_id") or state.get("trace_id")
    request_id = state.get("request_id")
    security = state.get("security_context")
    if not trace_id or not request_id or security is None:
        return None
    now = datetime.utcnow()
    run = db.query(RAGQueryRun).filter(RAGQueryRun.trace_id == trace_id).first()
    if run is None:
        run = RAGQueryRun(trace_id=trace_id, request_id=request_id)
        db.add(run)
    tokens = state.get("token_usage", {})
    claims = state.get("claims", [])
    citations = state.get("citations", [])
    supported = sum(1 for claim in claims if claim.get("citations"))
    question = state.get("question", "")
    answer = state.get("answer", "")
    cipher = ContentCipher(OBSERVABILITY_CONFIG.encryption_key)
    run.conversation_id = state.get("session_id")
    run.tenant_id = security.tenant_id
    run.kb_id = state.get("kb_id")
    run.user_id_hash = state.get("user_id_hash", "")
    run.rag_mode = state.get("rag_mode", "standard")
    run.retrieval_strategy = state.get("strategy", "hybrid")
    run.retrieval_backend = state.get("retrieval_backend", "retrieval-pipeline")
    run.pipeline_fingerprint = state.get("pipeline_fingerprint") or state.get("agent_policy_fingerprint")
    run.model = state.get("model", "")
    run.prompt_version = state.get("prompt_version")
    run.status = "completed"
    run.total_duration_ms = sum(int(state.get(key, 0) or 0) for key in ("retrieval_ms", "rerank_ms", "generation_ms"))
    run.ttft_ms = state.get("ttft_ms")
    run.prompt_tokens = int(tokens.get("prompt", 0) or 0)
    run.completion_tokens = int(tokens.get("completion", 0) or 0)
    run.total_tokens = int(tokens.get("total", 0) or 0)
    run.cost_usd = float(state.get("cost_usd", 0) or 0)
    run.claim_count = len(claims)
    run.citation_count = len(citations)
    run.unsupported_claim_count = max(0, len(claims) - supported)
    run.abstained = state.get("answer_mode") == "abstain"
    run.cache_type = "semantic" if state.get("semantic_cache_hit") else ("answer" if state.get("cache_hit") else None)
    run.question_redacted = redact_text(question)
    run.answer_redacted = redact_text(answer)
    run.question_encrypted = cipher.encrypt(question)
    run.answer_encrypted = cipher.encrypt(answer)
    run.metadata_json = json.dumps({
        "answer_mode": state.get("answer_mode"),
        "agent_metrics": state.get("agent_metrics", {}),
        "quality": metrics,
    }, ensure_ascii=False)
    run.completed_at = now
    run.sensitive_expires_at = now + timedelta(days=OBSERVABILITY_CONFIG.sensitive_retention_days)
    run.expires_at = now + timedelta(days=OBSERVABILITY_CONFIG.summary_retention_days)
    db.flush()

    db.query(RAGRetrievalResult).filter(RAGRetrievalResult.query_run_id == run.id).delete()
    cited_chunks = {item.get("chunk_id") for item in citations}
    reranked = state.get("reranked_docs", [])
    for rank, result in enumerate(state.get("retrieved_docs", [])[:50], 1):
        metadata = getattr(result, "metadata", {}) or {}
        chunk_id = getattr(result, "chunk_id", "")
        rerank_rank = next((index for index, item in enumerate(reranked, 1)
                            if getattr(item, "chunk_id", "") == chunk_id), None)
        rerank_score = next((getattr(item, "score", None) for item in reranked
                             if getattr(item, "chunk_id", "") == chunk_id), None)
        db.add(RAGRetrievalResult(
            query_run_id=run.id,
            tenant_id=security.tenant_id,
            kb_id=state.get("kb_id"),
            rank=rank,
            document_id=metadata.get("document_id"),
            document_version=metadata.get("document_version") or metadata.get("version"),
            content_hash=metadata.get("content_hash"),
            chunk_id=chunk_id,
            dense_rank=metadata.get("dense_rank"), dense_score=metadata.get("dense_score"),
            sparse_rank=metadata.get("sparse_rank"), sparse_score=metadata.get("sparse_score"),
            fusion_rank=metadata.get("fusion_rank") or rank,
            fusion_score=getattr(result, "score", None),
            rerank_rank=rerank_rank, rerank_score=rerank_score,
            included_in_context=rerank_rank is not None,
            cited=chunk_id in cited_chunks,
            neighbor=bool(metadata.get("neighbor")),
            start_char=metadata.get("start_char"), end_char=metadata.get("end_char"),
            metadata_json=json.dumps({
                key: value for key, value in metadata.items()
                if key not in {"content", "embedding", "file_path"}
            }, ensure_ascii=False, default=str)[:16000],
        ))

    for name, value in metrics.items():
        if isinstance(value, (int, float)):
            db.add(RAGEvaluation(
                query_run_id=run.id, tenant_id=security.tenant_id, kb_id=state.get("kb_id"),
                metric_name=name, score=float(value), evaluator="online-deterministic",
            ))
    db.commit()
    return run

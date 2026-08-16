from __future__ import annotations

import base64
import logging
from datetime import datetime, timedelta

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.models.feedback import Feedback
from backend.models.observability import RAGEvaluation, RAGQueryRun, RAGRetrievalResult
from backend.models.user import Base
from backend.observability.analytics import build_dashboard_analytics
from backend.observability.context import bind_context, current_context, reset_context, uuid7
from backend.observability.logging import JsonFormatter
from backend.observability.privacy import ContentCipher, hash_user_id, redact_text
from backend.observability.store import persist_query_run


def test_uuid7_and_context_alias():
    request_id = uuid7()
    assert len(request_id) == 36
    assert request_id[14] == "7"
    token = bind_context(request_id=request_id, session_id="session-1", tenant_id=7)
    try:
        assert current_context().conversation_id == "session-1"
        assert current_context().tenant_id == 7
    finally:
        reset_context(token)


def test_privacy_hash_redaction_and_encryption():
    assert hash_user_id(1, 2, "secret") == hash_user_id(1, 2, "secret")
    assert hash_user_id(1, 2, "secret") != hash_user_id(2, 2, "secret")
    redacted = redact_text("Authorization: Bearer abc password=hello user@example.com 13800138000")
    assert "abc" not in redacted and "hello" not in redacted and "user@example.com" not in redacted
    key = base64.urlsafe_b64encode(b"x" * 32).decode()
    cipher = ContentCipher(key)
    payload = cipher.encrypt({"question": "private"})
    assert payload and "private" not in payload
    assert cipher.decrypt(payload) == {"question": "private"}


def test_json_formatter_includes_trace_context():
    token = bind_context(request_id="request-1", trace_id="a" * 32, tenant_id=4)
    try:
        record = logging.LogRecord("test", logging.INFO, __file__, 1, "hello", (), None)
        formatted = JsonFormatter().format(record)
        assert '"request_id": "request-1"' in formatted
        assert '"trace_id": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"' in formatted
        assert '"tenant_id": 4' in formatted
    finally:
        reset_context(token)


class _Security:
    tenant_id = 3


def test_persist_query_run_is_tenant_scoped():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    with Session() as db:
        state = {
            "otel_trace_id": "b" * 32,
            "request_id": uuid7(),
            "session_id": "session-1",
            "security_context": _Security(),
            "user_id_hash": "hash",
            "kb_id": 9,
            "question": "How does RAG work?",
            "answer": "With evidence.",
            "answer_mode": "structured",
            "claims": [{"claim_id": "c1", "citations": ["cite1"]}],
            "citations": [{"citation_id": "cite1", "chunk_id": "chunk-1"}],
            "token_usage": {"prompt": 10, "completion": 5, "total": 15},
            "retrieved_docs": [], "reranked_docs": [],
        }
        persist_query_run(db, state, {"faithfulness": 1.0, "citation_coverage": 1.0})
        row = db.query(RAGQueryRun).one()
        assert row.tenant_id == 3
        assert row.kb_id == 9
        assert row.total_tokens == 15
        assert row.unsupported_claim_count == 0


def test_dashboard_analytics_uses_authoritative_tenant_scoped_tables():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    now = datetime.utcnow().replace(minute=30, second=0, microsecond=0)
    with Session() as db:
        tenant_run = RAGQueryRun(
            trace_id="1" * 32,
            request_id="request-tenant-1",
            tenant_id=1,
            user_id_hash="tenant-1",
            status="completed",
            total_duration_ms=1200,
            ttft_ms=200,
            total_tokens=250,
            cost_usd=0.025,
            question_redacted="tenant question",
            started_at=now - timedelta(minutes=10),
        )
        other_run = RAGQueryRun(
            trace_id="2" * 32,
            request_id="request-tenant-2",
            tenant_id=2,
            user_id_hash="tenant-2",
            status="failed",
            total_duration_ms=99999,
            total_tokens=99999,
            question_redacted="other tenant question",
            started_at=now - timedelta(minutes=5),
        )
        db.add_all([tenant_run, other_run])
        db.flush()
        db.add_all([
            RAGRetrievalResult(
                query_run_id=tenant_run.id,
                tenant_id=1,
                rank=1,
                document_id=7,
                chunk_id="chunk-1",
                fusion_score=0.8,
                rerank_score=0.9,
            ),
            RAGEvaluation(
                query_run_id=tenant_run.id,
                tenant_id=1,
                metric_name="faithfulness",
                score=0.95,
                evaluator="test",
                created_at=now,
            ),
            RAGEvaluation(
                query_run_id=other_run.id,
                tenant_id=2,
                metric_name="faithfulness",
                score=0.1,
                evaluator="test",
                created_at=now,
            ),
            Feedback(
                tenant_id=1,
                session_id="session-tenant-1",
                feedback_type="useful",
                created_at=now,
            ),
        ])
        db.commit()

        result = build_dashboard_analytics(db, tenant_id=1, hours=2, now=now)

        assert result["overview"]["requests"] == 1
        assert result["overview"]["total_tokens"] == 250
        assert result["overview"]["quality"]["faithfulness"] == 0.95
        assert result["overview"]["satisfaction_rate"] == 1.0
        assert result["retrieval"] == {
            "total_queries": 1,
            "empty_queries": 0,
            "empty_rate": 0.0,
            "retrieved_chunks": 1,
            "unique_documents": 1,
            "avg_top_score": 0.9,
        }
        assert sum(point["requests"] for point in result["trends"]) == 1
        assert result["expensive_queries"][0]["question"] == "tenant question"
        assert all("other tenant" not in item["question"] for item in result["expensive_queries"])


def test_dashboard_analytics_reports_empty_retrieval_and_failed_runs():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    now = datetime.utcnow().replace(minute=30, second=0, microsecond=0)
    with Session() as db:
        db.add(RAGQueryRun(
            trace_id="3" * 32,
            request_id="request-failed",
            tenant_id=3,
            user_id_hash="tenant-3",
            status="failed",
            total_duration_ms=15000,
            total_tokens=100,
            started_at=now - timedelta(minutes=1),
        ))
        db.commit()

        result = build_dashboard_analytics(db, tenant_id=3, hours=1, now=now)

        assert result["overview"]["error_rate"] == 1.0
        assert result["retrieval"]["empty_rate"] == 1.0
        assert {alert["code"] for alert in result["alerts"]} >= {
            "query_error_rate",
            "p95_latency",
            "empty_retrieval",
        }

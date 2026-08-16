"""Security and ownership regression tests for knowledge-base operations."""

from __future__ import annotations

import asyncio
from io import BytesIO
from types import SimpleNamespace

import pytest
from fastapi import BackgroundTasks, HTTPException, UploadFile

from backend.api import evaluation, knowledge_base
from backend.api.auth import require_admin
from backend.core.vector_store import SearchFilter
from backend.core.access_control import RetrievalSecurityContext
from backend.db.crud import get_query_log_stats
from backend.models.feedback import QueryLog


def _user(user_id: int = 1, role: str = "user", tenant_id: int = 1):
    return SimpleNamespace(id=user_id, role=role, tenant_id=tenant_id)


def _kb(user_id: int = 1, *, is_public: bool = False, tenant_id: int = 1):
    return SimpleNamespace(id=7, tenant_id=tenant_id, user_id=user_id, is_public=is_public)


def test_private_kb_rejects_foreign_reader(db_session):
    with pytest.raises(HTTPException) as exc_info:
        knowledge_base._check_kb_read_access(_kb(user_id=2), _user(user_id=1), db_session)

    assert exc_info.value.status_code == 403


def test_public_kb_allows_same_tenant_reader(db_session):
    knowledge_base._check_kb_read_access(
        _kb(user_id=2, is_public=True),
        _user(user_id=1),
        db_session,
    )


def test_public_kb_rejects_cross_tenant_reader(db_session):
    with pytest.raises(HTTPException) as exc_info:
        knowledge_base._check_kb_read_access(
            _kb(user_id=2, is_public=True, tenant_id=2),
            _user(user_id=1, tenant_id=1),
            db_session,
        )
    assert exc_info.value.status_code == 403


def test_security_context_cache_scope_is_caller_specific():
    first = RetrievalSecurityContext(tenant_id=1, user_id=10, allowed_kb_ids=(7,))
    second = RetrievalSecurityContext(tenant_id=1, user_id=11, allowed_kb_ids=(7,))
    foreign = RetrievalSecurityContext(tenant_id=2, user_id=10, allowed_kb_ids=(7,))
    assert first.cache_scope != second.cache_scope
    assert first.cache_scope != foreign.cache_scope


def test_search_filter_requires_caller_authorization():
    with pytest.raises(PermissionError):
        SearchFilter(kb_id=7, tenant_id=1).require_retrieval_authorization()
    with pytest.raises(PermissionError):
        SearchFilter(kb_id=8, tenant_id=1, user_id=1, allowed_kb_ids=(7,)).require_retrieval_authorization()


def test_upload_sanitizes_filename_and_uses_random_disk_name(tmp_path, monkeypatch):
    captured = {}
    kb = _kb()

    monkeypatch.setattr(knowledge_base, "RAW_DIR", tmp_path)
    monkeypatch.setattr(knowledge_base, "get_kb", lambda db, kb_id: kb)
    monkeypatch.setattr(knowledge_base, "list_documents", lambda db, kb_id: [])
    monkeypatch.setattr(
        knowledge_base,
        "find_document_by_source",
        lambda db, kb_id, source_scope, source_key: None,
    )

    def fake_create_document(db, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            id=11,
            status="pending",
            error_msg="",
            chunk_count=0,
            progress=0,
            progress_msg="",
            created_at=None,
            **kwargs,
        )

    monkeypatch.setattr(knowledge_base, "create_document", fake_create_document)
    upload = UploadFile(filename="../outside.txt", file=BytesIO(b"safe content"))

    response = asyncio.run(knowledge_base.upload_document(
        kb_id=kb.id,
        background_tasks=BackgroundTasks(),
        file=upload,
        user=_user(),
        db=object(),
    ))

    stored_path = tmp_path / str(kb.id) / (tmp_path / captured["file_path"]).name
    assert response.filename == "outside.txt"
    assert captured["filename"] == "outside.txt"
    assert stored_path == tmp_path / str(kb.id) / stored_path.name
    assert stored_path.name != "outside.txt"
    assert stored_path.suffix == ".txt"
    assert stored_path.read_bytes() == b"safe content"


def test_upload_reuses_duplicate_filename_for_incremental_update(tmp_path, monkeypatch):
    kb = _kb()
    monkeypatch.setattr(knowledge_base, "RAW_DIR", tmp_path)
    monkeypatch.setattr(knowledge_base, "get_kb", lambda db, kb_id: kb)
    existing = SimpleNamespace(
        id=11,
        filename="same.txt",
        source_scope="upload",
        source_key="same.txt",
    )
    monkeypatch.setattr(knowledge_base, "find_document_by_source", lambda db, kb_id, scope, key: existing)
    monkeypatch.setattr(knowledge_base, "get_kb", lambda db, kb_id: kb)
    captured = {}
    class FakeDB:
        def commit(self): pass
    response = asyncio.run(knowledge_base.upload_document(
        kb_id=kb.id,
        background_tasks=BackgroundTasks(),
        file=UploadFile(filename="same.txt", file=BytesIO(b"content")),
        user=_user(),
        db=FakeDB(),
    ))
    assert response.filename == "same.txt"
    assert existing.file_size == 7


def test_document_delete_scopes_vector_filter(monkeypatch):
    doc = SimpleNamespace(id=12, kb_id=7, filename="guide.pdf", file_path="")
    captured = {}

    monkeypatch.setattr(knowledge_base, "get_document", lambda db, doc_id: doc)
    monkeypatch.setattr(knowledge_base, "get_kb", lambda db, kb_id: _kb())

    async def fake_delete_vectors(search_filter):
        captured["filter"] = search_filter
        return 1

    class FakeSyncService:
        async def delete_document(self, document_id, trigger="api"):
            await fake_delete_vectors(SearchFilter(kb_id=doc.kb_id, filename=doc.filename))
            return True

    monkeypatch.setattr(
        knowledge_base,
        "_build_document_sync_service",
        lambda: FakeSyncService(),
    )
    result = asyncio.run(knowledge_base.delete_kb_document(
        doc_id=doc.id,
        user=_user(),
        db=object(),
    ))

    assert result == {"ok": True}
    assert captured["filter"] == SearchFilter(kb_id=7, filename="guide.pdf")


def test_document_record_is_kept_when_vector_delete_fails(monkeypatch):
    doc = SimpleNamespace(id=12, kb_id=7, filename="guide.pdf", file_path="")
    record_deleted = False

    monkeypatch.setattr(knowledge_base, "get_document", lambda db, doc_id: doc)
    monkeypatch.setattr(knowledge_base, "get_kb", lambda db, kb_id: _kb())

    def fake_delete_document(db, doc_id):
        nonlocal record_deleted
        record_deleted = True

    async def fail_delete_vectors(search_filter):
        raise HTTPException(status_code=503, detail="vector failure")

    monkeypatch.setattr(knowledge_base, "delete_document", fake_delete_document)
    monkeypatch.setattr(knowledge_base, "_delete_vectors", fail_delete_vectors)

    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(knowledge_base.delete_kb_document(
            doc_id=doc.id,
            user=_user(),
            db=object(),
        ))

    assert exc_info.value.status_code == 503
    assert record_deleted is False


def test_query_log_stats_are_filtered_by_user(db_session):
    db_session.add_all([
        QueryLog(user_id=1, session_id="one", question="q1", latency_ms=100,
                 token_total=10, retrieval_count=2),
        QueryLog(user_id=2, session_id="two", question="q2", latency_ms=900,
                 token_total=90, retrieval_count=8),
    ])
    db_session.commit()

    stats = get_query_log_stats(db_session, user_id=1)

    assert stats == {
        "total": 1,
        "avg_latency_ms": 100.0,
        "avg_tokens": 10.0,
        "avg_retrieval_count": 2.0,
    }


@pytest.mark.parametrize("path", ["/api/evaluation/retrieval", "/api/evaluation/generation"])
def test_offline_evaluation_routes_require_admin(path):
    route = next(route for route in evaluation.router.routes if route.path == path)
    dependency_calls = {dependency.call for dependency in route.dependant.dependencies}

    assert require_admin in dependency_calls

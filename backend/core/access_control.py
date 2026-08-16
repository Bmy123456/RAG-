"""Tenant-aware authorization context for retrieval and knowledge-base access."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RetrievalSecurityContext:
    tenant_id: int
    user_id: int
    allowed_kb_ids: tuple[int, ...]
    is_tenant_admin: bool = False

    def can_access_kb(self, kb_id: int) -> bool:
        return kb_id in self.allowed_kb_ids

    @property
    def cache_scope(self) -> str:
        allowed = ",".join(str(value) for value in self.allowed_kb_ids)
        return f"tenant:{self.tenant_id}:kb:{allowed}:user:{self.user_id}"


def ensure_default_tenant(db) -> int:
    from backend.models.user import Tenant
    tenant = db.query(Tenant).filter(Tenant.id == 1).first()
    if tenant is None:
        tenant = Tenant(id=1, name="Default Tenant", slug="default")
        db.add(tenant)
        db.flush()
    return tenant.id


def accessible_kb_ids(db, user) -> tuple[int, ...]:
    from backend.models.document import KnowledgeBase, KnowledgeBaseMember
    tenant_id = int(user.tenant_id)
    query = db.query(KnowledgeBase.id).filter(KnowledgeBase.tenant_id == tenant_id)
    if user.role != "admin":
        member_ids = db.query(KnowledgeBaseMember.kb_id).filter(
            KnowledgeBaseMember.tenant_id == tenant_id,
            KnowledgeBaseMember.user_id == user.id,
        )
        query = query.filter(
            (KnowledgeBase.user_id == user.id)
            | (KnowledgeBase.is_public == True)
            | (KnowledgeBase.id.in_(member_ids))
        )
    return tuple(sorted(row[0] for row in query.all()))


def build_security_context(db, user, requested_kb_id: int | None) -> RetrievalSecurityContext:
    allowed = accessible_kb_ids(db, user)
    if requested_kb_id is None:
        raise PermissionError("knowledge base must be explicitly selected")
    if requested_kb_id not in allowed:
        raise PermissionError("knowledge base is not accessible to current user")
    return RetrievalSecurityContext(
        tenant_id=int(user.tenant_id),
        user_id=int(user.id),
        allowed_kb_ids=(int(requested_kb_id),),
        is_tenant_admin=user.role == "admin",
    )


def can_read_kb(db, kb, user) -> bool:
    if kb is None or int(kb.tenant_id) != int(user.tenant_id):
        return False
    if user.role == "admin" or kb.user_id == user.id or kb.is_public:
        return True
    from backend.models.document import KnowledgeBaseMember
    return db.query(KnowledgeBaseMember.id).filter(
        KnowledgeBaseMember.tenant_id == user.tenant_id,
        KnowledgeBaseMember.kb_id == kb.id,
        KnowledgeBaseMember.user_id == user.id,
    ).first() is not None


def can_manage_kb(db, kb, user) -> bool:
    if kb is None or int(kb.tenant_id) != int(user.tenant_id):
        return False
    if user.role == "admin" or kb.user_id == user.id:
        return True
    from backend.models.document import KnowledgeBaseMember
    return db.query(KnowledgeBaseMember.id).filter(
        KnowledgeBaseMember.tenant_id == user.tenant_id,
        KnowledgeBaseMember.kb_id == kb.id,
        KnowledgeBaseMember.user_id == user.id,
        KnowledgeBaseMember.role.in_(["editor", "owner"]),
    ).first() is not None

"""
测试公共夹具：内存 SQLite 数据库、测试用户、认证客户端。

每个测试函数均有独立的数据库会话，互不干扰。
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session

from backend.config.settings import AUTH_CONFIG
from backend.models.user import Base
from backend.models.token_blacklist import TokenBlacklist  # noqa: F401 — 注册表
import backend.models  # noqa: F401 — 注册所有 ORM 表


# ===========================================================================
# 数据库层面 fixtures
# ===========================================================================

@pytest.fixture(scope="function")
def engine():
    """函数级 SQLite 内存引擎，每次测试独立。"""
    eng = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=eng)
    yield eng
    Base.metadata.drop_all(bind=eng)


@pytest.fixture(scope="function")
def db_session(engine):
    """函数级数据库会话，自动回滚。"""
    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()
    try:
        yield session
    finally:
        session.rollback()
        session.close()


# ===========================================================================
# 用户与 Token fixtures
# ===========================================================================

@pytest.fixture(scope="function")
def test_user(db_session: Session):
    """创建普通测试用户，返回 ORM 对象。"""
    from backend.models.user import User
    from backend.api.auth import _hash_password

    user = User(
        username="testuser",
        email="test@example.com",
        hashed_password=_hash_password("Test1234"),
        role="user",
        is_active=True,
    )
    db_session.add(user)
    db_session.commit()
    db_session.refresh(user)
    return user


@pytest.fixture(scope="function")
def test_admin(db_session: Session):
    """创建管理员测试用户。"""
    from backend.models.user import User
    from backend.api.auth import _hash_password

    admin = User(
        username="testadmin",
        email="admin@example.com",
        hashed_password=_hash_password("Admin1234"),
        role="admin",
        is_active=True,
    )
    db_session.add(admin)
    db_session.commit()
    db_session.refresh(admin)
    return admin


@pytest.fixture(scope="function")
def auth_headers(test_user):
    """生成携带有效 JWT 的 Authorization headers。"""
    from backend.api.auth import _create_access_token
    token = _create_access_token(test_user.id, test_user.username, test_user.role)
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture(scope="function")
def admin_headers(test_admin):
    """生成管理员 JWT headers。"""
    from backend.api.auth import _create_access_token
    token = _create_access_token(test_admin.id, test_admin.username, test_admin.role)
    return {"Authorization": f"Bearer {token}"}


# ===========================================================================
# FastAPI TestClient fixtures
# ===========================================================================

@pytest.fixture(scope="function")
def client(db_session):
    """创建 FastAPI TestClient，绕过真实数据库依赖注入。

    用内存 session 替换所有 get_db 依赖，避免访问磁盘 SQLite。
    """
    from backend.main import app
    from backend.db.session import get_db

    def _override_get_db():
        try:
            yield db_session
        finally:
            pass  # conftest 负责清理

    app.dependency_overrides[get_db] = _override_get_db
    with TestClient(app) as tc:
        yield tc
    app.dependency_overrides.clear()

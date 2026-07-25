"""
Token 黑名单持久化测试。

覆盖：撤销/检测/清理/过期/向后兼容/auth 端点集成。
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest
from sqlalchemy.orm import Session

from backend.api.auth import (
    _create_access_token,
    _create_refresh_token,
    _decode_token,
    _is_token_revoked,
    _revoke_token,
    _cleanup_expired_tokens,
)
from backend.config.settings import AUTH_CONFIG
from backend.models.token_blacklist import TokenBlacklist


class TestTokenCreation:
    """JWT 创建测试。"""

    def test_access_token_contains_jti(self):
        token = _create_access_token(1, "u", "user")
        from jose import jwt
        payload = jwt.decode(token, AUTH_CONFIG["secret_key"],
                           algorithms=[AUTH_CONFIG["algorithm"]])
        assert "jti" in payload
        assert len(payload["jti"]) == 32  # UUID hex
        assert "iat" in payload
        assert payload["type"] == "access"

    def test_refresh_token_contains_jti(self):
        token = _create_refresh_token(1, "u")
        from jose import jwt
        payload = jwt.decode(token, AUTH_CONFIG["secret_key"],
                           algorithms=[AUTH_CONFIG["algorithm"]])
        assert "jti" in payload
        assert payload["type"] == "refresh"


class TestTokenRevocation:
    """Token 撤销测试。"""

    def test_revoke_and_check(self, db_session: Session):
        token = _create_access_token(1, "u", "user")
        from jose import jwt
        payload = jwt.decode(token, AUTH_CONFIG["secret_key"],
                           algorithms=[AUTH_CONFIG["algorithm"]])

        jti = payload["jti"]
        exp = payload["exp"]
        assert not _is_token_revoked(db_session, jti)

        expire_dt = datetime.utcfromtimestamp(exp)
        _revoke_token(db_session, jti, 1, "access", expire_dt)
        assert _is_token_revoked(db_session, jti)

    def test_revoke_is_persisted_across_sessions(self, engine):
        """撤销记录在独立会话中依然可见。"""
        from sqlalchemy.orm import sessionmaker
        Sess = sessionmaker(bind=engine)

        # Session A: 撤销
        s1 = Sess()
        token = _create_access_token(1, "u", "user")
        from jose import jwt
        payload = jwt.decode(token, AUTH_CONFIG["secret_key"],
                           algorithms=[AUTH_CONFIG["algorithm"]])
        jti = payload["jti"]
        exp = payload["exp"]
        _revoke_token(s1, jti, 1, "access", datetime.utcfromtimestamp(exp))
        s1.close()

        # Session B: 检查
        s2 = Sess()
        assert _is_token_revoked(s2, jti)
        s2.close()

    def test_decode_rejects_revoked_token(self, db_session: Session):
        token = _create_access_token(1, "u", "user")
        from jose import jwt
        payload = jwt.decode(token, AUTH_CONFIG["secret_key"],
                           algorithms=[AUTH_CONFIG["algorithm"]])
        jti = payload["jti"]
        exp = payload["exp"]
        _revoke_token(db_session, jti, 1, "access",
                     datetime.utcfromtimestamp(exp))

        from fastapi import HTTPException
        with pytest.raises(HTTPException) as exc:
            _decode_token(token, db_session)
        assert exc.value.status_code == 401
        assert "已失效" in exc.value.detail

    def test_decode_accepts_valid_token(self, db_session: Session):
        token = _create_access_token(1, "u", "user")
        payload = _decode_token(token, db_session)
        assert payload["type"] == "access"


class TestBackwardCompatibility:
    """向后兼容测试。"""

    def test_old_token_no_jti_accepted(self, db_session: Session):
        """无 jti 的旧 token 跳过黑名单检查。"""
        from jose import jwt
        expire = datetime.utcnow() + timedelta(hours=1)
        payload = {
            "sub": "1", "username": "u", "role": "user",
            "type": "access", "exp": expire,
        }
        old_token = jwt.encode(payload, AUTH_CONFIG["secret_key"],
                              algorithm=AUTH_CONFIG["algorithm"])
        result = _decode_token(old_token, db_session)
        assert result.get("jti") is None

    def test_is_token_revoked_none_jti(self, db_session: Session):
        """jti=None 时返回 False。"""
        assert not _is_token_revoked(db_session, None)


class TestCleanup:
    """过期清理测试。"""

    def test_cleanup_removes_expired(self, db_session: Session):
        # 直接插入过期和未过期记录（不用 _revoke_token，因为它内部自带清理）
        now = datetime.utcnow()
        expired = now - timedelta(hours=1)
        future = now + timedelta(days=7)

        db_session.add(TokenBlacklist(
            jti="jti-expired-1", user_id=1, token_type="access",
            expires_at=expired,
        ))
        db_session.add(TokenBlacklist(
            jti="jti-future-1", user_id=1, token_type="refresh",
            expires_at=future,
        ))
        db_session.commit()

        assert _is_token_revoked(db_session, "jti-expired-1")
        assert _is_token_revoked(db_session, "jti-future-1")

        deleted = _cleanup_expired_tokens(db_session)
        assert deleted >= 1  # 过期记录被清理
        assert not _is_token_revoked(db_session, "jti-expired-1")
        assert _is_token_revoked(db_session, "jti-future-1")  # 未过期保留

"""
认证 API：用户注册、登录、JWT 鉴权、RBAC 权限控制。

Token 策略：
- Access Token: 30 分钟有效
- Refresh Token: 7 天有效
- 登出时 token 加入数据库持久化黑名单（支持 Token Rotation 和 Refresh Token 撤销）
"""

from __future__ import annotations

import re
import time
import uuid
from datetime import datetime, timedelta

from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from passlib.context import CryptContext
from pydantic import BaseModel
from sqlalchemy.orm import Session

from backend.config.settings import AUTH_CONFIG
from backend.core.access_control import ensure_default_tenant
from backend.db.session import get_db
from backend.models.user import User
from backend.models.token_blacklist import TokenBlacklist


# ---------------------------------------------------------------------------
# 密码 & JWT 工具
# ---------------------------------------------------------------------------

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
security = HTTPBearer(auto_error=False)

# ---------------------------------------------------------------------------
# Token 黑名单持久化操作（替代原内存 set）
# ---------------------------------------------------------------------------

_last_cleanup_time: float = 0.0


def _cleanup_expired_tokens(db: Session) -> int:
    """删除已过期的黑名单记录。返回删除行数。"""
    now = datetime.utcnow()
    deleted = db.query(TokenBlacklist).filter(
        TokenBlacklist.expires_at < now
    ).delete()
    if deleted:
        db.commit()
    return deleted


def _is_token_revoked(db: Session, jti: str | None) -> bool:
    """检查 token 是否已被撤销。

    - 如果 jti 为 None（旧 token 无 jti 字段），跳过检查，返回 False。
    - 周期性地清理过期记录（节流：默认每 300 秒最多一次）。
    """
    if jti is None:
        return False

    global _last_cleanup_time
    now_ts = time.time()
    cleanup_interval = AUTH_CONFIG.get("token_blacklist_cleanup_seconds", 300)
    if now_ts - _last_cleanup_time > cleanup_interval:
        _cleanup_expired_tokens(db)
        _last_cleanup_time = now_ts

    return db.query(TokenBlacklist).filter(
        TokenBlacklist.jti == jti
    ).first() is not None


def _revoke_token(
    db: Session,
    jti: str,
    user_id: int,
    token_type: str,
    expires_at: datetime,
) -> None:
    """将 token 加入黑名单。会同时清理过期记录。"""
    now = datetime.utcnow()
    db.query(TokenBlacklist).filter(TokenBlacklist.expires_at < now).delete()

    entry = TokenBlacklist(
        jti=jti,
        user_id=user_id,
        token_type=token_type,
        expires_at=expires_at,
    )
    db.add(entry)
    db.commit()


def _hash_password(password: str) -> str:
    return pwd_context.hash(password)


def _verify_password(plain: str, hashed: str) -> bool:
    return pwd_context.verify(plain, hashed)


def _check_password_strength(password: str) -> str | None:
    """校验密码强度，返回错误信息或 None。"""
    if len(password) < 8:
        return "密码长度至少 8 位"
    if not re.search(r"[A-Z]", password):
        return "密码需包含至少一个大写字母"
    if not re.search(r"[a-z]", password):
        return "密码需包含至少一个小写字母"
    if not re.search(r"\d", password):
        return "密码需包含至少一个数字"
    return None


def _create_access_token(user_id: int, username: str, role: str, tenant_id: int | None = None) -> str:
    from jose import jwt
    now = datetime.utcnow()
    expire = now + timedelta(minutes=AUTH_CONFIG["access_token_expire_minutes"])
    payload = {
        "sub": str(user_id),
        "username": username,
        "role": role,
        "tenant_id": tenant_id,
        "type": "access",
        "jti": uuid.uuid4().hex,
        "iat": now,
        "exp": expire,
    }
    return jwt.encode(payload, AUTH_CONFIG["secret_key"], algorithm=AUTH_CONFIG["algorithm"])


def _create_refresh_token(user_id: int, username: str, tenant_id: int | None = None) -> str:
    from jose import jwt
    now = datetime.utcnow()
    expire = now + timedelta(days=AUTH_CONFIG["refresh_token_expire_days"])
    payload = {
        "sub": str(user_id),
        "username": username,
        "tenant_id": tenant_id,
        "type": "refresh",
        "jti": uuid.uuid4().hex,
        "iat": now,
        "exp": expire,
    }
    return jwt.encode(payload, AUTH_CONFIG["secret_key"], algorithm=AUTH_CONFIG["algorithm"])


def _decode_token(token: str, db: Session) -> dict:
    """解码 JWT 并检查是否已被撤销。

    先解码以获取 jti，再查询数据库黑名单。
    旧 token（无 jti 字段）跳过黑名单检查，自然过期后失效。
    """
    from jose import jwt, JWTError
    try:
        payload = jwt.decode(token, AUTH_CONFIG["secret_key"], algorithms=[AUTH_CONFIG["algorithm"]])
    except JWTError:
        raise HTTPException(status_code=401, detail="无效的认证凭据")

    jti = payload.get("jti")
    if _is_token_revoked(db, jti):
        raise HTTPException(status_code=401, detail="Token 已失效")

    return payload


# ---------------------------------------------------------------------------
# 请求/响应模型
# ---------------------------------------------------------------------------

class RegisterRequest(BaseModel):
    username: str
    password: str
    email: str | None = None


class LoginRequest(BaseModel):
    username: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"


class RefreshRequest(BaseModel):
    refresh_token: str


class LogoutRequest(BaseModel):
    refresh_token: str | None = None  # 可选：同时撤销 Refresh Token


class UserUpdateRole(BaseModel):
    role: str  # user / admin


# ---------------------------------------------------------------------------
# 依赖注入
# ---------------------------------------------------------------------------

async def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(security),
    db: Session = Depends(get_db),
) -> User | None:
    """可选认证：返回当前用户或 None（未登录）。"""
    if credentials is None:
        return None
    payload = _decode_token(credentials.credentials, db)
    if payload.get("type") != "access":
        return None
    user_id = int(payload.get("sub", 0))
    user = db.query(User).filter(User.id == user_id, User.is_active == True).first()
    return user


async def get_current_token(
    credentials: HTTPAuthorizationCredentials | None = Depends(security),
) -> str | None:
    """获取当前 Access Token 原文（可选）。"""
    if credentials is None:
        return None
    return credentials.credentials


async def require_user(
    user: User | None = Depends(get_current_user),
) -> User:
    """强制认证：必须登录。"""
    if user is None:
        raise HTTPException(status_code=401, detail="未登录或 Token 已过期")
    return user


async def require_admin(
    user: User = Depends(require_user),
) -> User:
    """管理员权限：必须是 admin 角色。"""
    if user.role != "admin":
        raise HTTPException(status_code=403, detail="权限不足，需要管理员权限")
    return user


# ---------------------------------------------------------------------------
# 路由
# ---------------------------------------------------------------------------

router = APIRouter(prefix="/api/auth", tags=["auth"])


@router.post("/register", response_model=TokenResponse)
def register(data: RegisterRequest, db: Session = Depends(get_db)):
    """注册新用户。"""
    # 用户名校验
    if len(data.username) < 2:
        raise HTTPException(status_code=400, detail="用户名至少 2 个字符")

    # 密码强度校验
    err = _check_password_strength(data.password)
    if err:
        raise HTTPException(status_code=400, detail=err)

    # 唯一性校验
    existing = db.query(User).filter(User.username == data.username).first()
    if existing:
        raise HTTPException(status_code=409, detail="用户名已存在")

    if data.email:
        existing_email = db.query(User).filter(User.email == data.email).first()
        if existing_email:
            raise HTTPException(status_code=409, detail="邮箱已被注册")

    tenant_id = ensure_default_tenant(db)
    user = User(
        tenant_id=tenant_id,
        username=data.username,
        email=data.email,
        hashed_password=_hash_password(data.password),
        role="user",
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    return TokenResponse(
        access_token=_create_access_token(user.id, user.username, user.role, user.tenant_id),
        refresh_token=_create_refresh_token(user.id, user.username, user.tenant_id),
    )


@router.post("/login", response_model=TokenResponse)
def login(data: LoginRequest, db: Session = Depends(get_db)):
    """用户登录。"""
    user = db.query(User).filter(User.username == data.username, User.is_active == True).first()
    if not user or not _verify_password(data.password, user.hashed_password):
        raise HTTPException(status_code=401, detail="用户名或密码错误")

    return TokenResponse(
        access_token=_create_access_token(user.id, user.username, user.role, user.tenant_id),
        refresh_token=_create_refresh_token(user.id, user.username, user.tenant_id),
    )


@router.post("/refresh", response_model=TokenResponse)
def refresh_token(data: RefreshRequest, db: Session = Depends(get_db)):
    """用 Refresh Token 换取新的 Access Token（Token Rotation）。

    刷新时旧的 Refresh Token 会被撤销，同时发放新的 Access Token 和 Refresh Token。
    """
    payload = _decode_token(data.refresh_token, db)
    if payload.get("type") != "refresh":
        raise HTTPException(status_code=400, detail="需要 Refresh Token")

    user_id = int(payload.get("sub", 0))
    user = db.query(User).filter(User.id == user_id, User.is_active == True).first()
    if not user:
        raise HTTPException(status_code=401, detail="用户不存在或已禁用")

    # 撤销旧的 Refresh Token（Token Rotation）
    old_jti = payload.get("jti")
    old_exp = payload.get("exp")
    if old_jti and old_exp:
        try:
            expire_dt = datetime.utcfromtimestamp(old_exp)
            _revoke_token(db, old_jti, user.id, "refresh", expire_dt)
        except Exception:
            pass  # 可能已被撤销，忽略

    return TokenResponse(
        access_token=_create_access_token(user.id, user.username, user.role, user.tenant_id),
        refresh_token=_create_refresh_token(user.id, user.username, user.tenant_id),
    )


@router.post("/logout")
def logout(
    data: LogoutRequest | None = None,
    credentials: HTTPAuthorizationCredentials = Depends(security),
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    """登出：撤销当前 Access Token，如提供 Refresh Token 则一并撤销。"""
    if credentials:
        # 直接解码 Access Token（不走 _decode_token，避免重复黑名单检查）
        from jose import jwt as jose_jwt
        try:
            payload = jose_jwt.decode(
                credentials.credentials,
                AUTH_CONFIG["secret_key"],
                algorithms=[AUTH_CONFIG["algorithm"]],
            )
            jti = payload.get("jti")
            exp = payload.get("exp")
            if jti and exp and not _is_token_revoked(db, jti):
                expire_dt = datetime.utcfromtimestamp(exp)
                _revoke_token(db, jti, user.id, "access", expire_dt)
        except Exception:
            pass  # Token 无效或已被撤销，忽略

    # 同时撤销 Refresh Token（如果提供）
    if data and data.refresh_token:
        try:
            refresh_payload = jose_jwt.decode(
                data.refresh_token,
                AUTH_CONFIG["secret_key"],
                algorithms=[AUTH_CONFIG["algorithm"]],
            )
            refresh_jti = refresh_payload.get("jti")
            refresh_exp = refresh_payload.get("exp")
            if refresh_jti and refresh_exp and not _is_token_revoked(db, refresh_jti):
                expire_dt = datetime.utcfromtimestamp(refresh_exp)
                _revoke_token(db, refresh_jti, user.id, "refresh", expire_dt)
        except Exception:
            pass  # Refresh Token 无效或已过期，忽略

    return {"ok": True, "message": "已登出"}


@router.get("/me")
async def get_me(user: User = Depends(require_user)):
    """获取当前用户信息。"""
    return user.to_dict()


class ChangePasswordRequest(BaseModel):
    old_password: str
    new_password: str


@router.post("/change-password")
async def change_password(
    data: ChangePasswordRequest,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    """修改密码。"""
    # 验证旧密码
    if not _verify_password(data.old_password, user.hashed_password):
        raise HTTPException(status_code=400, detail="旧密码错误")

    # 校验新密码强度
    strength_err = _check_password_strength(data.new_password)
    if strength_err:
        raise HTTPException(status_code=400, detail=strength_err)

    # 更新密码
    user.hashed_password = _hash_password(data.new_password)
    db.commit()

    return {"ok": True, "message": "密码修改成功"}


# ---------------------------------------------------------------------------
# 管理员路由
# ---------------------------------------------------------------------------

@router.get("/users")
async def list_users(
    admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    """管理员：列出所有用户。"""
    users = db.query(User).filter(User.tenant_id == admin.tenant_id).order_by(User.created_at.desc()).all()
    return [u.to_dict() for u in users]


@router.put("/users/{user_id}/role")
async def update_user_role(
    user_id: int,
    data: UserUpdateRole,
    admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    """管理员：修改用户角色。"""
    if data.role not in ("user", "admin"):
        raise HTTPException(status_code=400, detail="角色只能是 user 或 admin")

    target = db.query(User).filter(
        User.id == user_id,
        User.tenant_id == admin.tenant_id,
    ).first()
    if not target:
        raise HTTPException(status_code=404, detail="用户不存在")

    target.role = data.role
    db.commit()
    return {"ok": True, "user": target.to_dict()}


@router.delete("/users/{user_id}")
async def disable_user(
    user_id: int,
    admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    """管理员：禁用用户（软删除）。"""
    if user_id == admin.id:
        raise HTTPException(status_code=400, detail="不能禁用自己")

    target = db.query(User).filter(
        User.id == user_id,
        User.tenant_id == admin.tenant_id,
    ).first()
    if not target:
        raise HTTPException(status_code=404, detail="用户不存在")

    target.is_active = False
    db.commit()
    return {"ok": True}

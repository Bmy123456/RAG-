"""
数据模型：Token 黑名单持久化。

替代 auth.py 中的内存 set()，解决：
- 服务重启后黑名单丢失
- 多 worker 进程不共享黑名单
- 登出时不撤销 Refresh Token
- 无过期清理，内存持续增长
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import Column, Integer, String, DateTime

from backend.models.user import Base


class TokenBlacklist(Base):
    """已撤销的 JWT Token 记录。

    通过 jti (JWT ID) 精准标识单个 token，支持按用户批量撤销。
    expires_at 用于定时清理已自然过期的记录，避免表无限增长。
    """
    __tablename__ = "token_blacklist"

    id = Column(Integer, primary_key=True, autoincrement=True)
    jti = Column(String(64), unique=True, nullable=False, index=True)
    user_id = Column(Integer, nullable=False, index=True)
    token_type = Column(String(10), nullable=False)       # "access" | "refresh"
    expires_at = Column(DateTime, nullable=False, index=True)  # token 原始过期时间
    created_at = Column(DateTime, default=datetime.utcnow)

    def __repr__(self) -> str:
        return f"<TokenBlacklist jti={self.jti[:8]}... type={self.token_type} user={self.user_id}>"

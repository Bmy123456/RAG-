from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
from typing import Any


_SECRET_PATTERNS = (
    re.compile(r"(?i)(authorization\s*[:=]\s*bearer\s+)[^\s,;]+"),
    re.compile(r"(?i)((?:api[_-]?key|secret|password|token)\s*[:=]\s*)[^\s,;]+"),
)
_EMAIL = re.compile(r"(?<![\w.-])[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}(?![\w.-])")
_PHONE = re.compile(r"(?<!\d)(?:\+?86[- ]?)?1[3-9]\d{9}(?!\d)")


def hash_user_id(tenant_id: int | str | None, user_id: int | str | None, key: str) -> str:
    if tenant_id is None or user_id is None or not key:
        return ""
    payload = f"{tenant_id}:{user_id}".encode("utf-8")
    return hmac.new(key.encode("utf-8"), payload, hashlib.sha256).hexdigest()


def redact_text(value: str, max_chars: int = 4000) -> str:
    text = str(value or "")[:max_chars]
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub(r"\1[REDACTED]", text)
    text = _EMAIL.sub("[EMAIL]", text)
    text = _PHONE.sub("[PHONE]", text)
    return text


def sanitize(value: Any, *, max_chars: int = 4000) -> Any:
    if isinstance(value, str):
        return redact_text(value, max_chars=max_chars)
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if str(key).lower() in {"authorization", "api_key", "secret_key", "password", "token"}:
                result[key] = "[REDACTED]"
            else:
                result[key] = sanitize(item, max_chars=max_chars)
        return result
    if isinstance(value, (list, tuple)):
        return [sanitize(item, max_chars=max_chars) for item in value]
    return value


class ContentCipher:
    """AES-256-GCM envelope encryption for optional business detail fields."""

    def __init__(self, key: str):
        self._key = self._decode_key(key)

    @staticmethod
    def _decode_key(value: str) -> bytes | None:
        if not value:
            return None
        try:
            decoded = base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))
        except Exception:
            decoded = hashlib.sha256(value.encode("utf-8")).digest()
        return decoded if len(decoded) == 32 else hashlib.sha256(decoded).digest()

    @property
    def enabled(self) -> bool:
        return self._key is not None

    def encrypt(self, value: Any) -> str | None:
        if value in (None, "") or self._key is None:
            return None
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        nonce = __import__("os").urandom(12)
        plaintext = json.dumps(value, ensure_ascii=False).encode("utf-8")
        encrypted = AESGCM(self._key).encrypt(nonce, plaintext, b"rag-observability-v1")
        return base64.urlsafe_b64encode(nonce + encrypted).decode("ascii")

    def decrypt(self, value: str | None) -> Any:
        if not value or self._key is None:
            return None
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        payload = base64.urlsafe_b64decode(value.encode("ascii"))
        plaintext = AESGCM(self._key).decrypt(payload[:12], payload[12:], b"rag-observability-v1")
        return json.loads(plaintext.decode("utf-8"))

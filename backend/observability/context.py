from __future__ import annotations

import contextvars
import secrets
import time
from dataclasses import asdict, dataclass, replace
from typing import Any


def uuid7() -> str:
    """Generate an RFC 9562 UUIDv7 without requiring Python 3.14."""
    timestamp_ms = int(time.time() * 1000)
    random_bits = secrets.randbits(74)
    value = (timestamp_ms & ((1 << 48) - 1)) << 80
    value |= 0x7 << 76
    value |= ((random_bits >> 62) & 0xFFF) << 64
    value |= 0x2 << 62
    value |= random_bits & ((1 << 62) - 1)
    hexadecimal = f"{value:032x}"
    return f"{hexadecimal[:8]}-{hexadecimal[8:12]}-{hexadecimal[12:16]}-{hexadecimal[16:20]}-{hexadecimal[20:]}"


@dataclass(frozen=True)
class ObservabilityContext:
    request_id: str = ""
    trace_id: str = ""
    session_id: str = ""
    conversation_id: str = ""
    tenant_id: int | None = None
    kb_id: int | None = None
    user_id_hash: str = ""
    document_id: int | None = None
    version_id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {key: value for key, value in asdict(self).items() if value not in (None, "")}


_context: contextvars.ContextVar[ObservabilityContext] = contextvars.ContextVar(
    "rag_observability_context", default=ObservabilityContext()
)


def current_context() -> ObservabilityContext:
    return _context.get()


def bind_context(**values: Any) -> contextvars.Token:
    existing = current_context()
    permitted = {key: value for key, value in values.items() if hasattr(existing, key)}
    if permitted.get("session_id") and not permitted.get("conversation_id"):
        permitted["conversation_id"] = permitted["session_id"]
    return _context.set(replace(existing, **permitted))


def reset_context(token: contextvars.Token) -> None:
    _context.reset(token)


def clear_context() -> None:
    _context.set(ObservabilityContext())

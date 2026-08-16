from __future__ import annotations

import json
import logging
import traceback
from datetime import datetime, timezone

from backend.observability.context import current_context
from backend.observability.privacy import sanitize


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        message = record.getMessage()
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "service": getattr(record, "service", "rag-api"),
            "module": record.name,
            "event": getattr(record, "event", record.name),
            **current_context().to_dict(),
            "duration_ms": getattr(record, "duration_ms", None),
            "error_type": getattr(record, "error_type", None),
            "message": sanitize(message),
        }
        if record.exc_info:
            payload["exception"] = sanitize("".join(traceback.format_exception(*record.exc_info))[-4000:])
        payload.update(sanitize(getattr(record, "fields", {})))
        return json.dumps({key: value for key, value in payload.items() if value is not None}, ensure_ascii=False)


def configure_json_logging(level: str = "INFO", service: str = "rag-api") -> None:
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    for existing in list(root.handlers):
        root.removeHandler(existing)
    handler.addFilter(lambda record: setattr(record, "service", getattr(record, "service", service)) or True)
    root.addHandler(handler)

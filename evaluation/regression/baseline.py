from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_baseline(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def compare_metrics(current: dict[str, float], baseline: dict[str, float]) -> dict[str, dict[str, float | None]]:
    result = {}
    for name in sorted(set(current) | set(baseline)):
        value = current.get(name)
        old = baseline.get(name)
        result[name] = {
            "current": value,
            "baseline": old,
            "delta": value - old if value is not None and old is not None else None,
            "relative_delta": (value - old) / abs(old) if value is not None and old else None,
        }
    return result


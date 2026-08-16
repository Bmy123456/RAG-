from __future__ import annotations

from collections.abc import Iterable, Sequence


def percentile(values: Sequence[float], percentile_value: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * percentile_value / 100
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def summarize_latency(values: Sequence[float]) -> dict[str, float]:
    return {f"p{level}": percentile(values, level) for level in (50, 95, 99)}


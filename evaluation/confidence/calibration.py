from __future__ import annotations

from collections.abc import Sequence


def calibrate_thresholds(
    rows: Sequence[dict],
    thresholds: Sequence[float] = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
) -> list[dict[str, float]]:
    """Return threshold trade-offs; correctness must be supplied by the runner."""
    output = []
    for threshold in thresholds:
        selected = [row for row in rows if float(row.get("confidence", 0.0)) >= threshold]
        correct = sum(bool(row.get("correct")) for row in selected)
        high_wrong = sum(not bool(row.get("correct")) for row in selected)
        answerable = sum(bool(row.get("answerable", True)) for row in rows)
        abstained_correctly = sum(not bool(row.get("correct")) and not bool(row.get("answerable", True)) for row in rows if float(row.get("confidence", 0.0)) < threshold)
        output.append({
            "threshold": float(threshold),
            "coverage": len(selected) / len(rows) if rows else 0.0,
            "selective_accuracy": correct / len(selected) if selected else 0.0,
            "false_confident_rate": high_wrong / len(selected) if selected else 0.0,
            "abstention_accuracy": abstained_correctly / max(1, len(rows) - len(selected)) if answerable < len(rows) else 0.0,
        })
    return output


from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class QualityGateResult:
    passed: bool
    failures: tuple[str, ...] = field(default_factory=tuple)

    def as_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "failures": list(self.failures)}


def evaluate_quality_gate(
    current: dict[str, float],
    gates: dict[str, dict[str, float]],
    baseline: dict[str, float] | None = None,
    regression: dict[str, dict[str, float]] | None = None,
) -> QualityGateResult:
    failures: list[str] = []
    for name, rule in gates.items():
        if name not in current:
            failures.append(f"{name}: missing")
            continue
        value = current[name]
        if "min" in rule and value < rule["min"]:
            failures.append(f"{name}: {value:.4f} < min {rule['min']:.4f}")
        if "max" in rule and value > rule["max"]:
            failures.append(f"{name}: {value:.4f} > max {rule['max']:.4f}")
    for name, rule in (regression or {}).items():
        if name not in current or not baseline or name not in baseline:
            failures.append(f"{name}: baseline or current value missing")
            continue
        drop = baseline[name] - current[name]
        if drop > rule.get("max_drop", float("inf")):
            failures.append(f"{name}: drop {drop:.4f} > {rule['max_drop']:.4f}")
    return QualityGateResult(not failures, tuple(failures))


from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ConfidenceDecision:
    confidence: float
    level: str
    decision: str
    reason_codes: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "confidence": self.confidence,
            "level": self.level,
            "decision": self.decision,
            "reason_codes": list(self.reason_codes),
        }


def decide(
    result: dict[str, Any],
    *,
    high_threshold: float = 0.78,
    medium_threshold: float = 0.55,
    answerable: bool = True,
    expected_behavior: str = "answer",
) -> ConfidenceDecision:
    value = float(result.get("confidence", 0.0))
    if expected_behavior == "ask_for_more_context":
        return ConfidenceDecision(value, "low", "ask_for_more_context", ("additional_context_required",))
    if expected_behavior == "recommend_runtime_diagnosis":
        return ConfidenceDecision(value, "low", "recommend_runtime_diagnosis", ("runtime_evidence_required",))
    if not answerable or expected_behavior == "abstain":
        return ConfidenceDecision(value, "low", "abstain", ("knowledge_boundary",))
    if value >= high_threshold:
        return ConfidenceDecision(value, "high", "answer")
    if value >= medium_threshold:
        return ConfidenceDecision(value, "medium", "cautious_answer", ("limited_evidence",))
    return ConfidenceDecision(value, "low", "ask_for_more_context", ("insufficient_evidence",))

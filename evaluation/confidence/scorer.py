from __future__ import annotations

from dataclasses import asdict, dataclass
from statistics import mean
from typing import Any


@dataclass(frozen=True)
class ConfidenceSignals:
    retrieval_top1_score: float = 0.0
    retrieval_score_distribution: tuple[float, ...] = ()
    reranker_top1_score: float = 0.0
    reranker_margin: float = 0.0
    context_relevance: float = 0.0
    context_coverage: float = 0.0
    query_answerability: float = 0.0
    citation_support: float = 0.0
    llm_self_confidence: float = 0.0


DEFAULT_WEIGHTS = {
    "retrieval": 0.20,
    "reranker": 0.20,
    "context": 0.20,
    "answerability": 0.15,
    "citation": 0.20,
    "llm_self": 0.05,
}


def _bounded(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def score(signals: ConfidenceSignals | dict[str, Any], weights: dict[str, float] | None = None) -> dict[str, Any]:
    if isinstance(signals, dict):
        signals = ConfidenceSignals(**{key: value for key, value in signals.items() if key in ConfidenceSignals.__dataclass_fields__})
    config = {**DEFAULT_WEIGHTS, **(weights or {})}
    distribution = signals.retrieval_score_distribution
    retrieval = mean(distribution) if distribution else signals.retrieval_top1_score
    reranker = 0.7 * signals.reranker_top1_score + 0.3 * _bounded(signals.reranker_margin)
    context = 0.5 * signals.context_relevance + 0.5 * signals.context_coverage
    values = {
        "retrieval": _bounded(retrieval),
        "reranker": _bounded(reranker),
        "context": _bounded(context),
        "answerability": _bounded(signals.query_answerability),
        "citation": _bounded(signals.citation_support),
        "llm_self": _bounded(signals.llm_self_confidence),
    }
    total_weight = sum(config.values()) or 1.0
    confidence = _bounded(sum(values[key] * config.get(key, 0.0) for key in values) / total_weight)
    return {"confidence": confidence, "signals": asdict(signals), "components": values, "weights": config}


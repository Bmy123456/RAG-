from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


EXPECTED_BEHAVIORS = {
    "answer",
    "abstain",
    "ask_for_more_context",
    "recommend_runtime_diagnosis",
}


@dataclass(frozen=True)
class GoldenCase:
    id: str
    dataset_version: str
    split: str
    category: str
    subcategory: str
    difficulty: str
    question: str
    context: dict[str, Any]
    expected_answer: str
    reference_answer: str
    expected_keywords: list[str]
    forbidden_claims: list[str]
    gold_doc_ids: list[str]
    gold_chunk_ids: list[str]
    expected_sources: list[str]
    answerable: bool
    expected_behavior: str
    confidence_expected: str
    tags: list[str] = field(default_factory=list)
    source_refs: list[dict[str, Any]] = field(default_factory=list)
    review: dict[str, Any] = field(default_factory=dict)
    notes: str = ""


@dataclass(frozen=True)
class RetrievedItem:
    id: str
    document_id: str | None = None
    score: float | None = None
    content: str = ""
    source: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvaluationCaseResult:
    id: str
    query: str
    rewritten_query: str = ""
    retrieved_chunks: list[dict[str, Any]] = field(default_factory=list)
    reranked_chunks: list[dict[str, Any]] = field(default_factory=list)
    context: list[str] = field(default_factory=list)
    answer: str = ""
    citations: list[dict[str, Any]] = field(default_factory=list)
    confidence: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    latency: dict[str, float] = field(default_factory=dict)
    token_usage: dict[str, int] = field(default_factory=dict)
    judge_result: dict[str, Any] = field(default_factory=dict)
    failure_types: list[str] = field(default_factory=list)
    error: str | None = None
    trace: dict[str, Any] = field(default_factory=dict)


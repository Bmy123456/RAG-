from __future__ import annotations

from typing import Any


FAILURE_PRIORITY = (
    "SYSTEM_ERROR", "TIMEOUT", "CITATION_ERROR", "HALLUCINATION",
    "WRONG_ABSTENTION", "SHOULD_ABSTAIN", "CONTEXT_MISSING",
    "CONTEXT_NOISE", "RETRIEVAL_FAILURE", "RERANK_FAILURE",
    "QUERY_REWRITE_FAILURE", "GENERATION_ERROR", "CONFIDENCE_GATE_ERROR",
)


def classify_failures(case: Any, result: dict[str, Any]) -> list[str]:
    metrics = result.get("metrics", {})
    failures: set[str] = set(result.get("failure_types", []))
    error = str(result.get("error") or "")
    if error:
        failures.add("TIMEOUT" if "timeout" in error.casefold() else "SYSTEM_ERROR")
    if (case.gold_chunk_ids or case.gold_doc_ids) and metrics.get("recall@5", 0.0) == 0.0:
        failures.add("RETRIEVAL_FAILURE")
    if result.get("retrieved_chunks") and not result.get("reranked_chunks"):
        failures.add("RERANK_FAILURE")
    if case.answerable and not result.get("context"):
        failures.add("CONTEXT_MISSING")
    if case.answerable and metrics.get("context_noise_ratio", 0.0) > 0.7:
        failures.add("CONTEXT_NOISE")
    if metrics.get("citation_validity", 1.0) < 1.0 or (case.answerable and result.get("answer") and not result.get("citations")):
        failures.add("CITATION_ERROR")
    if metrics.get("forbidden_claim_hits", 0) > 0 or result.get("judge_result", {}).get("hallucination") is True:
        failures.add("HALLUCINATION")
    decision = result.get("confidence", {}).get("decision")
    correct = bool(metrics.get("answer_correct_deterministic", False))
    if not case.answerable and decision in {"answer", "cautious_answer"}:
        failures.add("SHOULD_ABSTAIN")
    if case.answerable and decision in {"abstain", "ask_for_more_context"} and case.expected_behavior == "answer":
        failures.add("WRONG_ABSTENTION")
    if result.get("confidence", {}).get("level") == "high" and not correct:
        failures.add("CONFIDENCE_GATE_ERROR")
    if result.get("answer") and not metrics.get("behavior_match", False):
        failures.add("GENERATION_ERROR")
    return [name for name in FAILURE_PRIORITY if name in failures]

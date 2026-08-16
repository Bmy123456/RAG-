from __future__ import annotations

import re
from collections.abc import Sequence


def _contains(text: str, phrase: str) -> bool:
    return phrase.casefold().strip() in text.casefold()


def keyword_coverage(answer: str, keywords: Sequence[str]) -> float:
    required = [item for item in keywords if item.strip()]
    if not required:
        return 1.0
    return sum(_contains(answer, item) for item in required) / len(required)


def forbidden_claim_hits(answer: str, forbidden_claims: Sequence[str]) -> int:
    return sum(_contains(answer, item) for item in forbidden_claims if item.strip())


def behavior_matches(answer: str, expected_behavior: str, answerable: bool) -> bool:
    text = answer.casefold().strip()
    if expected_behavior == "answer":
        return bool(text)
    if expected_behavior == "abstain":
        markers = ("无法", "不能确定", "没有足够", "insufficient", "cannot determine")
        return any(marker in text for marker in markers)
    if expected_behavior == "ask_for_more_context":
        markers = ("请提供", "需要提供", "请补充", "补充", "provide", "more context", "日志", "events")
        return any(marker in text for marker in markers)
    if expected_behavior == "recommend_runtime_diagnosis":
        markers = ("kubectl", "现场", "运行时", "logs", "describe", "events")
        return any(marker in text for marker in markers)
    return False


def evaluate_answer(case: dict, answer: str, citations: Sequence[dict] | None = None) -> dict[str, float | int | bool]:
    citations = citations or []
    answerable = bool(case.get("answerable", True))
    behavior_ok = behavior_matches(answer, str(case.get("expected_behavior", "answer")), answerable)
    keyword_score = keyword_coverage(answer, case.get("expected_keywords", []))
    forbidden = forbidden_claim_hits(answer, case.get("forbidden_claims", []))
    citation_count = len(citations)
    citation_required = answerable and case.get("expected_behavior") == "answer"
    return {
        "keyword_coverage": keyword_score,
        "forbidden_claim_hits": forbidden,
        "behavior_match": behavior_ok,
        "citation_present": bool(citations) if citation_required else True,
        "answerable": answerable,
        "answer_correct_deterministic": behavior_ok and forbidden == 0 and keyword_score >= 0.5,
        "citation_count": citation_count,
    }

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from evaluation.models import EXPECTED_BEHAVIORS, GoldenCase

CATEGORIES = {"fundamentals", "troubleshooting", "sop", "yaml", "unanswerable", "adversarial"}
DIFFICULTIES = {"easy", "medium", "hard"}
TARGET_DISTRIBUTION = {
    "fundamentals": 30,
    "troubleshooting": 45,
    "sop": 25,
    "yaml": 20,
    "unanswerable": 20,
    "adversarial": 10,
}


def _question_tokens(value: str) -> set[str]:
    return {item for item in re.findall(r"[\w-]+", value.casefold()) if len(item) > 1}


def _near_duplicates(rows: list[dict[str, Any]], threshold: float = 0.9) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    tokens = [(_question_tokens(str(row.get("question", ""))), str(row.get("id", ""))) for row in rows]
    for left in range(len(tokens)):
        left_tokens, left_id = tokens[left]
        if not left_tokens:
            continue
        for right in range(left + 1, len(tokens)):
            right_tokens, right_id = tokens[right]
            union = left_tokens | right_tokens
            similarity = len(left_tokens & right_tokens) / len(union) if union else 0.0
            if similarity >= threshold:
                candidates.append({"left_id": left_id, "right_id": right_id, "similarity": round(similarity, 4)})
    return candidates


def _read(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON at line {line_no}: {exc}") from exc
        if not isinstance(value, dict):
            raise ValueError(f"line {line_no} must be an object")
        rows.append(value)
    return rows


def validate_dataset(path: str | Path, *, require_approved: bool = False) -> dict[str, Any]:
    rows = _read(path)
    errors: list[str] = []
    ids: set[str] = set()
    normalized_questions: dict[str, str] = {}
    for index, row in enumerate(rows, 1):
        prefix = f"row {index}"
        case_id = row.get("id")
        if not isinstance(case_id, str) or not case_id.strip():
            errors.append(f"{prefix}: missing id")
        elif case_id in ids:
            errors.append(f"{prefix}: duplicate id {case_id}")
        else:
            ids.add(case_id)
        question = str(row.get("question", "")).strip()
        if len(question) < 3:
            errors.append(f"{prefix}: question is empty")
        normalized = re.sub(r"\s+", " ", question.casefold())
        if normalized in normalized_questions:
            errors.append(f"{prefix}: duplicate question of {normalized_questions[normalized]}")
        normalized_questions[normalized] = str(case_id)
        if row.get("category") not in CATEGORIES:
            errors.append(f"{prefix}: invalid category")
        if row.get("difficulty") not in DIFFICULTIES:
            errors.append(f"{prefix}: invalid difficulty")
        if row.get("expected_behavior") not in EXPECTED_BEHAVIORS:
            errors.append(f"{prefix}: invalid expected_behavior")
        if row.get("confidence_expected") not in {"high", "medium", "low"}:
            errors.append(f"{prefix}: invalid confidence_expected")
        if not isinstance(row.get("source_refs"), list) or not row["source_refs"]:
            errors.append(f"{prefix}: source_refs is required")
        else:
            for source_index, source in enumerate(row["source_refs"], 1):
                if not all(str(source.get(field, "")).strip() for field in ("source_type", "path", "quote", "content_hash")):
                    errors.append(f"{prefix}: source_refs[{source_index}] is incomplete")
                    continue
                expected_hash = "sha256:" + hashlib.sha256(str(source["quote"]).encode("utf-8")).hexdigest()
                if source.get("content_hash") != expected_hash:
                    errors.append(f"{prefix}: source_refs[{source_index}] content_hash mismatch")
        if row.get("answerable") is True and not str(row.get("reference_answer", "")).strip():
            errors.append(f"{prefix}: answerable cases require reference_answer")
        if row.get("answerable") is False and row.get("expected_behavior") == "answer":
            errors.append(f"{prefix}: unanswerable case cannot expect answer")
        if require_approved and row.get("review", {}).get("status") != "approved":
            errors.append(f"{prefix}: review.status is not approved")
    category_distribution = dict(Counter(row.get("category", "invalid") for row in rows))
    return {
        "valid": not errors,
        "path": str(path),
        "count": len(rows),
        "errors": errors,
        "category_distribution": category_distribution,
        "distribution_delta": {name: category_distribution.get(name, 0) - target for name, target in TARGET_DISTRIBUTION.items()},
        "difficulty_distribution": dict(Counter(row.get("difficulty", "invalid") for row in rows)),
        "answerable_count": sum(row.get("answerable") is True for row in rows),
        "unanswerable_count": sum(row.get("answerable") is False for row in rows),
        "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        "near_duplicates": _near_duplicates(rows),
    }


def load_cases(path: str | Path, *, validate: bool = True) -> list[GoldenCase]:
    result = validate_dataset(path) if validate else {"valid": True}
    if not result["valid"]:
        raise ValueError("dataset validation failed: " + "; ".join(result["errors"]))
    return [GoldenCase(**row) for row in _read(path)]

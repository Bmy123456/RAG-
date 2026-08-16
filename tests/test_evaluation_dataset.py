import json

import pytest

from evaluation.datasets.validator import validate_dataset


def _case(case_id="case-1", **overrides):
    value = {
        "id": case_id,
        "dataset_version": "test",
        "split": "golden",
        "category": "fundamentals",
        "subcategory": "pod",
        "difficulty": "easy",
        "question": "What is a Pod?",
        "context": {},
        "expected_answer": "A Pod is a unit.",
        "reference_answer": "A Pod is a unit.",
        "expected_keywords": [],
        "forbidden_claims": [],
        "gold_doc_ids": ["doc-1"],
        "gold_chunk_ids": [],
        "expected_sources": ["docs"],
        "answerable": True,
        "expected_behavior": "answer",
        "confidence_expected": "high",
        "tags": [],
        "source_refs": [{"path": "pod.md", "quote": "A Pod is a unit."}],
        "review": {"status": "approved"},
        "notes": "",
    }
    value.update(overrides)
    return value


def test_validator_rejects_duplicate_ids_and_invalid_category(tmp_path):
    path = tmp_path / "cases.jsonl"
    path.write_text("\n".join(json.dumps(item) for item in [_case(), _case(category="bad")]), encoding="utf-8")
    result = validate_dataset(path)
    assert not result["valid"]
    assert any("duplicate id" in error for error in result["errors"])
    assert any("invalid category" in error for error in result["errors"])


def test_validator_rejects_unanswerable_answer_behavior(tmp_path):
    path = tmp_path / "cases.jsonl"
    path.write_text(json.dumps(_case(answerable=False)), encoding="utf-8")
    result = validate_dataset(path)
    assert not result["valid"]


def test_validator_rejects_source_hash_mismatch(tmp_path):
    path = tmp_path / "cases.jsonl"
    value = _case()
    value["source_refs"][0].update({"source_type": "official_docs", "content_hash": "sha256:bad"})
    path.write_text(json.dumps(value), encoding="utf-8")
    result = validate_dataset(path)
    assert not result["valid"]
    assert any("content_hash mismatch" in error for error in result["errors"])

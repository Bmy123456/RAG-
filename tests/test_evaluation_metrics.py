from evaluation.confidence import ConfidenceSignals, decide, score
from evaluation.metrics.answer import evaluate_answer
from evaluation.metrics.citation import validate_citations
from evaluation.metrics.context import evaluate_context
from evaluation.metrics.retrieval import evaluate_retrieval
from evaluation.regression.quality_gate import evaluate_quality_gate
from evaluation.runners.adapters import FixtureAdapter
from evaluation.runners.eval_runner import run_evaluation


def test_retrieval_metrics_known_ranking():
    result = evaluate_retrieval(["noise", "gold-a", "gold-b"], ["gold-a", "gold-b"], (1, 3))
    assert result["hit_rate@1"] == 0.0
    assert result["precision@3"] == 2 / 3
    assert result["recall@3"] == 1.0
    assert result["mrr"] == 0.5


def test_context_and_answer_deterministic_metrics():
    context = evaluate_context("CrashLoopBackOff logs", ["CrashLoopBackOff logs"], ["CrashLoopBackOff logs"])
    assert context["context_precision"] == 1.0
    answer = evaluate_answer({"answerable": True, "expected_behavior": "answer", "expected_keywords": ["logs"], "forbidden_claims": []}, "Check logs")
    assert answer["answer_correct_deterministic"] is True


def test_confidence_gate_routes_evidence_levels():
    high = score(ConfidenceSignals(1, (1,), 1, 1, 1, 1, 1, 1, 0))
    assert decide(high).decision == "answer"
    low = score(ConfidenceSignals())
    assert decide(low, expected_behavior="recommend_runtime_diagnosis").decision == "recommend_runtime_diagnosis"


def test_citation_offsets_are_validated():
    snapshot = "before exact quote after"
    start = snapshot.index("exact quote")
    citations = [{"chunk_id": "c1", "quote": "exact quote", "start_char": start, "end_char": start + 11}]
    assert validate_citations(citations, {"c1": snapshot})["citation_validity"] == 1.0


def test_quality_gate_supports_absolute_and_regression_rules():
    passed = evaluate_quality_gate({"recall@5": 0.9}, {"recall@5": {"min": 0.85}}, {"recall@5": 0.91}, {"recall@5": {"max_drop": 0.02}})
    assert passed.passed
    failed = evaluate_quality_gate({"recall@5": 0.8}, {"recall@5": {"min": 0.85}})
    assert not failed.passed


class FakeJudge:
    def evaluate(self, _question, _answer, _context):
        return {"judge_status": "ok", "correctness": 1.0, "faithfulness": 0.9, "hallucination": False}


def test_runner_applies_judge_and_regression_gate(tmp_path):
    import hashlib
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text(__import__("json").dumps({
        "id": "case-1", "dataset_version": "test", "split": "smoke",
        "category": "fundamentals", "subcategory": "pod", "difficulty": "easy",
        "question": "What is a Pod?", "context": {}, "expected_answer": "unit",
        "reference_answer": "unit", "expected_keywords": ["unit"], "forbidden_claims": [],
        "gold_doc_ids": [], "gold_chunk_ids": ["c1"], "expected_sources": ["docs"],
        "answerable": True, "expected_behavior": "answer", "confidence_expected": "high",
        "tags": [], "source_refs": [{"source_type": "official_docs", "path": "pod.md", "quote": "unit", "content_hash": "sha256:" + hashlib.sha256(b"unit").hexdigest()}], "review": {"status": "approved"}, "notes": "",
    }), encoding="utf-8")
    adapter = FixtureAdapter({"case-1": {
        "id": "case-1", "query": "What is a Pod?", "answer": "unit",
        "retrieved_chunks": [{"chunk_id": "c1", "content": "unit"}],
        "reranked_chunks": [{"chunk_id": "c1", "content": "unit"}], "context": ["unit"],
        "confidence": {"retrieval_top1_score": 1, "reranker_top1_score": 1, "context_relevance": 1, "context_coverage": 1, "query_answerability": 1, "citation_support": 1},
    }})
    run = run_evaluation(
        dataset, adapter, tmp_path / "artifacts",
        quality_gates={"correctness": {"min": 0.9}}, judge=FakeJudge(),
        baseline_metrics={"correctness": 1.0}, regression_rules={"correctness": {"max_drop": 0.01}},
    )
    assert run["gate"]["passed"]
    assert run["summary"]["metrics"]["correctness"] == 1.0
    assert run["summary"]["regression"]["correctness"]["delta"] == 0.0

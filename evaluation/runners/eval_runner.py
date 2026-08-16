from __future__ import annotations

import argparse
import importlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evaluation.confidence import decide, score
from evaluation.datasets.validator import load_cases, validate_dataset
from evaluation.failures import classify_failures
from evaluation.metrics.answer import evaluate_answer
from evaluation.metrics.context import evaluate_context
from evaluation.metrics.citation import validate_citations
from evaluation.metrics.retrieval import aggregate_retrieval, evaluate_retrieval
from evaluation.metrics.performance import summarize_latency
from evaluation.regression.baseline import compare_metrics, load_baseline
from evaluation.regression.quality_gate import evaluate_quality_gate
from evaluation.reports.generator import write_report
from evaluation.runners.adapters import AgentFixtureAdapter, FixtureAdapter, EvaluationRAGAdapter
from evaluation.utils.git_metadata import git_sha


def _as_ids(items: list[dict[str, Any]]) -> list[str]:
    return [str(item.get("chunk_id", item.get("id", ""))) for item in items]


def _as_document_ids(items: list[dict[str, Any]]) -> list[str]:
    output = []
    for item in items:
        metadata = item.get("metadata", {}) or {}
        value = item.get("document_id", metadata.get("document_id", metadata.get("source_doc_id")))
        if value is not None:
            output.append(str(value))
    return output


def _load_adapter_factory(path: str, mode: str, config: dict[str, Any]) -> EvaluationRAGAdapter:
    module_name, separator, attribute = path.partition(":")
    if not separator:
        raise ValueError("--adapter-factory must use module:function format")
    factory = getattr(importlib.import_module(module_name), attribute)
    adapter = factory(mode=mode, config=config)
    if not hasattr(adapter, "run_case"):
        raise TypeError("adapter factory must return an EvaluationRAGAdapter")
    return adapter


def _load_factory(path: str, **kwargs):
    module_name, separator, attribute = path.partition(":")
    if not separator:
        raise ValueError("factory path must use module:function format")
    return getattr(importlib.import_module(module_name), attribute)(**kwargs)


def run_evaluation(
    dataset: str | Path,
    adapter: EvaluationRAGAdapter,
    output_dir: str | Path,
    mode: str = "standard",
    quality_gates: dict | None = None,
    metadata: dict[str, Any] | None = None,
    *,
    judge: Any | None = None,
    baseline_metrics: dict[str, float] | None = None,
    regression_rules: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    validation = validate_dataset(dataset)
    if not validation["valid"]:
        raise ValueError("dataset validation failed: " + "; ".join(validation["errors"]))
    cases = load_cases(dataset, validate=False)
    results: list[dict[str, Any]] = []
    retrieval_rows: list[dict[str, float]] = []
    start = time.perf_counter()
    for case in cases:
        case_start = time.perf_counter()
        try:
            result = adapter.run_case(case)
            result_dict = result.__dict__.copy()
            retrieved_ids = _as_ids(result.retrieved_chunks)
            retrieved_document_ids = _as_document_ids(result.retrieved_chunks)
            chunk_metrics = evaluate_retrieval(retrieved_ids, case.gold_chunk_ids) if case.gold_chunk_ids else {}
            document_metrics = evaluate_retrieval(retrieved_document_ids, case.gold_doc_ids) if case.gold_doc_ids else {}
            primary_metrics = chunk_metrics or document_metrics
            result_dict["metrics"] = {
                **result.metrics,
                **primary_metrics,
                **{f"chunk_{key}": value for key, value in chunk_metrics.items()},
                **{f"document_{key}": value for key, value in document_metrics.items()},
                **evaluate_context(case.question, result.context, [str(ref.get("quote", "")) for ref in case.source_refs]),
                **evaluate_answer(case.__dict__, result.answer, result.citations),
            }
            snapshots = result.trace.get("snapshots", {}) if isinstance(result.trace, dict) else {}
            if snapshots:
                result_dict["metrics"].update(validate_citations(result.citations, snapshots))
            else:
                result_dict["metrics"].setdefault("citation_validity", 1.0 if not result.citations else 0.0)
            if primary_metrics:
                retrieval_rows.append({key: value for key, value in primary_metrics.items()})
            confidence = score(result.confidence.get("signals", result.confidence) if result.confidence else {})
            result_dict["confidence"] = {**confidence, **decide(confidence, answerable=case.answerable, expected_behavior=case.expected_behavior).as_dict()}
            if judge is not None:
                result_dict["judge_result"] = judge.evaluate(case.question, result.answer, result.context)
            result_dict["failure_types"] = classify_failures(case, result_dict)
        except Exception as exc:  # isolate a bad case from the batch
            result_dict = {"id": case.id, "query": case.question, "error": str(exc), "failure_types": ["SYSTEM_ERROR"], "metrics": {}}
        result_dict.setdefault("latency", {})["end_to_end_ms"] = (time.perf_counter() - case_start) * 1000
        results.append(result_dict)
    metrics = aggregate_retrieval(retrieval_rows)
    for name in ("keyword_coverage", "context_precision", "context_recall", "context_relevance", "answer_correct_deterministic", "citation_validity"):
        values = [
            float(item.get("metrics", {}).get(name, 0.0))
            for item, case in zip(results, cases)
            if case.answerable or name not in {"context_precision", "context_recall", "citation_validity"}
        ]
        if values:
            metrics[name] = sum(values) / len(values)
    answered = [item for item in results if item.get("confidence", {}).get("decision") in {"answer", "cautious_answer"}]
    high = [item for item in results if item.get("confidence", {}).get("level") == "high"]
    unanswerable = [item for item, case in zip(results, cases) if not case.answerable]
    metrics.update({
        "answer_coverage": len(answered) / len(results) if results else 0.0,
        "selective_accuracy": sum(bool(item.get("metrics", {}).get("answer_correct_deterministic")) for item in answered) / len(answered) if answered else 0.0,
        "false_confident_rate": sum(not bool(item.get("metrics", {}).get("answer_correct_deterministic")) for item in high) / len(high) if high else 0.0,
        "abstention_accuracy": sum(item.get("confidence", {}).get("decision") not in {"answer", "cautious_answer"} for item in unanswerable) / len(unanswerable) if unanswerable else 1.0,
        "error_rate": sum(bool(item.get("error")) for item in results) / len(results) if results else 0.0,
    })
    judged = [item.get("judge_result", {}) for item in results if item.get("judge_result", {}).get("judge_status") == "ok"]
    if judged:
        for name in ("correctness", "faithfulness", "relevance", "completeness", "citation_correctness"):
            values = [float(item[name]) for item in judged if isinstance(item.get(name), (int, float))]
            if values:
                metrics[name] = sum(values) / len(values)
        metrics["hallucination_rate"] = sum(item.get("hallucination") is True for item in judged) / len(judged)
        metrics["judge_coverage"] = len(judged) / len(results) if results else 0.0
    else:
        metrics["correctness"] = metrics.get("answer_correct_deterministic", 0.0)
    latency_summary = summarize_latency([float(item.get("latency", {}).get("end_to_end_ms", 0.0)) for item in results])
    metrics.update({f"end_to_end_{name}_ms": value for name, value in latency_summary.items()})
    failure_counts: dict[str, int] = {}
    for item in results:
        for failure in item.get("failure_types", []):
            failure_counts[failure] = failure_counts.get(failure, 0) + 1
    gate_result = evaluate_quality_gate(metrics, quality_gates or {}, baseline_metrics, regression_rules)
    comparison = compare_metrics(metrics, baseline_metrics or {}) if baseline_metrics else {}
    adapter_metadata = dict(getattr(adapter, "metadata", {}) or {})
    summary = {"run_id": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"), "mode": mode, "case_count": len(results), "elapsed_ms": (time.perf_counter() - start) * 1000, "metrics": metrics, "failure_counts": failure_counts, "regression": comparison, "validation": validation, "metadata": {"git_sha": git_sha(), **adapter_metadata, **(metadata or {})}}
    gate = gate_result.as_dict()
    write_report(output_dir, summary, results, gate)
    Path(output_dir, "metadata.json").write_text(json.dumps(summary["metadata"], ensure_ascii=False, indent=2), encoding="utf-8")
    return {"summary": summary, "gate": gate, "cases": results}


def main() -> int:
    parser = argparse.ArgumentParser(description="Run deterministic Kubernetes RAG evaluation")
    parser.add_argument("--dataset", default="evaluation/datasets/golden_smoke.jsonl")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--mode", choices=("standard", "agentic"), default="standard")
    parser.add_argument("--fixtures", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--adapter-factory", default=None, help="Production adapter factory in module:function format")
    parser.add_argument("--judge-factory", default=None, help="Optional Judge factory in module:function format")
    parser.add_argument("--quality-gate-config", default=None)
    parser.add_argument("--baseline", default=None)
    args = parser.parse_args()
    fixtures = {}
    if args.fixtures:
        for line in Path(args.fixtures).read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                fixtures[item["id"]] = item
    config = {}
    if args.config:
        try:
            import yaml
            config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
        except ImportError:
            raise SystemExit("PyYAML is required when --config is used")
    gate_config = {}
    if args.quality_gate_config:
        import yaml
        gate_config = yaml.safe_load(Path(args.quality_gate_config).read_text(encoding="utf-8")) or {}
    output = args.output_dir or str(Path("artifacts/evaluation") / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    gates = gate_config.get("quality_gates", config.get("quality_gates", {}))
    regression_rules = gate_config.get("regression", config.get("regression", {}))
    baseline_metrics = None
    if args.baseline:
        baseline = load_baseline(args.baseline)
        loaded_metrics = baseline.get("metrics", baseline)
        baseline_metrics = loaded_metrics if loaded_metrics else None
        if baseline_metrics is None:
            regression_rules = {}
    if args.adapter_factory:
        adapter = _load_adapter_factory(args.adapter_factory, args.mode, config)
    else:
        adapter = AgentFixtureAdapter(fixtures) if args.mode == "agentic" else FixtureAdapter(fixtures)
    judge = _load_factory(args.judge_factory, config=config) if args.judge_factory else None
    run = run_evaluation(
        args.dataset, adapter, output, args.mode, gates,
        {"config": config, "dataset_version": config.get("dataset_version", "unknown")},
        judge=judge, baseline_metrics=baseline_metrics, regression_rules=regression_rules,
    )
    if config:
        import yaml
        Path(output, "config_snapshot.yaml").write_text(yaml.safe_dump(config, sort_keys=True, allow_unicode=True), encoding="utf-8")
    print(json.dumps({"summary": run["summary"], "gate": run["gate"]}, ensure_ascii=False, indent=2))
    return 0 if run["gate"]["passed"] else 1

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any


def _markdown(summary: dict[str, Any], cases: list[dict[str, Any]], gate: dict[str, Any]) -> str:
    lines = ["# RAG Evaluation Report", "", f"- Cases: {summary.get('case_count', len(cases))}", f"- Mode: {summary.get('mode', 'standard')}", f"- Gate: {'PASS' if gate.get('passed') else 'FAIL'}", "", "## Metrics"]
    for name, value in sorted(summary.get("metrics", {}).items()):
        lines.append(f"- `{name}`: {value:.4f}" if isinstance(value, (int, float)) else f"- `{name}`: {value}")
    if summary.get("metadata", {}).get("dataset_version"):
        lines.append(f"- Dataset: `{summary['metadata']['dataset_version']}`")
    if gate.get("failures"):
        lines += ["", "## Failures", *[f"- {item}" for item in gate["failures"]]]
    if summary.get("failure_counts"):
        lines += ["", "## Failure Taxonomy"]
        lines.extend(f"- `{name}`: {count}" for name, count in sorted(summary["failure_counts"].items()))
    if summary.get("regression"):
        lines += ["", "## Regression", "", "| Metric | Current | Baseline | Delta |", "|---|---:|---:|---:|"]
        for name, values in sorted(summary["regression"].items()):
            lines.append(f"| `{name}` | {values.get('current')} | {values.get('baseline')} | {values.get('delta')} |")
    failed = [item for item in cases if item.get("failure_types")]
    if failed:
        lines += ["", "## Worst Cases", "", "| Case | Failures | Confidence |", "|---|---|---:|"]
        ranked = sorted(
            failed,
            key=lambda item: (
                "CONFIDENCE_GATE_ERROR" not in item.get("failure_types", []),
                -float(item.get("confidence", {}).get("confidence", 0.0)),
            ),
        )[:10]
        for item in ranked:
            lines.append(f"| `{item.get('id')}` | {', '.join(item.get('failure_types', []))} | {float(item.get('confidence', {}).get('confidence', 0.0)):.4f} |")
    return "\n".join(lines) + "\n"


def write_report(output_dir: str | Path, summary: dict[str, Any], cases: list[dict[str, Any]], gate: dict[str, Any]) -> None:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    markdown = _markdown(summary, cases, gate)
    (directory / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (directory / "cases.jsonl").write_text("\n".join(json.dumps(item, ensure_ascii=False) for item in cases) + "\n", encoding="utf-8")
    (directory / "failures.jsonl").write_text("\n".join(json.dumps(item, ensure_ascii=False) for item in cases if item.get("failure_types")) + "\n", encoding="utf-8")
    (directory / "report.md").write_text(markdown, encoding="utf-8")
    rows = "".join(f"<tr><td>{html.escape(str(item.get('id')))}</td><td>{html.escape(str(item.get('answer', '')))}</td><td>{html.escape(', '.join(item.get('failure_types', [])))}</td></tr>" for item in cases)
    (directory / "report.html").write_text(f"<html><body><h1>RAG Evaluation Report</h1><p>Gate: {html.escape(str(gate.get('passed')))}</p><table><tr><th>ID</th><th>Answer</th><th>Failures</th></tr>{rows}</table></body></html>", encoding="utf-8")

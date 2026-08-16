from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _hash(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def convert_legacy(source: Path, version: str) -> list[dict]:
    rows = []
    for line in source.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        old = json.loads(line)
        edge = old.get("edge_case_type")
        category = {"concept": "fundamentals", "task": "sop", "reference": "fundamentals"}.get(old.get("category"), "adversarial")
        if edge == "outdated_config":
            category = "yaml"
        elif edge == "ambiguous_query":
            category = "unanswerable"
        elif edge == "multi_hop":
            category = "adversarial"
        answerable = not (edge == "ambiguous_query")
        behavior = "answer" if answerable else "ask_for_more_context"
        answer = old.get("golden_answer", "")
        contexts = old.get("ground_truth_contexts") or [answer]
        quote = contexts[0] if contexts else answer
        rows.append({
            "id": old.get("id", "legacy"),
            "dataset_version": version,
            "split": "golden",
            "category": category,
            "subcategory": edge or category,
            "difficulty": "medium",
            "question": old.get("question", ""),
            "context": {"cluster_version": "1.34", "namespace": "default", "yaml": None, "events": [], "logs": []},
            "expected_answer": answer,
            "reference_answer": answer,
            "expected_keywords": [],
            "forbidden_claims": [],
            "gold_doc_ids": [old.get("source_file", "legacy")],
            "gold_chunk_ids": [],
            "expected_sources": ["legacy-kubernetes-docs"],
            "answerable": answerable,
            "expected_behavior": behavior,
            "confidence_expected": "medium" if not answerable else "high",
            "tags": [category],
            "source_refs": [{"source_type": "official_docs", "path": old.get("source_file", "legacy"), "quote": quote, "content_hash": _hash(quote)}],
            "review": {"status": "needs_review", "reviewer": "migration"},
            "notes": "Migrated from legacy golden_test_set.jsonl; human review required.",
        })
    return rows


def load_legacy_seed(source: Path, output: Path, version: str) -> list[dict]:
    if source.exists():
        return convert_legacy(source, version)
    if output.exists():
        seeds = []
        for line in output.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if str(row.get("notes", "")).startswith("Migrated from legacy"):
                row["dataset_version"] = version
                row["split"] = "golden"
                if not row.get("answerable", True):
                    row["gold_doc_ids"] = []
                    row["gold_chunk_ids"] = []
                seeds.append(row)
        if seeds:
            return seeds
    raise FileNotFoundError(
        f"legacy source {source} is missing and {output} has no migrated seed cases"
    )


def _stratified_smoke(rows: list[dict], size: int = 30) -> list[dict]:
    categories: dict[str, list[dict]] = {}
    for row in rows:
        categories.setdefault(row["category"], []).append(row)
    for bucket in categories.values():
        bucket.sort(key=lambda row: (not str(row["id"]).startswith("k8s_"), str(row["id"])))
    selected: list[dict] = []
    order = ["fundamentals", "troubleshooting", "sop", "yaml", "unanswerable", "adversarial"]
    while len(selected) < size and any(categories.values()):
        for category in order:
            bucket = categories.get(category, [])
            if bucket and len(selected) < size:
                selected.append(bucket.pop(0) | {"split": "smoke"})
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert legacy cases into the versioned Golden Dataset")
    parser.add_argument("--source", default=str(ROOT / "data/evaluation/golden_test_set.jsonl"))
    parser.add_argument("--output", default=str(ROOT / "evaluation/datasets/golden_v1.jsonl"))
    parser.add_argument("--smoke-output", default=str(ROOT / "evaluation/datasets/golden_smoke.jsonl"))
    parser.add_argument("--version", default="golden_v1")
    parser.add_argument("--fixture-output", default=str(ROOT / "evaluation/fixtures/offline_smoke_results.jsonl"))
    args = parser.parse_args()
    output = Path(args.output)
    from evaluation.datasets.curated_k8s import curated_cases
    rows = load_legacy_seed(Path(args.source), output, args.version) + curated_cases()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")
    smoke = _stratified_smoke(rows, min(30, len(rows)))
    Path(args.smoke_output).write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in smoke) + "\n", encoding="utf-8")
    fixtures = []
    for row in smoke:
        quote = row["source_refs"][0]["quote"]
        chunk_id = row["gold_chunk_ids"][0] if row["gold_chunk_ids"] else f"fixture:{row['id']}:001"
        document_id = row["gold_doc_ids"][0] if row["gold_doc_ids"] else "evaluation-policy"
        document = {"chunk_id": chunk_id, "document_id": document_id, "content": quote, "score": 1.0}
        answer = row["reference_answer"]
        citation = {
            "citation_id": f"cite-{row['id']}-001",
            "chunk_id": chunk_id,
            "quote": quote,
            "start_char": 0,
            "end_char": len(quote),
        }
        fixture = {
            "id": row["id"], "query": row["question"], "answer": answer,
            "retrieved_chunks": [document] if row["answerable"] else [],
            "reranked_chunks": [document] if row["answerable"] else [],
            "context": [quote] if row["answerable"] else [],
            "citations": [citation] if row["answerable"] else [],
            "trace": {"snapshots": {chunk_id: quote}},
            "confidence": {
                "retrieval_top1_score": 1.0 if row["answerable"] else 0.0,
                "reranker_top1_score": 1.0 if row["answerable"] else 0.0,
                "context_relevance": 1.0 if row["answerable"] else 0.0,
                "context_coverage": 1.0 if row["answerable"] else 0.0,
                "query_answerability": 1.0 if row["answerable"] else 0.0,
                "citation_support": 1.0 if row["answerable"] else 0.0
            },
            "rounds": [{
                "tool": "knowledge_base_search", "arguments": {"query": row["question"], "top_k": 5},
                "documents": [document] if row["answerable"] else [], "elapsed_ms": 1
            }],
            "final": {
                "answer": answer, "retrieved_chunks": [document] if row["answerable"] else [],
                "reranked_chunks": [document] if row["answerable"] else [], "context": [quote] if row["answerable"] else [],
                "citations": [citation] if row["answerable"] else [],
                "trace": {"snapshots": {chunk_id: quote}},
                "confidence": {
                    "retrieval_top1_score": 1.0 if row["answerable"] else 0.0,
                    "reranker_top1_score": 1.0 if row["answerable"] else 0.0,
                    "context_relevance": 1.0 if row["answerable"] else 0.0,
                    "context_coverage": 1.0 if row["answerable"] else 0.0,
                    "query_answerability": 1.0 if row["answerable"] else 0.0,
                    "citation_support": 1.0 if row["answerable"] else 0.0
                }
            }
        }
        fixtures.append(fixture)
    fixture_path = Path(args.fixture_output)
    fixture_path.parent.mkdir(parents=True, exist_ok=True)
    fixture_path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in fixtures) + "\n", encoding="utf-8")
    manifest = {
        "dataset_version": args.version,
        "source": str(Path(args.source).as_posix()),
        "cases": {row["id"]: row["source_refs"] for row in rows},
    }
    manifest_path = output.parent / "sources.manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"count": len(rows), "smoke_count": len(smoke), "output": str(output), "manifest": str(manifest_path), "fixtures": str(fixture_path)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

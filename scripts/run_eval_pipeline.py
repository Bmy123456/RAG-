"""Compatibility wrapper for the unified evaluation runner.

Use ``python -m evaluation.run`` for new automation.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluation.runners.adapters import FixtureAdapter
from evaluation.runners.eval_runner import run_evaluation


def main() -> int:
    parser = argparse.ArgumentParser(description="Deprecated compatibility entrypoint")
    parser.add_argument("--test-set", default=str(ROOT / "evaluation/datasets/golden_smoke.jsonl"))
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--output", default=None)
    parser.add_argument("--gate", action="store_true")
    parser.add_argument("--skip-ragas", action="store_true")
    parser.add_argument("--kb-id", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--faithfulness", type=float, default=0.70)
    parser.add_argument("--context-recall", type=float, default=0.60)
    parser.add_argument("--answer-relevancy", type=float, default=0.70)
    parser.add_argument("--context-precision", type=float, default=0.60)
    args = parser.parse_args()
    output_dir = args.output or str(ROOT / "artifacts/evaluation" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    gates = {"context_recall": {"min": args.context_recall}, "context_precision": {"min": args.context_precision}} if args.gate else None
    print("scripts/run_eval_pipeline.py is deprecated; delegating to evaluation.run")
    result = run_evaluation(args.test_set, FixtureAdapter(), output_dir, quality_gates=gates)
    return 0 if result["gate"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

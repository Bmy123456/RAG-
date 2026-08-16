from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluation.datasets.validator import validate_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate a versioned RAG evaluation JSONL dataset")
    parser.add_argument("dataset", nargs="?", default=str(ROOT / "evaluation/datasets/golden_v1.jsonl"))
    parser.add_argument("--require-approved", action="store_true")
    parser.add_argument("--require-target-distribution", action="store_true")
    args = parser.parse_args()
    result = validate_dataset(args.dataset, require_approved=args.require_approved)
    if args.require_target_distribution and any(result["distribution_delta"].values()):
        result["valid"] = False
        result["errors"].append(f"category distribution does not match target: {result['distribution_delta']}")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

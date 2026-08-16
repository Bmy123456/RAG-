from __future__ import annotations

import argparse
import json
from pathlib import Path

from .runners.adapters import FixtureAdapter
from .runners.experiment_runner import compare_experiments


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare offline RAG experiment configurations")
    parser.add_argument("--dataset", default="evaluation/datasets/golden_smoke.jsonl")
    parser.add_argument("--config", action="append", required=True)
    parser.add_argument("--output-root", default="artifacts/experiments")
    args = parser.parse_args()
    configs = [json.loads(Path(path).read_text(encoding="utf-8")) for path in args.config]
    results = compare_experiments(args.dataset, lambda _config: FixtureAdapter(), configs, args.output_root)
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


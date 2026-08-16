from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .eval_runner import run_evaluation


def compare_experiments(
    dataset: str,
    adapter_factory,
    configs: Sequence[Mapping[str, Any]],
    output_root: str,
    mode: str = "standard",
) -> list[dict[str, Any]]:
    results = []
    for config in configs:
        name = str(config.get("experiment", {}).get("name", "variant"))
        adapter = adapter_factory(config)
        result = run_evaluation(dataset, adapter, f"{output_root}/{name}", mode)
        results.append({"name": name, "config": dict(config), "summary": result["summary"], "gate": result["gate"]})
    return results


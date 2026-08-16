from __future__ import annotations

import math
from collections.abc import Iterable, Sequence


def _relevant(values: Iterable[str]) -> set[str]:
    return {str(value) for value in values if value is not None}


def hit_rate_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    if k <= 0:
        return 0.0
    gold = _relevant(relevant)
    return float(bool(set(retrieved[:k]) & gold)) if gold else 0.0


def precision_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    if k <= 0:
        return 0.0
    gold = _relevant(relevant)
    return sum(item in gold for item in retrieved[:k]) / k


def recall_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    gold = _relevant(relevant)
    if not gold or k <= 0:
        return 0.0
    return len(set(retrieved[:k]) & gold) / len(gold)


def mrr(retrieved: Sequence[str], relevant: Iterable[str]) -> float:
    gold = _relevant(relevant)
    for rank, item in enumerate(retrieved, 1):
        if item in gold:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    gold = _relevant(relevant)
    if not gold or k <= 0:
        return 0.0
    dcg = sum(
        (1.0 if item in gold else 0.0) / math.log2(rank + 1)
        for rank, item in enumerate(retrieved[:k], 1)
    )
    ideal_hits = min(len(gold), k)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / ideal if ideal else 0.0


def evaluate_retrieval(
    retrieved: Sequence[str],
    relevant: Iterable[str],
    ks: Sequence[int] = (1, 3, 5, 10),
) -> dict[str, float]:
    gold = _relevant(relevant)
    result: dict[str, float] = {"mrr": mrr(retrieved, gold)}
    for k in ks:
        result[f"hit_rate@{k}"] = hit_rate_at_k(retrieved, gold, k)
        result[f"precision@{k}"] = precision_at_k(retrieved, gold, k)
        result[f"recall@{k}"] = recall_at_k(retrieved, gold, k)
        result[f"ndcg@{k}"] = ndcg_at_k(retrieved, gold, k)
    return result


def aggregate_retrieval(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = sorted({key for row in rows for key in row})
    return {key: sum(row.get(key, 0.0) for row in rows) / len(rows) for key in keys}


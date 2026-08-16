from __future__ import annotations

import re
from collections.abc import Iterable, Sequence


def _tokens(text: str) -> set[str]:
    return {token for token in re.findall(r"[\w-]+", text.casefold()) if len(token) > 1}


def context_precision(contexts: Sequence[str], gold_contexts: Sequence[str]) -> float:
    if not contexts:
        return 0.0
    gold = [_tokens(item) for item in gold_contexts]
    useful = sum(any(tokens and tokens & expected for expected in gold) for tokens in map(_tokens, contexts))
    return useful / len(contexts)


def context_recall(contexts: Sequence[str], gold_contexts: Sequence[str]) -> float:
    if not gold_contexts:
        return 0.0
    joined = _tokens(" ".join(contexts))
    covered = sum(bool(_tokens(item) & joined) for item in gold_contexts)
    return covered / len(gold_contexts)


def context_noise_ratio(contexts: Sequence[str], gold_contexts: Sequence[str]) -> float:
    return 1.0 - context_precision(contexts, gold_contexts) if contexts else 1.0


def context_relevance(query: str, contexts: Sequence[str]) -> float:
    query_tokens = _tokens(query)
    if not contexts or not query_tokens:
        return 0.0
    scores = [len(query_tokens & _tokens(item)) / len(query_tokens) for item in contexts]
    return min(1.0, sum(scores) / len(scores))


def evaluate_context(query: str, contexts: Sequence[str], gold_contexts: Sequence[str]) -> dict[str, float | int]:
    token_count = sum(len(_tokens(item)) for item in contexts)
    return {
        "context_precision": context_precision(contexts, gold_contexts),
        "context_recall": context_recall(contexts, gold_contexts),
        "context_relevance": context_relevance(query, contexts),
        "context_noise_ratio": context_noise_ratio(contexts, gold_contexts),
        "context_count": len(contexts),
        "context_token_count": token_count,
    }


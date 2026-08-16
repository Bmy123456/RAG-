from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from .cache import JudgeCache, judge_cache_key
from .prompts import JUDGE_PROMPT_VERSION


class LLMJudge:
    """Small provider-neutral Judge wrapper.

    ``complete`` is injected by the application, keeping offline CI free of
    network calls and making the Judge straightforward to mock in tests.
    """

    def __init__(self, complete: Callable[[str], str], model: str, cache: JudgeCache | None = None, prompt_version: str = JUDGE_PROMPT_VERSION):
        self.complete = complete
        self.model = model
        self.cache = cache
        self.prompt_version = prompt_version

    def evaluate(self, question: str, answer: str, context: list[str]) -> dict[str, Any]:
        key = judge_cache_key(question, answer, context, self.prompt_version, self.model)
        if self.cache:
            cached = self.cache.get(key)
            if cached is not None:
                return {**cached, "cache_hit": True}
        prompt = json.dumps({"question": question, "answer": answer, "context": context}, ensure_ascii=False)
        try:
            value = json.loads(self.complete(prompt))
            if not isinstance(value, dict):
                raise ValueError("Judge response must be an object")
            value.setdefault("judge_status", "ok")
        except Exception as exc:
            value = {"judge_status": "error", "error": str(exc)}
        value["cache_hit"] = False
        if self.cache and value.get("judge_status") == "ok":
            self.cache.put(key, value)
        return value


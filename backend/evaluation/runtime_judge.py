"""Cached LLM Judge factory backed by the production generator client."""

from __future__ import annotations

from pathlib import Path

from evaluation.judges.cache import JudgeCache
from evaluation.judges.llm_judge import LLMJudge
from evaluation.judges.prompts import JUDGE_SYSTEM_PROMPT


def create_judge(*, config: dict):
    from backend.evaluation.runtime_adapter import get_runtime
    from langchain_core.messages import HumanMessage, SystemMessage

    runtime = get_runtime()
    judge_config = config.get("judge", {})
    model = str(judge_config.get("model") or getattr(runtime.app.state.generator, "model_name", "unknown"))
    cache_path = Path(judge_config.get("cache_path", ".evaluation-cache/judge.json"))

    def complete(prompt: str) -> str:
        response = runtime.app.state.generator._llm.invoke([
            SystemMessage(content=JUDGE_SYSTEM_PROMPT),
            HumanMessage(content=prompt),
        ])
        return str(response.content or "")

    return LLMJudge(complete, model, JudgeCache(cache_path))


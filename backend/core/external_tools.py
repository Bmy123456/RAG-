"""External Agent tools: Tavily web search and E2B code execution."""

from __future__ import annotations

import asyncio
import hashlib
import html
import inspect
import json
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlparse

import httpx


def _clean_text(value: Any, limit: int) -> str:
    text = html.unescape(re.sub(r"<[^>]+>", " ", str(value or "")))
    return re.sub(r"\s+", " ", text).strip()[:limit]


def _safe_url(value: Any) -> str | None:
    url = str(value or "").strip()
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return None
    return url[:2048]


class TavilySearchClient:
    endpoint = "https://api.tavily.com/search"

    def __init__(self, api_key: str, timeout_seconds: int = 8, http_client_factory=None):
        self._api_key = api_key
        self._timeout = timeout_seconds
        self._http_client_factory = http_client_factory or httpx.AsyncClient

    async def search(self, query: str, max_results: int, topic: str) -> list[dict[str, Any]]:
        payload = {
            "api_key": self._api_key,
            "query": query,
            "topic": topic,
            "max_results": max_results,
            "search_depth": "basic",
            "include_answer": False,
            "include_raw_content": False,
            "include_images": False,
        }
        async with self._http_client_factory(timeout=self._timeout) as client:
            response = await client.post(self.endpoint, json=payload)
            response.raise_for_status()
            data = response.json()
        results = []
        retrieved_at = datetime.now(timezone.utc).isoformat()
        for item in data.get("results", [])[:max_results]:
            url = _safe_url(item.get("url"))
            content = _clean_text(item.get("content"), 4000)
            if not url or not content:
                continue
            results.append({
                "title": _clean_text(item.get("title"), 300) or url,
                "url": url,
                "content": content,
                "score": max(0.0, min(float(item.get("score") or 0.0), 1.0)),
                "retrieved_at": retrieved_at,
                "content_hash": hashlib.sha256(content.encode("utf-8")).hexdigest(),
            })
        return results


@dataclass
class CodeExecution:
    execution_id: str
    code_hash: str
    output: str
    error: str
    elapsed_ms: int


class E2BCodeSandbox:
    """Fail-closed adapter for one-shot, network-disabled Python sandboxes."""

    def __init__(
        self, api_key: str, template_id: str = "", timeout_seconds: int = 10,
        max_output_chars: int = 16000, sandbox_factory=None,
    ):
        self._api_key = api_key
        self._template_id = template_id
        self._timeout = timeout_seconds
        self._max_output = max_output_chars
        self._sandbox_factory = sandbox_factory

    async def execute(self, code: str, source_data: dict[str, str]) -> CodeExecution:
        started = time.monotonic()
        code_hash = hashlib.sha256(code.encode("utf-8")).hexdigest()
        sandbox = None
        try:
            sandbox = await self._create_sandbox()
            prelude = (
                "from types import MappingProxyType\n"
                "SOURCE_DATA = MappingProxyType(" + repr(dict(source_data)) + ")\n"
            )
            run_code = sandbox.run_code
            if inspect.iscoroutinefunction(run_code):
                invocation = run_code(prelude + code)
            else:
                invocation = asyncio.to_thread(run_code, prelude + code)
            execution = await asyncio.wait_for(invocation, timeout=self._timeout)
            if inspect.isawaitable(execution):
                execution = await asyncio.wait_for(execution, timeout=self._timeout)
            output, error = self._normalize_execution(execution)
            execution_id = str(
                getattr(execution, "execution_id", "")
                or getattr(execution, "id", "")
                or hashlib.sha256(f"{code_hash}:{time.time_ns()}".encode()).hexdigest()[:24]
            )
            return CodeExecution(
                execution_id=execution_id,
                code_hash=code_hash,
                output=output[:self._max_output],
                error=error[:2000],
                elapsed_ms=int((time.monotonic() - started) * 1000),
            )
        finally:
            if sandbox is not None:
                await self._close_sandbox(sandbox)

    async def _create_sandbox(self):
        factory = self._sandbox_factory
        if factory is None:
            try:
                from e2b_code_interpreter import Sandbox
            except ImportError as exc:
                raise RuntimeError("e2b-code-interpreter is not installed") from exc
            factory = Sandbox.create
        kwargs = {
            "api_key": self._api_key,
            "timeout": self._timeout,
            "network": {"allow_internet_access": False},
        }
        if self._template_id:
            kwargs["template"] = self._template_id
        try:
            if inspect.iscoroutinefunction(factory):
                sandbox = await factory(**kwargs)
            else:
                sandbox = await asyncio.to_thread(factory, **kwargs)
            if inspect.isawaitable(sandbox):
                sandbox = await sandbox
        except (TypeError, ValueError) as exc:
            raise RuntimeError("E2B SDK cannot confirm network-disabled sandbox creation") from exc
        if sandbox is None:
            raise RuntimeError("E2B sandbox creation failed")
        return sandbox

    def _normalize_execution(self, execution) -> tuple[str, str]:
        lines: list[str] = []
        logs = getattr(execution, "logs", None)
        if logs is not None:
            lines.extend(str(item) for item in (getattr(logs, "stdout", None) or []))
            lines.extend(str(item) for item in (getattr(logs, "stderr", None) or []))
        for result in getattr(execution, "results", None) or []:
            value = getattr(result, "text", None) or getattr(result, "json", None)
            if value is not None:
                lines.append(json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else value)
        error_obj = getattr(execution, "error", None)
        error = ""
        if error_obj:
            error = ": ".join(filter(None, [
                str(getattr(error_obj, "name", "")),
                str(getattr(error_obj, "value", "")),
            ])) or str(error_obj)
        return "\n".join(lines).strip(), error

    async def _close_sandbox(self, sandbox) -> None:
        close = getattr(sandbox, "kill", None) or getattr(sandbox, "close", None)
        if close is None:
            return
        try:
            result = close()
            if inspect.isawaitable(result):
                await result
        except Exception:
            pass

"""Safe, pluggable tools and knowledge backends for Agentic RAG."""

from __future__ import annotations

import hashlib
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from backend.core.access_control import RetrievalSecurityContext
from backend.core.layered_cache import cache_key


class KnowledgeSearchInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=500)
    top_k: int = Field(default=5, ge=1, le=10)
    product_version: str | None = Field(default=None, max_length=100)
    document_version: int | None = Field(default=None, ge=1)


class WebSearchInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=500)
    max_results: int = Field(default=5, ge=1, le=5)
    topic: Literal["general", "news"] = "general"


class CodeInterpreterInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str = Field(min_length=1, max_length=12000)
    input_text: str = Field(default="", max_length=20000)
    source_chunk_ids: list[str] = Field(default_factory=list, max_length=10)


@dataclass(frozen=True)
class ToolRuntimeContext:
    security_context: RetrievalSecurityContext
    kb_id: int
    retrieval_backend: str
    deadline: float
    allowed_tools: tuple[str, ...] = ()
    evidence_registry: dict[str, dict[str, Any]] = field(default_factory=dict)
    tool_counts: dict[str, int] = field(default_factory=dict)
    max_external_calls: int = 2
    original_question: str = ""

    def ensure_active(self) -> None:
        if time.monotonic() >= self.deadline:
            raise TimeoutError("agent tool deadline exceeded")
        if not self.security_context.can_access_kb(self.kb_id):
            raise PermissionError("knowledge base is outside caller authorization")


@dataclass
class ExternalReference:
    chunk_id: str
    content: str
    source: dict[str, Any]
    content_role: Literal["external_reference"] = "external_reference"
    trusted_instruction: Literal[False] = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ToolExecutionResult:
    documents: list[Any] = field(default_factory=list)
    references: list[ExternalReference] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    evidence: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    risk_level: Literal["read", "network", "code", "side_effect"]
    has_side_effects: bool
    enabled: bool
    permission: str
    input_model: type[BaseModel]
    disabled_reason: str = ""


class ToolAuthorizationPolicy:
    """Authorization is independent from model output and retrieved text."""

    def authorize(self, definition: ToolDefinition, context: ToolRuntimeContext) -> None:
        context.ensure_active()
        if not definition.enabled:
            raise PermissionError(definition.disabled_reason or f"tool {definition.name} is disabled")
        if definition.has_side_effects:
            raise PermissionError("side-effect tools are not authorized")
        if definition.description.startswith("Reserved "):
            raise PermissionError("only read-only knowledge tools are authorized in this release")
        if definition.name == "knowledge_base_search":
            if definition.permission != "kb:read":
                raise PermissionError("tool permission is not allowed")
            return
        if definition.name not in {"web_search", "code_interpreter"}:
            raise PermissionError("tool permission is not allowed")
        if definition.name not in context.allowed_tools:
            raise PermissionError(f"tool {definition.name} requires explicit request authorization")
        if context.tool_counts.get(definition.name, 0) >= context.max_external_calls:
            raise PermissionError(f"tool {definition.name} call budget exhausted")
        if definition.name == "web_search":
            realtime = any(marker in context.original_question.casefold() for marker in (
                "最新", "实时", "联网", "网页", "新闻", "today", "latest", "current", "web",
            ))
            if not realtime and context.tool_counts.get("knowledge_base_search", 0) < 1:
                raise PermissionError("web_search requires knowledge-base retrieval first")


class BaseAgentTool(ABC):
    definition: ToolDefinition

    @abstractmethod
    async def execute(self, arguments: BaseModel, context: ToolRuntimeContext) -> ToolExecutionResult:
        ...


class ToolRegistry:
    def __init__(self, authorization_policy: ToolAuthorizationPolicy | None = None):
        self._tools: dict[str, BaseAgentTool] = {}
        self._policy = authorization_policy or ToolAuthorizationPolicy()

    def register(self, tool: BaseAgentTool) -> None:
        if tool.definition.name in self._tools:
            raise ValueError(f"tool already registered: {tool.definition.name}")
        self._tools[tool.definition.name] = tool

    def definitions(self) -> list[ToolDefinition]:
        return [tool.definition for tool in self._tools.values()]

    def authorize(self, name: str, context: ToolRuntimeContext) -> ToolDefinition:
        tool = self._tools.get(name)
        if tool is None:
            raise ValueError(f"unknown tool: {name}")
        self._policy.authorize(tool.definition, context)
        return tool.definition

    async def execute(self, name: str, raw_arguments: dict[str, Any], context: ToolRuntimeContext) -> ToolExecutionResult:
        tool = self._tools.get(name)
        if tool is None:
            raise ValueError(f"unknown tool: {name}")
        self._policy.authorize(tool.definition, context)
        arguments = tool.definition.input_model.model_validate(raw_arguments)
        return await tool.execute(arguments, context)


class BaseKnowledgeBackend(ABC):
    backend_name: str

    @abstractmethod
    async def search(
        self,
        arguments: KnowledgeSearchInput,
        context: ToolRuntimeContext,
    ) -> ToolExecutionResult:
        ...


class KnowledgeBackendRegistry:
    def __init__(self):
        self._backends: dict[str, BaseKnowledgeBackend] = {}

    def register(self, backend: BaseKnowledgeBackend) -> None:
        if backend.backend_name in self._backends:
            raise ValueError(f"knowledge backend already registered: {backend.backend_name}")
        self._backends[backend.backend_name] = backend

    def get(self, name: str) -> BaseKnowledgeBackend:
        backend = self._backends.get(name)
        if backend is None:
            raise ValueError(f"unsupported knowledge backend: {name}")
        return backend

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._backends))


class RetrievalPipelineBackend(BaseKnowledgeBackend):
    backend_name = "retrieval-pipeline"

    def __init__(
        self, query_analyzer, advanced_retriever, reranker, pipeline_config,
        cache=None, pipeline_fingerprint: str = "default",
    ):
        self._analyzer = query_analyzer
        self._advanced = advanced_retriever
        self._reranker = reranker
        self._pipeline_config = pipeline_config
        self._cache = cache
        self._pipeline_fingerprint = pipeline_fingerprint

    async def search(self, arguments: KnowledgeSearchInput, context: ToolRuntimeContext) -> ToolExecutionResult:
        from backend.core.reranker import RerankInput, RerankResult

        context.ensure_active()
        started = time.monotonic()
        namespace = context.security_context.cache_scope
        key = cache_key(
            namespace, "agent-tool", self.backend_name,
            arguments.model_dump(), self._pipeline_fingerprint,
        )
        if self._cache is not None:
            cached = self._cache.get(key)
            if cached is not None:
                documents = [_cached_rerank_result(item) for item in cached]
                return ToolExecutionResult(
                    documents=documents,
                    references=[_external_reference(document) for document in documents],
                    metrics={"result_count": len(documents), "elapsed_ms": 0, "cache_hit": True},
                )
        analysis = await self._analyzer.analyze(
            arguments.query, context.kb_id, "",
            cache_namespace=context.security_context.cache_scope,
        )
        if arguments.product_version:
            analysis.product_versions = [arguments.product_version]
        if arguments.document_version is not None:
            analysis.document_version = arguments.document_version

        faq = self._advanced.match_faq(context.security_context, context.kb_id, analysis.corrected_query)
        if faq is not None:
            documents = [
                RerankResult(item.chunk_id, item.content, item.metadata, 1.0, 1.0)
                for item in faq.evidence
            ]
        else:
            candidates = await self._advanced.retrieve(
                analysis,
                context.security_context,
                context.kb_id,
                top_k=max(arguments.top_k, self._pipeline_config.retrieval.initial_top_k),
            )
            inputs = [RerankInput.from_retrieval_result(item) for item in candidates]
            documents = await self._reranker.rerank(arguments.query, inputs, top_k=arguments.top_k)
            documents = await self._advanced.expand_neighbors(
                documents,
                context.security_context,
                context.kb_id,
                self._pipeline_config.retrieval.neighbor_window,
            )

        references = [_external_reference(document) for document in documents]
        elapsed_ms = int((time.monotonic() - started) * 1000)
        if self._cache is not None:
            self._cache.set(
                key, [_rerank_result_payload(document) for document in documents], namespace,
                ttl_seconds=900,
            )
        return ToolExecutionResult(
            documents=documents,
            references=references,
            metrics={
                "result_count": len(documents),
                "elapsed_ms": elapsed_ms,
                "intent": analysis.intent,
            },
        )


class KnowledgeBaseSearchTool(BaseAgentTool):
    def __init__(self, backends: KnowledgeBackendRegistry):
        self._backends = backends
        self.definition = ToolDefinition(
            name="knowledge_base_search",
            description="Search the caller-authorized current knowledge base for factual evidence.",
            risk_level="read",
            has_side_effects=False,
            enabled=True,
            permission="kb:read",
            input_model=KnowledgeSearchInput,
        )

    async def execute(self, arguments: KnowledgeSearchInput, context: ToolRuntimeContext) -> ToolExecutionResult:
        return await self._backends.get(context.retrieval_backend).search(arguments, context)


class WebSearchTool(BaseAgentTool):
    def __init__(self, client, cache=None, enabled: bool = False, max_results: int = 5):
        self._client = client
        self._cache = cache
        self._max_results = max_results
        available = bool(client)
        self.definition = ToolDefinition(
            name="web_search",
            description="Search the public web for current external evidence.",
            risk_level="network",
            has_side_effects=False,
            enabled=enabled and available,
            permission="web_search:use",
            input_model=WebSearchInput,
            disabled_reason=("Tavily API key is not configured" if enabled and not available else
                             "web_search is disabled" if not enabled else ""),
        )

    async def execute(self, arguments: WebSearchInput, context: ToolRuntimeContext) -> ToolExecutionResult:
        from backend.core.reranker import RerankResult

        context.ensure_active()
        max_results = min(arguments.max_results, self._max_results)
        namespace = context.security_context.cache_scope
        key = cache_key(namespace, "agent-tool", "tavily", arguments.query, arguments.topic, max_results)
        rows = self._cache.get(key) if self._cache is not None else None
        cache_hit = rows is not None
        if rows is None:
            rows = await self._client.search(arguments.query, max_results, arguments.topic)
            if self._cache is not None:
                self._cache.set(key, rows, namespace, ttl_seconds=60 if arguments.topic == "news" else 300)
        documents = []
        evidence = {}
        for row in rows:
            chunk_id = "web:" + hashlib.sha256(
                f"{row['url']}:{row['content_hash']}".encode("utf-8")
            ).hexdigest()[:24]
            metadata = {
                "source_type": "web", "filename": row["title"], "title": row["title"],
                "url": row["url"], "retrieved_at": row["retrieved_at"],
                "content_hash": row["content_hash"], "retrieval_score": row["score"],
                "start_char": 0,
            }
            document = RerankResult(chunk_id, row["content"], metadata, row["score"], row["score"])
            documents.append(document)
            evidence[chunk_id] = {"source_type": "web", "content": row["content"], **metadata}
        return ToolExecutionResult(
            documents=documents,
            references=[_external_reference(document) for document in documents],
            metrics={"result_count": len(documents), "cache_hit": cache_hit},
            evidence=evidence,
        )


class CodeInterpreterTool(BaseAgentTool):
    def __init__(self, sandbox, enabled: bool = False, max_code_chars: int = 12000, max_input_chars: int = 20000):
        self._sandbox = sandbox
        self._max_code_chars = max_code_chars
        self._max_input_chars = max_input_chars
        available = bool(sandbox)
        self.definition = ToolDefinition(
            name="code_interpreter",
            description="Execute one-shot Python calculations in a network-disabled remote sandbox.",
            risk_level="code",
            has_side_effects=False,
            enabled=enabled and available,
            permission="code_interpreter:use",
            input_model=CodeInterpreterInput,
            disabled_reason=("E2B API key is not configured" if enabled and not available else
                             "code_interpreter is disabled" if not enabled else ""),
        )

    async def execute(self, arguments: CodeInterpreterInput, context: ToolRuntimeContext) -> ToolExecutionResult:
        from backend.core.reranker import RerankResult

        if len(arguments.code) > self._max_code_chars or len(arguments.input_text) > self._max_input_chars:
            raise ValueError("code interpreter input exceeds configured limits")
        source_data: dict[str, str] = {}
        derived_from: list[str] = []
        total_input_chars = len(arguments.input_text)
        for chunk_id in arguments.source_chunk_ids:
            evidence = context.evidence_registry.get(chunk_id)
            if evidence is None:
                raise PermissionError(f"source chunk is not present in authorized observations: {chunk_id}")
            content = str(evidence.get("content", ""))
            total_input_chars += len(content)
            if total_input_chars > self._max_input_chars:
                raise ValueError("code interpreter source data exceeds configured input limit")
            source_data[chunk_id] = content
            derived_from.append(chunk_id)
        if arguments.input_text:
            source_data["user_input"] = arguments.input_text
        execution = await self._sandbox.execute(arguments.code, source_data)
        raw_content = execution.output or execution.error
        content = raw_content[:4000]
        if len(raw_content) > len(content):
            content += "\n[output summary truncated]"
        if not content:
            content = "Code execution completed without textual output."
        chunk_id = f"code:{execution.execution_id}"
        metadata = {
            "source_type": "code", "filename": "Python execution",
            "execution_id": execution.execution_id, "code_hash": execution.code_hash,
            "derived_from": derived_from, "execution_error": execution.error,
            "start_char": 0, "retrieval_score": 1.0,
        }
        document = RerankResult(chunk_id, content, metadata, 1.0, 1.0)
        evidence = {chunk_id: {"source_type": "code", "content": content, **metadata}}
        return ToolExecutionResult(
            documents=[document], references=[_external_reference(document)],
            metrics={
                "result_count": 1, "execution_id": execution.execution_id,
                "code_hash": execution.code_hash, "elapsed_ms": execution.elapsed_ms,
                "output_chars": len(execution.output), "has_error": bool(execution.error),
                "summary_chars": len(content),
            },
            evidence=evidence,
        )


class DisabledTool(BaseAgentTool):
    class DisabledInput(BaseModel):
        model_config = ConfigDict(extra="forbid")
        query: str = Field(default="", max_length=500)

    def __init__(self, name: str, risk_level: Literal["network", "code"], enabled: bool, reason: str):
        self.definition = ToolDefinition(
            name=name,
            description=f"Reserved {name} extension point.",
            risk_level=risk_level,
            has_side_effects=False,
            enabled=enabled,
            permission=f"{name}:use",
            input_model=self.DisabledInput,
            disabled_reason=reason,
        )

    async def execute(self, arguments: BaseModel, context: ToolRuntimeContext) -> ToolExecutionResult:
        raise PermissionError(self.definition.disabled_reason or f"tool {self.definition.name} is unavailable")


def _external_reference(document: Any) -> ExternalReference:
    metadata = dict(getattr(document, "metadata", {}) or {})
    return ExternalReference(
        chunk_id=str(getattr(document, "chunk_id", "")),
        content=str(getattr(document, "content", "") or getattr(document, "text", "")),
        source={
            "document_id": metadata.get("source_doc_id"),
            "document_version": metadata.get("document_version"),
            "chunk_id": getattr(document, "chunk_id", ""),
            "filename": metadata.get("filename", ""),
            "page": metadata.get("page"),
            "section": metadata.get("section_title"),
            "content_hash": metadata.get("content_hash", ""),
            "retrieval_score": metadata.get("retrieval_score", getattr(document, "original_score", 0.0)),
            "rerank_score": getattr(document, "score", 0.0),
            "source_type": metadata.get("source_type", "kb"),
            "url": metadata.get("url"),
            "execution_id": metadata.get("execution_id"),
        },
    )


def _rerank_result_payload(document: Any) -> dict[str, Any]:
    return {
        "chunk_id": document.chunk_id,
        "content": document.content,
        "metadata": document.metadata,
        "score": float(document.score),
        "original_score": float(document.original_score),
    }


def _cached_rerank_result(payload: dict[str, Any]):
    from backend.core.reranker import RerankResult
    return RerankResult(**payload)

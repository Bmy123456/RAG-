"""Composable runtime for document and query RAG modules."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from backend.core.layered_cache import LayeredCache


@dataclass
class ModularRAGComponents:
    """The runtime seam: every field can be replaced independently."""

    parser: Any | None = None
    chunker: Any | None = None
    embedder: Any | None = None
    rewriter: Any | None = None
    retriever: Any | None = None
    reranker: Any | None = None
    generator: Any | None = None
    conversation_manager: Any | None = None
    cache: LayeredCache | None = None
    extras: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        missing = [
            name for name in ("retriever", "reranker", "generator", "conversation_manager")
            if getattr(self, name) is None
        ]
        if missing:
            raise ValueError(f"missing required Modular RAG components: {', '.join(missing)}")

    def as_dict(self) -> dict[str, Any]:
        self.validate()
        components = {
            name: value for name, value in {
                "parser": self.parser,
                "chunker": self.chunker,
                "embedder": self.embedder,
                "rewriter": self.rewriter,
                "retriever": self.retriever,
                "reranker": self.reranker,
                "generator": self.generator,
                "conversation_manager": self.conversation_manager,
                "cache": self.cache,
            }.items() if value is not None
        }
        components.update(self.extras)
        return components


class ModularRAGAssembler:
    """Assemble a graph from independently supplied module instances."""

    def __init__(self, components: ModularRAGComponents, pipeline_config=None):
        self.components = components
        self.pipeline_config = pipeline_config

    def build(self):
        from backend.core.rag_graph import build_rag_graph

        return build_rag_graph(self.components.as_dict(), pipeline_config=self.pipeline_config)


class ConversationQueryRewriter:
    """Expose the configured conversation rewriter as a replaceable module."""

    strategy_name = "conversation-manager"

    def __init__(self, conversation_manager):
        self._conversation_manager = conversation_manager

    async def rewrite(self, query: str, history: list[dict] | None = None) -> tuple[str, bool]:
        rewriter = getattr(self._conversation_manager, "_rewriter", None)
        if rewriter is None:
            return query, False
        from backend.core.conversation import Message

        messages = [
            Message(role=item.get("role", "user"), content=item.get("content", ""))
            for item in (history or [])
        ]
        return await rewriter.rewrite_if_needed(
            query,
            messages,
            detect=getattr(self._conversation_manager, "_rewrite_detect", True),
        )

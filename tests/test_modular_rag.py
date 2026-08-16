from __future__ import annotations

from backend.core.layered_cache import LayeredCache, cache_key
from backend.core.modular_rag import ModularRAGComponents
from backend.core.strategy_registry import list_chunkers, list_embedders, list_parsers


def test_layered_cache_uses_l1_and_l2_and_invalidates_namespace(tmp_path):
    config = {"backend": "both", "db_path": str(tmp_path / "cache.db"), "ttl_seconds": 60}
    first = LayeredCache(config)
    key = cache_key("kb:7", "answer", "question")
    first.set(key, {"answer": "cached"}, "kb:7")
    assert first.get(key) == {"answer": "cached"}

    second = LayeredCache(config)
    assert second.get(key) == {"answer": "cached"}
    assert second.stats.l2_hits == 1
    assert second.invalidate_namespace("kb:7") >= 1
    assert second.get(key) is None
    first.close()
    second.close()


def test_modular_registries_expose_parser_chunker_and_embedder():
    assert "default" in list_parsers()
    assert "default" in list_embedders()
    assert list_chunkers()


def test_modular_components_require_query_runtime_modules():
    components = ModularRAGComponents(
        retriever=object(), reranker=object(), generator=object(), conversation_manager=object()
    )
    components.validate()
    assert components.as_dict()["retriever"] is not None

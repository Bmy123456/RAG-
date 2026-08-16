import asyncio

import pytest

from evaluation.failures import classify_failures
from evaluation.models import GoldenCase
from evaluation.runners.adapters import AgentFixtureAdapter, AgenticGraphAdapter, StandardGraphAdapter


def _case(**overrides):
    value = GoldenCase(
        id="case-1", dataset_version="test", split="golden",
        category="troubleshooting", subcategory="CrashLoopBackOff",
        difficulty="medium", question="Why is the Pod restarting?", context={},
        expected_answer="Check logs.", reference_answer="Check logs.",
        expected_keywords=["logs"], forbidden_claims=[], gold_doc_ids=["doc-1"],
        gold_chunk_ids=["chunk-1"], expected_sources=["docs"], answerable=True,
        expected_behavior="answer", confidence_expected="high",
        source_refs=[{"quote": "Check logs."}], review={"status": "approved"},
    )
    return GoldenCase(**(value.__dict__ | overrides))


class FakeGraph:
    def __init__(self, output):
        self.output = output
        self.state = None

    async def ainvoke(self, state):
        self.state = state
        return self.output


def test_standard_graph_adapter_requires_security_state():
    adapter = StandardGraphAdapter(FakeGraph({}), lambda _case: {"kb_id": 1})
    with pytest.raises(ValueError, match="security fields"):
        adapter.run_case(_case())


def test_standard_graph_adapter_maps_production_state():
    graph = FakeGraph({
        "search_query": "pod previous logs",
        "retrieved_docs": [{"chunk_id": "chunk-1", "content": "Check logs."}],
        "reranked_docs": [{"chunk_id": "chunk-1", "content": "Check logs."}],
        "answer": "Check logs.", "citations": [], "token_usage": {"total": 10},
    })
    adapter = StandardGraphAdapter(graph, lambda _case: {"kb_id": 1, "user_id": 2, "security_context": object()})
    result = adapter.run_case(_case())
    assert result.rewritten_query == "pod previous logs"
    assert result.retrieved_chunks[0]["chunk_id"] == "chunk-1"
    assert graph.state["rag_mode"] == "standard"


def test_agent_fixture_deduplicates_calls_and_keeps_best_chunk():
    fixture = {
        "case-1": {
            "rounds": [
                {"tool": "knowledge_base_search", "arguments": {"query": "pod"}, "documents": [{"chunk_id": "chunk-1", "content": "old", "score": 0.4}]},
                {"tool": "knowledge_base_search", "arguments": {"query": "pod"}, "documents": [{"chunk_id": "chunk-2", "content": "duplicate", "score": 1.0}]},
                {"tool": "knowledge_base_search", "arguments": {"query": "pod logs"}, "documents": [{"chunk_id": "chunk-1", "content": "best", "score": 0.9}]},
            ],
            "final": {"answer": "Check logs."},
        }
    }
    result = AgentFixtureAdapter(fixture).run_case(_case())
    assert len(result.retrieved_chunks) == 1
    assert result.retrieved_chunks[0]["content"] == "best"
    assert result.trace["agent_trace"][1]["status"] == "duplicate_skipped"
    assert result.trace["agent_metrics"]["tool_calls"] == 2


def test_failure_taxonomy_detects_missing_retrieval_and_wrong_high_confidence():
    failures = classify_failures(_case(), {
        "retrieved_chunks": [], "reranked_chunks": [], "context": [], "answer": "guess",
        "citations": [], "metrics": {"recall@5": 0.0, "context_noise_ratio": 1.0, "behavior_match": True, "answer_correct_deterministic": False, "citation_validity": 1.0},
        "confidence": {"level": "high", "decision": "answer"},
    })
    assert "RETRIEVAL_FAILURE" in failures
    assert "CONTEXT_MISSING" in failures
    assert "CONFIDENCE_GATE_ERROR" in failures


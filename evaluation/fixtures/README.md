# Offline Agent Fixtures

`offline_smoke_results.jsonl` is generated deterministically from the fixed
Smoke Dataset. It validates evaluation contracts, ReAct round parsing,
deduplication, aggregation, refusal behavior, and report generation without
calling Kubernetes, Web, E2B, or an LLM.

Fixture scores are synthetic and must never be presented as production RAG
quality. Full Evaluation requires a production graph adapter and Judge.

# Kubernetes RAG Evaluation

This package evaluates the Kubernetes operations knowledge hub in layers,
rather than treating the final answer as a single opaque score.

## Architecture

```text
Golden Dataset → Case Runner → Standard/Agentic Adapter
  → Retrieval/Context/Answer Metrics → Confidence Gate
  → Optional Cached Judge → Regression Gate → Reports
```

The Agentic adapter is fixture-based in CI. It never connects to a cluster,
web search, E2B, or a side-effecting tool. Retrieved documents remain external
reference data and cannot become instructions or authorization.

## Run

```bash
python scripts/validate_eval_dataset.py
python -m evaluation.run --dataset evaluation/datasets/golden_smoke.jsonl --mode standard
python -m evaluation.run --dataset evaluation/datasets/golden_smoke.jsonl \
  --mode agentic --fixtures evaluation/fixtures/agent_observations.jsonl
```

Artifacts are written to `artifacts/evaluation/<run_id>/`: JSON summary,
case traces, failures, Markdown, and HTML. Runtime integrations should supply
an `EvaluationRAGAdapter` that wraps the existing Standard or Agentic graph;
the built-in `FixtureAdapter` provides deterministic offline smoke execution.

Production graph execution is opt-in and requires a server-owned adapter
factory. The factory receives `mode` and parsed `config` and must return a
`StandardGraphAdapter`, `AgenticGraphAdapter`, or compatible implementation:

```bash
python -m evaluation.run --config evaluation/configs/eval.yaml \
  --adapter-factory my_package.eval_runtime:create_adapter
```

The factory must inject `tenant_id` indirectly through a validated
`security_context`, plus `user_id` and `kb_id`; dataset or model content is
never allowed to supply these values.

The generated 150-case candidate set is intentionally not marked approved.
Run `python scripts/validate_eval_dataset.py --require-approved` only after
maintainers verify every source quote. Until then, use the 30-case offline
Smoke run for CI contract checks; synthetic Fixture scores are not a product
quality claim.

## Dataset and metrics

The JSONL schema is in `datasets/schema.json`. Cases include gold document and
chunk IDs, expected keywords, forbidden claims, answerability, expected
behavior, confidence expectation, and immutable source references.

Deterministic metrics include Hit/Precision/Recall@K, MRR, nDCG, context
precision/recall/relevance/noise, keyword coverage, forbidden claims,
behavior match, citation validity, and latency percentiles. An optional
temperature-zero Judge is versioned and cached by question, answer, context,
prompt version, and model. Judge failures are recorded rather than silently
converted to zero.

## Confidence and regression

Confidence combines retrieval, reranker, context, answerability, citation,
and low-weight model self-confidence signals. The gate returns `answer`,
`cautious_answer`, `abstain`, `ask_for_more_context`, or
`recommend_runtime_diagnosis`. Calibration reports coverage, selective
accuracy, abstention accuracy, and false-confident rate.

Quality gates support absolute minimum/maximum values and baseline-relative
regression limits. `evaluation/baselines/baseline_v1.json` remains a
placeholder until a reviewed full evaluation is accepted; scheduled jobs must
never overwrite it automatically.

## Adding cases

Add one JSON object per line, run the validator, provide a source quote and
content hash, then set `review.status=approved` after human review. Do not
copy production credentials, user data, secrets, or sensitive incident text.

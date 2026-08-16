# Golden Dataset

`golden_v1.jsonl` is a fixed, reviewable evaluation set. It is intentionally
not used as training, prompt examples, embedding input, or production data.

Generate a migration from the legacy set with:

```bash
python scripts/build_eval_dataset.py
python scripts/validate_eval_dataset.py evaluation/datasets/golden_v1.jsonl
python -m evaluation.datasets.stats evaluation/datasets/golden_v1.jsonl
```

The migration starts with the existing 50 cases and marks them
`needs_review`. Cases must be reviewed and expanded to the target 100–200
cases before enabling the full quality gate. Every case needs a stable source
reference, expected behavior, and an explicit answerability decision.

The repository includes 150 deterministic candidate cases with the target
30/45/25/20/20/10 category distribution. They deliberately remain
`needs_review`: Full Evaluation uses `--require-approved`, so candidate text
cannot silently become a quality gate before a maintainer verifies the exact
source quote and expected answer.

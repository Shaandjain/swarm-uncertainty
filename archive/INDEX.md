# Archived runs

Written by `scripts/archive.py`; restore with `uv run python scripts/archive.py restore`.
Audits, reviews and replays are the extra files listed for each run.

| run | agent | tasks | condition | episodes | pass rate | cost | audits, reviews, replays |
|---|---|---|---|---|---|---|---|
| airline/s3-n10-airline | claude-haiku-5-5 | airline/train | N=10 | 60 | 0.883 | $3.39 | none |
| inepisode/r0-mini | gpt-4.1-mini-2025-04-14 | retail/train | N=1 | 288 | 0.608 | $8.65 | none |
| inepisode/r1-mini-same | gpt-4.1-mini-2025-04-14 | retail/train | N=1 | 288 | 0.635 | $10.30 | none |
| inepisode/r1-mini-sonnet | gpt-4.1-mini-2025-04-14 | retail/train | N=1 | 216 | 0.667 | $12.47 | none |
| inepisode/r2-mini-sonnet-handoff | gpt-4.1-mini-2025-04-14 | retail/train | N=1 | 58 | 0.707 | $4.58 | none |
| mini/s3-n10-mini | gpt-4.1-mini-2025-04-14 | retail/train | N=10 | 144 | 0.674 | $10.87 | audit-claude-sonnet-5-5.jsonl, audit-gpt-4.1-2025-04-14.jsonl, handoff-claude-sonnet-5-5.jsonl, intervene-control.jsonl, intervene-feedback-claude-sonnet-5-5.jsonl, intervene-feedback-gpt-4.1-mini-2025-04-14.jsonl, intervene-verify.jsonl, review-claude-sonnet-5-5.jsonl, review-gpt-4.1-2025-04-14.jsonl, review-gpt-4.1-mini-2025-04-14.jsonl |
| target/s3-target | claude-haiku-5-5 | retail/train | N=10 | 166 | 0.873 | $15.11 | audit-claude-sonnet-5-5.jsonl, intervene-control.jsonl, intervene-feedback-claude-haiku-5-5.jsonl, intervene-verify.jsonl, review-claude-haiku-5-5.jsonl, review-claude-sonnet-5-5.jsonl |
| target/s4-target | claude-haiku-5-5 | retail/train | N=10, ask at the plan | 160 | 0.900 | $15.02 | audit-claude-sonnet-5-5.jsonl |
| test/s3-n10-test | claude-haiku-5-5 | retail/test | N=10 | 78 | 0.936 | $5.79 | audit-claude-sonnet-5-5.jsonl, audit-gpt-4.1-2025-04-14.jsonl, intervene-control.jsonl, intervene-feedback-claude-haiku-5-5.jsonl, intervene-verify.jsonl, review-claude-haiku-5-5.jsonl, review-claude-sonnet-5-5.jsonl |
| train/s0 | claude-haiku-5-5 | retail/train | N=1 | 144 | 0.854 | $3.47 | none |
| train/s3-n10 | claude-haiku-5-5 | retail/train | N=10 | 144 | 0.896 | $12.06 | audit-claude-sonnet-5-5.jsonl, audit-gpt-4.1-2025-04-14.jsonl, intervene-control.jsonl, intervene-feedback-claude-haiku-5-5.jsonl, intervene-verify.jsonl, review-claude-haiku-5-5.jsonl, review-claude-sonnet-5-5.jsonl |

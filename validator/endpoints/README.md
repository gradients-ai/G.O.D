# Validator endpoints

FastAPI route modules of the validator service.

## Contents

| Path | Purpose |
| --- | --- |
| `auditing.py` | Audit endpoints: recent tasks, task details, latest scores and duplicate reviews. |
| `cascade.py` | `GET /v1/cascade/questions?stage=if\|maths\|code`: a Cascade stage's public training questions, the same every week (never its test file, pool or gate splits). `GET /v1/cascade/pool-seeds?tournament_id=`: each stage pool's seed and draw inputs, only once the tournament is completed (404 before). `GET /v1/cascade/stage-files?tournament_id=&stage=&file=manifest\|train\|test\|pool_audit`: one whole file of the stage set the tournament drew from, only once it is completed and only for the pinned version (404 otherwise); never miners' answers. |
| `grpo.py` | GRPO reward function endpoints. |
| `health.py` | Health checks. |
| `nodes.py` | Node registration endpoint. |
| `performance.py` | Latest tournament weights, weight projections and the last boss round. |
| `tasks.py` | Task creation, task details and dataset validation. |
| `tournament_analytics.py` | Tournament details (with the `cascade` block of a Cascade tournament), history, next start dates, active tournaments and GPU requirements. |
| `tournament_orchestrator.py` | Trainer registration and training stats. |
| `transfer_balances.py` | Coldkey balance and tournament fee endpoints. |

## See also

- [Results](../../docs/miner.md#results): the public endpoints a miner reads.
- [Cascade API](../../docs/miner_cascade.md#api): the Cascade questions and results endpoints.

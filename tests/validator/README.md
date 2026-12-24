# Validator tests

Tests for the validator package, one directory per tested validator subpackage.

## Contents

| Path | Purpose |
| --- | --- |
| `db/` | SQL helpers: continuous task state, placements, compression tasks, the per-SKU reference cache, calibration rows. |
| `evaluation/` | Evaluators, the compression scorer, remote backends and deployment reconciliation. |
| `infrastructure/` | The S3-compatible storage client and the challenger code review's handling of unresolved flags. |
| `lifecycle/` | Evaluation error handling, compression reference checks at finalisation and deployment cleanup. |
| `nodes/` | Node refresh. |
| `scoring/` | Task and tournament scoring. |
<<<<<<< HEAD
| `side_tournament/` | Affine answers side tournament rounds and the code review before round 1: per-miner answers url, starting models, round test sets, no model prep, full weights at evaluation. |
=======
| `side_tournament/` | Affine answers side tournament rounds: per-miner answers url, starting models, round test sets, no model prep, full weights at evaluation; round and sharded final evals keyed by question id, and the public aggregates. |
>>>>>>> 401bea70 (Add side tournament round evals, sharded final eval and public aggregates)
| `tasks/` | Task preparation: dataset splits, the calibration carve, compression eval sets and training hours. |
| `tournament/` | Tournament rounds, boss rounds, the crown and weights. |

## See also

- [Testing and linting](../../docs/developer.md#testing-and-linting): test and lint commands.

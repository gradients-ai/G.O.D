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
| `side_tournament/` | Affine answers side tournament: the driver (stage state machine, off unless SIDE_TOURNAMENT_ENABLED), pool draw, cleaning, smuggling scan, copy check, enrolment and reveal, the code review before round 1, rounds (per-miner answers url, starting models, round test sets, no model prep, full weights), round and sharded final evals keyed by question id, advancement and the public aggregates, the boss, final, verdict and its 8xH100 tier. |
| `tasks/` | Task preparation: dataset splits, the calibration carve, compression eval sets and training hours. |
| `tournament/` | Tournament rounds, boss rounds, the crown and weights. |

## See also

- [Testing and linting](../../docs/developer.md#testing-and-linting): test and lint commands.

# Validator database

Postgres access for the validator: the connection pool, the schema migrations, the table and column names, and the SQL modules.

## Contents

| Path | Purpose |
| --- | --- |
| `constants.py` | Table and column names used by every SQL module. |
| `database.py` | Postgres connection and pool wrapper. Reads `DATABASE_URL`, or the `POSTGRES_*` values. |
| `migrations/` | dbmate migration files. See [migrations/README.md](migrations/README.md). |
| `sql/` | Query modules grouped by domain. See [sql/README.md](sql/README.md). |

## Tables that matter

| Table | Holds |
| --- | --- |
| `tasks` | One row per task, with the fields shared by all task types. |
| `instruct_text_tasks`, `chat_tasks`, `dpo_tasks`, `grpo_tasks`, `image_tasks`, `quant_tasks` | The fields of one task type, keyed by task id. |
| `task_nodes` | One row per (task, miner): scores, losses and, for compression tasks, the artifact and decoder measurements. |
| `submissions` | The repository each miner submitted for a task. |
| `evaluations` | The evaluation jobs and their state. |
| `tournaments`, `tournament_rounds`, `tournament_participants`, `tournament_tasks` | Tournament state. |
| `tournament_task_hotkey_trainings` | One row per (task, miner) training run. |
| `tournament_seed_tasks` | The tasks a boss trains ahead of the round that uses them. |
| `tournament_images` | The trainer image of each participant's code and Dockerfile variant, per tournament (or prebuild) scope, its build state, and the scope it was reused from. |
| `quant_tournament_sources`, `quant_task_sources` | Which text tournament and text task each compression tournament and task takes its model from. |
| `quant_sku_references` | The uncompressed reference loss per task, hotkey and evaluation GPU type. |
| `continuous_sft_state`, `continuous_sft_task_chunks` | The position of each continuous-SFT lineage and the position each task was created with. |
| `affine_grpo_task_builds` | The Affine build each Affine GRPO task was created from, and whether it was stale. |
| `side_submissions`, `side_submission_answers`, `side_pool`, `side_eval_sets`, `side_eval_shards`, `side_evals`, `side_benchmarks`, `side_lium_rentals` | The Cascade tournament: each entry (repo, review, copy check), each entry's answers per stage as read from its repo at its commit (sha256 of the files, drop counts, row scores, stage review; `answers_url`, `side_submissions.answers_sha256` and `side_submissions.answers_url` are no longer written), the drawn question pool per stage, the question ids of each eval shard (rounds, top-ups and gate sets), each shard job's GPU reservation, deployment and result, per-round evals (per-question vectors with their ids and fingerprints), benchmark runs and each Lium rental (price and time at rent, last progress, alerts, failed nodes). |
| `side_round_results` | Per side tournament round: the start model, the winner or carried forward, the gates and each player's head-to-head against the boss. |
| `side_final_candidates`, `side_final_verdicts`, `side_payouts` | The side tournament final: the finalist's model, its regression checks and crown (or stored benchmark scores), the verdict and champion, and the 1st and 2nd payout rows. |
| `tournament_boss_rank_comparisons` | The rank comparison between the boss and each paid contender, written when a text or compression tournament completes with the boss keeping the crown. |
| `tournament_boss_head_to_heads` | The head-to-heads against the boss of the miners in 2nd and 3rd place, one row per task, written when a tournament that plays the round plan completes. Each win adds a bonus to that place's share. `is_affine_task` marks a row whose task is an Affine task and `affine_top_scorer` the row of the miner with the best score on it, which earns the Affine task prize on a win; the top scorer outside 2nd and 3rd has a row of its own (`final_position` NULL outside the top three). |
| `trainers_gpus` | The GPUs each trainer reports. |
| `transfers`, `coldkey_balances`, `balance_events` | Entry-fee transfers and balances. |

<details>
<summary>Compression columns</summary>

- `tournament_participants.decoder_object_name`, `decoder_xz_bytes`, `decoder_sha256`: the snapshot of an entrant's `decoder/` at the pinned commit. NULL for entrants without a decoder.
- `task_nodes.artifact_bytes`, `decoder_bytes`, `decoder_sha256`, `quant_failure`, `decoder_build_warning`, `decode_artifact_files`, `decoded_files`: the decode outcome of a freeform entry, written by `set_quant_decode_result`.
- `task_nodes.eval_gpu`: the GPU a compression entry was scored on, as JSON (`QuantEvalGpu`). NULL for other task types.
- `quant_tasks.upstream_task_id`: the text task whose model the compression task compresses.

</details>

<details>
<summary>Seed task rows</summary>

- Primary key `(tournament_id, role, attempt)`. A replacement is a row with the next `attempt`.
- `status` is one of `training`, `trained`, `ready`, `replaced`, `failed`.
- `boss_repo` and `boss_commit` pin the code the seed was trained with.
- `attached_round_id` is written once, when a round attaches the seed.
- Model: `TournamentSeedTask` in `validator/tournament/models.py`. SQL: `sql/tournament_seeds.py`.

</details>

## See also

- Tournament rules and flows: [validator/tournament/README.md](../tournament/README.md).
- Scoring: [validator/scoring/README.md](../scoring/README.md).

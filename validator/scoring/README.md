# Validator scoring

Task scoring, tournament weights and metagraph weight setting. For developers changing how results become scores and scores become emissions.

The compression tournament is `quant` in code. Miner-facing scoring rules are in the miner guides. This file covers the internals.

## Contents

| Path | Purpose |
| --- | --- |
| `constants.py` | Scoring and emission constants. |
| `emission_balance.py` | The emission split over the tournaments: the Cascade split and the fixed split with their switches, and the participation-driven split paid until then. |
| `models.py` | Scoring models for task and tournament results. |
| `organic.py` | Database-free evaluation of a single organic training result. |
| `quant_ranking.py` | Compression rank keys, the normalised loss and the freeform effective-size penalty. |
| `scorecard.py` | The public scorecard of a freeform result. |
| `tasks.py` | Miner result scoring and task result processing. |
| `tournaments.py` | The share of each paid place and pairwise point helpers. |
| `weights.py` | Weight setting: per-tournament pools, paid nodes, burn, audit data. |
| `__init__.py` | Package marker. |

## Tournament emission split

Three splits exist, and `get_emission_base_weights` in `emission_balance.py` returns the one that is paid. The numbers and the split over paid places are in [Payouts](../../docs/miner.md#payouts). Who holds the paid places is in [Crown, early stop and placements](../tournament/README.md#crown-early-stop-and-placements).

**The Cascade split** (`cascade_split`). Each pool is a constant and the rest is burned: `get_tournament_burn_details` returns it as `burn_weight`, which is set on the burn node with the undistributed weight. Participation moves nothing and the contender counts are not read.

| Constant | Value | Meaning |
| --- | --- | --- |
| `EMISSION_TEXT_SHARE` | 0.325 | Text's pool. |
| `EMISSION_QUANT_SHARE` | 0.25 | Compression's pool. |
| `EMISSION_IMAGE_SHARE` | 0.0 | Image's pool; image tournaments are paused. |
| `EMISSION_CASCADE_SHARE` | 0.225 | The Cascade pool. |
| `EMISSION_BURN_SHARE` | 0.20 | One minus the four pools. |
| `EMISSION_CASCADE_SPLIT_EFFECTIVE_FROM` | 2027-01-18 00:00 UTC | The creation time its switch is decided on. |

The Cascade pool pays the payout rows (`side_payouts`) of the latest completed Cascade tournament, read into the audit payload as `cascade_tournament_data` (`get_cascade_tournament_data` in `weights.py`). A row's amount is its share of miner emissions, so its fraction of the pool is the amount over `EMISSION_CASCADE_SHARE` (`get_cascade_tournament_weights_from_data` in `tournaments.py`): 95/5 between 1st and 2nd, plus 2nd's bonus per task won against the boss ([Payout](../../docs/miner_cascade.md#payout)). The whole pool is burned when no Cascade tournament has completed, when the latest one recorded no verdict, when it was created before `EMISSION_CASCADE_SPLIT_EFFECTIVE_FROM`, or when its rows are not a valid split. An unfilled place and an unregistered hotkey are burned like any other unpaid share.

**Its switch** (`cascade_split_active`) works as the fixed split's below, on `EMISSION_CASCADE_SPLIT_EFFECTIVE_FROM`: the Cascade split is paid once the latest completed text and compression tournaments were both created from it. Until then the fixed split is paid and the Cascade pays nothing.

**The fixed split** (`fixed_split`), paid until the Cascade split. As above, with no Cascade pool.

| Constant | Value | Meaning |
| --- | --- | --- |
| `PRE_CASCADE_EMISSION_TEXT_SHARE` | 0.375 | Text's pool. |
| `PRE_CASCADE_EMISSION_QUANT_SHARE` | 0.325 | Compression's pool. |
| `PRE_CASCADE_EMISSION_IMAGE_SHARE` | 0.0 | Image's pool. |
| `PRE_CASCADE_EMISSION_BURN_SHARE` | 0.30 | One minus the three pools. |
| `EMISSION_SPLIT_EFFECTIVE_FROM` | 2026-12-21 00:00 UTC | The creation time the switch and the place shares are decided on. |

**The switch** (`fixed_split_active`). The fixed split is paid once the latest completed text tournament and the latest completed compression tournament were both created at or after `EMISSION_SPLIT_EFFECTIVE_FROM`. With either one older, or missing, the participation-driven split below is paid for every tournament, image included, with `burn_weight` 0.0. Image never decides the switch. The switch reads the tournaments only, so the deploy time does not matter, and the weight setter's audit payload carries the resulting pools and `burn_weight`.

**The participation-driven split**, paid until the switch. Each tournament's pool is its base share: a minimum plus a part of the share that floats by participation.

How the floating share is computed:

1. For each of text, image and compression, take the contender counts of its last four completed tournaments with at least three contenders, the latest included. A contender is a challenger ranked above the boss in round 1 (`count_round_one_above_boss` in `tournament/round_results.py`). If that ranking cannot be computed, the miners that completed a round-1 task count instead. Counts are cached per tournament. Pending, active and cancelled tournaments are not counted.
2. Average the counts. A tournament with no usable history gets the average of the others.
3. Give each tournament a part of the floating share proportional to `(1 / contenders) ^ alpha`. The split is on raw counts: equal counts split it equally, and the minimums play no part.

A tournament with more contenders cedes floating share to one with fewer. Each base lies between its minimum and its minimum plus the whole floating share, and the three bases sum to 1.0.

The pool of a tournament is exactly its base share. Under every split the pools and `burn_weight` sum to 1.0, so nothing is renormalised. Every place of a tournament, the champion's included, is paid from its one pool.

Until the first compression tournament completes, its share follows the latest text tournament's placements (`get_latest_paying_tournament` in `weights.py`): the same hotkeys, the boss's places paid to text's defending champion, at compression's pool and place split.

| Constant | Value | Meaning |
| --- | --- | --- |
| `EMISSION_BALANCE_ROLLING_WINDOW` | 4 | Completed tournaments averaged, the latest included. |
| `EMISSION_MIN_ENTRANTS_FOR_BALANCE` | 3 | Tournaments with fewer contenders are ignored. |
| `EMISSION_CONTENDER_SCAN_LIMIT` | 12 | Completed tournaments looked at to fill the window. |
| `EMISSION_BALANCE_ALPHA` | 1.25 | Reaction strength. At 0 the floating share splits equally. |

**How a pool is split over its places** (`pool_split` and `place_share` in `tournaments.py`):

1. 2nd place is paid its base share plus a bonus for each task it won head-to-head against the boss, up to its maximum. Where 3rd place is paid, the same on its own numbers.
2. Under a rule with the Affine task prize (`PlaceShareRule.affine_task_prize`), a win on an Affine task earns no win bonus. The miner with the best score on that task (`affine_top_scorer`) is paid the prize when it won, whatever place it holds other than 1st, on top of any place share: 2nd's maximum does not apply to it (`PoolSplit.prizes`). A prize won by 1st changes nothing.
3. 1st place is paid the rest of the pool, so the shares sum to 1.0. The prizes together never take more than 1st has left after the other places; past that they are scaled down, so no share is negative.
4. A place whose share goes to the boss under the [per-contender rule](../tournament/README.md#per-contender-rule) takes its place share, bonus included, to the defending champion. The Affine task prize of the miner holding it is still paid to that miner, like every other prize.

The wins are read from the tournament's stored head-to-heads (`TournamentResultsWithWinners.boss_head_to_heads`, filled from `tournament_boss_head_to_heads`), so the split is computed from the audit data alone, with no database access. A stored win counts only for the miner that holds the place it was stored for. A prize follows its miner instead: it counts for that hotkey whatever place it holds now, except 1st, so a later placement edit moves it with the miner. A tournament with no stored head-to-heads, or with an entry in `_QUANT_PLACEMENT_OVERRIDES`, pays the base shares. Which head-to-heads are stored is in [Place bonuses](../tournament/README.md#place-bonuses).

With two paid places 2nd is paid the same way and 1st takes the rest. With one, it takes the whole pool. Miners tied on score in `tournament_scores_to_weights` share the base shares of the places they jointly occupy equally.

Which numbers a tournament is paid on is decided by its creation time alone (`place_share_rule`), and stays with it for as long as it is paid. The audit payload carries it as `TournamentResultsWithWinners.created_at`. A payload without it is paid the `LEGACY_` numbers.

Created at or after `EMISSION_SPLIT_EFFECTIVE_FROM` (`PLACE_SHARES`): 1st place is paid 0.95 with no bonus or prize and never less than 0.65 with one Affine task (2nd at its maximum and a prize). 3rd place is not paid as a place. The Affine task prize has no date in code: it is decided once, when the tournament completes, and stored with its head-to-heads ([Place bonuses](../tournament/README.md#place-bonuses)). Rows stored before the prize existed hold both flags (`is_affine_task`, `affine_top_scorer`) false, so a win on an Affine task in them is an ordinary win and pays as before.

| Constant | Value | Meaning |
| --- | --- | --- |
| `TOURNAMENT_PAID_RANKS` | 2 | Paid places per tournament. |
| `TOURNAMENT_SECOND_PLACE_BASE_SHARE` | 0.05 | 2nd place's share with no wins. |
| `TOURNAMENT_SECOND_PLACE_WIN_BONUS` | 0.05 | Added to 2nd place's share per win against the boss. |
| `TOURNAMENT_SECOND_PLACE_MAX_SHARE` | 0.25 | Most 2nd place is paid, reached at four wins. |
| `TOURNAMENT_AFFINE_TASK_PRIZE_SHARE` | 0.10 | The Affine task prize: paid to the top scorer of an Affine task that won it against the boss, on top of its place share and out of 1st place's share. |

Created before it (`LEGACY_PLACE_SHARES`): 1st place is paid 0.85 with no bonuses and never less than 0.475. There is no Affine task prize: a win on an Affine task is a win like any other.

| Constant | Value | Meaning |
| --- | --- | --- |
| `LEGACY_TOURNAMENT_PAID_RANKS` | 3 | Paid places per tournament. |
| `LEGACY_TOURNAMENT_SECOND_PLACE_BASE_SHARE` | 0.10 | 2nd place's share with no wins. |
| `LEGACY_TOURNAMENT_SECOND_PLACE_WIN_BONUS` | 0.05 | Added to 2nd place's share per win against the boss. |
| `LEGACY_TOURNAMENT_SECOND_PLACE_MAX_SHARE` | 0.40 | Most 2nd place is paid, reached at six wins. |
| `LEGACY_TOURNAMENT_THIRD_PLACE_BASE_SHARE` | 0.05 | 3rd place's share with no wins. |
| `LEGACY_TOURNAMENT_THIRD_PLACE_WIN_BONUS` | 0.025 | Added to 3rd place's share per win against the boss. |
| `LEGACY_TOURNAMENT_THIRD_PLACE_MAX_SHARE` | 0.125 | Most 3rd place is paid, reached at three wins. |

**Undistributed weight goes to the burn node**, on top of `burn_weight`. That covers:

- the pool of text or image when it has no completed tournament and winner, and compression's when neither it nor text has one
- the part of a pool not paid out to its places
- a share left on the burn hotkey because no defending champion is known
- a share whose hotkey is not registered

`get_tournament_burn_details` raises on a non-finite pool, on a negative one, and on pools and burn that do not sum to 1.0, so weights are never set from `inf`, `nan` or an overfilled pie.

`get_node_weights_from_tournament_audit_data` raises when the payload has a burn weight and the burn hotkey is not registered, and when the node weights are further than `WEIGHT_SUM_TOLERANCE` (1e-6) from 1.0. The participation weight of a participant that cannot be paid (an unregistered hotkey, or the burn hotkey itself) goes to the burn node, so those do not shorten the vector; with no burn node registered the vector may be short by exactly those weights. Submitted short otherwise, a vector is normalised by the chain and the missing weight is paid to every node pro rata.

In each case nothing is submitted or uploaded. The weight setter logs the error and tries again 25 blocks later.

## Compression scoring

How a compression task is ranked, and the effective-size formula, are in [Scoring](../../docs/miner_compression.md#scoring). What the code adds:

| Rule | Detail |
| --- | --- |
| Reference | Each comparison uses the input model's bf16 loss on the row's GPU SKU: fixed rows are divided by it, freeform rows subtract it ([Compression SKU normalisation](#compression-sku-normalisation)). |
| Policy | `QUANT_PENALTY_KNEE`, `QUANT_PENALTY_CURVATURE` and `QUANT_BAR_CAP` are the defaults a task is created with; the task's `penalty_knee`, `penalty_curvature` and `bar_cap` columns are what scoring reads. `penalty_unit` says whether they are nats per token or a fraction of the reference loss. |
| Cap | A freeform row is under the cap when its loss is at most the reference loss on its SKU plus the task's `bar_cap` (nats), or `(1 + bar_cap)` times it (ratio). In the target published to miners this is `cap_loss`. |
| Shared input | Every tournament task compresses one input model, so each task has one reference per SKU. |
| Calibration rows | Never scored. Scoring reads `test_data` only. |

`passed_bar` and the penalty are stored per row, and tournament ranking reads the stored values. Retuning a constant does not move a scored task.

A fixed head-to-head against the boss uses the paired per-example test. Its definition is in [the tournament README](../tournament/README.md#the-paired-per-example-test).

### Result kinds

| Kind | Cause | Effect |
| --- | --- | --- |
| Scored fail | `quant_failure` is set: the submission did not load, failed the structural check, is the base model, or failed its decode. Also a freeform entry under the cap with no byte count. | A result. It ranks after every valid entry and takes `SCORE_PENALTY`. |
| No-show | No repo on the hub. | The failed-result path, `is_finetune=False`. |
| Evaluation error | Infrastructure trouble. | Never a result. The rows are re-queued, and held for an operator after the retry cap. |

Failure attribution is in [Whose fault an evaluation failure is](../evaluation/README.md#whose-fault-an-evaluation-failure-is).

<details>
<summary>Scored fail handling</summary>

- A scored fail counts as evaluated, not failed, so lifecycle marks it `evaluation_status='success'` and finalisation ranks it last.
- With no valid entry at all on a task, scored fails keep 0.0 and no rank.
- A persisted `quant_failure` is sticky: `process_miners_pool` skips that hotkey on every later run, without a hub check or a GPU.
- To re-evaluate such a row, clear the column first: `UPDATE task_nodes SET quant_failure = NULL WHERE task_id = ... AND hotkey = ...`.
- The write at finalisation only adds a failure. It writes `COALESCE(new, existing)`, so a result without one never clears a decode-job failure.
- The decode job's `decoder_bytes` is carried onto the evaluated result.

</details>

<details>
<summary>Fixed-track structural pre-check</summary>

- The expected tensor set is computed once per task from the input model (`validator/evaluation/quant_structure.py`).
- Each repo's hub safetensors headers are compared with it before dispatch.
- A mismatch (missing or extra tensor, wrong dtype or shape, no safetensors) is a scored fail with a `structural: ...` reason. It is never sent to a GPU.
- An unreadable hub is an evaluation error and is retried.
- An input model no tensor set can be derived from is an evaluation error for every repo of the task.
- On an input with tied embeddings, a stored `lm_head.weight` is optional.

</details>

## Compression SKU normalisation

Compression evaluations run on more than one H100 SKU ([Compression eval GPU SKUs](../evaluation/README.md#compression-eval-gpu-skus)), and each submission is scored in a deployment of one SKU. Kernel differences between SKUs are small but land directly in a loss comparison. Dividing by a bf16 reference scored on the same SKU cancels them to first order.

| Part | Rule |
| --- | --- |
| Reference model | The task's input model (`tournament/quant_reference.py`). |
| Cache | `quant_sku_references`: one row per tournament task and SKU. The first writer wins. |
| Measurement | A deployment whose SKU is not cached scores the reference first and returns it with the result. |
| Missing reference | An evaluation error, never a scored fail. |
| Ranking | `adjusted_loss` is the normalised loss, so every reader of it compares across SKUs. |
| Paired comparisons | The other side's per-example losses are expressed on the anchor's SKU: `x_i * ref_i(anchor) / ref_i(own)`. |

<details>
<summary>Details</summary>

- **Raced deployments.** If two deployments measure one SKU, the stored row is kept. A mismatch between them is logged and alerted, since per-SKU kernels are deterministic.
- **Missing at finalisation.** Rows with a finite loss and no reference on their SKU are reset to pending so their re-dispatch measures it, up to `QUANT_REFERENCE_EVAL_RETRIES`. After that a non-seed task is swapped (`PREP_TASK_FAILURE`). A seed task is held and alerted once.
- **Paired alignment.** Used by the fixed head-to-heads with the boss, the emission projection and the paired analytics view. In a head-to-head the anchor is the boss.
- **Why multiply back.** Each side is normalised by the reference of the SKU it ran on, then multiplied by the anchor's, so the dead zone and mean-gap floor stay in nats. Two rows on one SKU are compared unchanged.
- **No reference to align on.** The boss keeps the task.
- **Freeform.** The freeform head-to-head is decided on `passed_bar` and effective size, both stored per row.

</details>

## Freeform hub listing and scorecard

**Hub listing.** For a freeform row, scoring makes one hub call per miner and stores what it returns on `task_nodes`.

| Field | Content |
| --- | --- |
| `bytes` | The counted artifact size: the evaluator's count, else the listing's. In the listing every file in the repo counts, `.gitattributes` included. |
| `artifact_files` | `name`, `bytes`, `sha256`, `sha256_kind` per file. |
| `artifact_revision` | The hub commit the listing was taken at. |

For an LFS file `sha256` is the content hash. A plain git file has no content hash on the hub, so its git blob id stands in (`sha256_kind="git-blob-sha1"`). A missing listing never overwrites a stored value. The fixed track stores the byte count only.

**`decode_matches_hub`.** True when the trainer's decode downloaded exactly the files the hub lists: the same names and bytes, and the same sha256 for every LFS file. False on any difference. `None` when either list is unknown.

**The scorecard.** `build_quant_scorecard` builds the public record of one scored freeform row from the row, the participant's decoder fields and the reference loss on its SKU.

- Only scored rows are included: a stored `test_loss` or `quant_failure`.
- Decoded shard URLs are presigned on each read, and only once the tournament is completed.
- `release` is set once the participant's decoder has been released.
- It never emits the decoder object name, a presigned decoder URL, the GitHub token or the private training repo URL.
- The auditing task endpoint attaches it to each hotkey of a freeform task as `quant_scorecard`. The fixed track has no scorecard.

## See also

- [Validator tournament](../tournament/README.md): crown rule, placements, seeds, orchestration.
- [Validator evaluation](../evaluation/README.md): evaluation internals and GPU SKUs.
- [Miner payouts](../../docs/miner.md#payouts): emission numbers and the split over places.

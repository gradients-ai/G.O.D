# Validator tournament

The tournament state machine: scheduling, enrolment, rounds, the boss's seed tasks, trainer orchestration, the crown rule and placements. For developers and operators.

The compression tournament is `quant` in code (files, constants, task types). Miner-facing rules are in the miner guides: [text](../../docs/miner_text.md), [image](../../docs/miner_image.md), [compression](../../docs/miner_compression.md).

## Contents

| Path | Purpose |
| --- | --- |
| `benchmark_utils.py` | Benchmark task copies for a tournament winner. |
| `affine_tasks.py` | Which tasks are Affine tasks (`is_affine_task`), for the Affine task prize. |
| `boss_head_to_heads.py` | Place bonuses: the stored head-to-heads against the boss of the miners in 2nd and 3rd place, and of the top scorer of each Affine task. |
| `boss_round_order.py` | The boss round's play order, one task at a time, its early close and its cancels, as pure functions ([Boss round order](#boss-round-order)). |
| `boss_round_cancel.py` | Cancels the boss-round tasks still training once the crown is out of reach: closed as unplayed, runs stopped on the trainers ([Boss round order](#boss-round-order)). |
| `boss_rank_shares.py` | Per-contender rule: each paid contender's average rank against the boss's. |
| `brackets.py` | Bracket creation and advancement helpers. |
| `chaining.py` | Read-only helpers for chained compression tasks (`upstream_task_id`). |
| `challenger_code_review.py` | Automated code review of every miner entering round 2. |
| `constants.py` | Schedule, round plans, fees, crown and paired-test constants, retry limits. |
| `cost_calculator.py` | Weekly training, prep and evaluation cost roll-up. |
| `cost_constants.py` | GPU hourly prices and fee conversions for the cost roll-up. |
| `crown.py` | The crown rule as pure functions: one head-to-head, and the verdict over them. |
| `decoder_snapshot.py` | Canonical snapshot of a miner's `decoder/` at its pinned commit. |
| `dedup_gate.py` | Duplicate-submission gates before round 1 training and before round 2. |
| `freeform_release.py` | Public release of the champion's decoder and the boss-round decoded models. |
| `github_validation.py` | Repository, licence, commit and obfuscation checks at enrolment. |
| `gpu_requirements.py` | GPU requirement calculation for tournament tasks. Continuous tasks and GRPO tasks on `AFFINE_GRPO_MODEL_ID` take a fixed 2x H100. |
| `image_builds.py` | Images for every training row, built before training on the image build box (trainers never build): submission snapshots, Woodpecker builds, classification and rebuilds of failed builds, the scheduler's image gate, reuse of an image built in another scope, the build start order. See [ops/image_builder/README.md](../../ops/image_builder/README.md). |
| `image_prebuild.py` | Images built before a text or compression tournament starts, in a prebuild scope the tournament reuses. Every cycle in the prebuild window it sends the scope's ready images to every trainer to pre-pull ([trainer/README.md](../../trainer/README.md#images)); a trainer without the endpoint (404 or 405) is warned about once per scope. |
| `models.py` | Tournament schemas: rounds, seeds, source links, rank comparisons, responses. |
| `notifications.py` | Discord notifications. |
| `obfuscation_detection/` | Bundled detector binary used by repository validation. |
| `orchestrator.py` | Trainer assignment, scheduling, monitoring, chained release, adapter merges. |
| `participants.py` | Participant lookups: the boss, the challenger, the pre-boss knockout loser. |
| `performance_calculator.py` | Boss-versus-challenger performance differences for analytics and projections. |
| `performance_utils.py` | Shared performance helpers. |
| `quant_reference.py` | Which bf16 model a compression result is normalised by. |
| `quant_reference_prepass.py` | Measures each task's bf16 reference before miners train. |
| `affine_quant.py` | The Affine compression task: its round 3 slot (`AFFINE_QUANT_SLOT`) and the Affine model it compresses (`AFFINE_QUANT_MODEL_REPO`). |
| `quant_kind_draw.py` | The kind (free, fixed, mixed precision, MLX or GGUF), format and budget each compression slot draws per tournament, and the kind a text-linked slot changes to when its text model does not fit the drawn one. |
| `quant_sources.py` | The link between a compression tournament and its text tournament. |
| `quant_general.py` | General compression tasks: which slots are general, the slot's base model, task creation with its source row. |
| `registration_lint.py` | Build lint for immutable dependencies at compression enrolment. |
| `repo_diff_report.py` | Repository diff report for a completed tournament. |
| `repo_diff_report_config.json` | Diff report configuration. |
| `repo_uploader.py` | Publishes the winning repository. |
| `reports.py` | Tournament report generation. |
| `round_results.py` | Round standings, advancement, head-to-heads against the boss, third place. |
| `runner.py` | Tournament loop runner. |
| `seed_tasks.py` | Seed tasks: creation, status, replacement, trainer priority. |
| `task_creator.py` | Task creation per round and task replacement. |
| `task_results.py` | Loads task results for ranking. |
| `thresholds.py` | The paired per-example test, SKU alignment, win-margin helpers. |
| `tournament_manager.py` | Lifecycle: scheduling, enrolment, round creation, advancement, completion. |
| `transfer_monitoring.py` | Fee transfer monitoring. |
| `utils.py` | Remaining shared helpers. |
| `__init__.py` | Package marker. |

## Text tournament flow

1. **Seeds.** When the first round is created, the four text seeds are created and the boss trains them with its pinned code ([Seeds](#seeds)).
2. **Round 1.** The round attaches `text_r1`, so miners train it in parallel with the boss.
3. **Entry gates.** Before round 2 is built, the advancing miners pass the duplicate-submission gate and a code review. A disqualified miner is replaced by the next miner in the round-1 standings, who is checked too. A duplicate flag, or a review that needs an operator, holds the tournament until it is resolved.
4. **Rounds 2 and 3.** Each is one task played by one group. Round 2 attaches `text_r2`. Round 3 creates the GRPO task when it starts, and the boss is assigned to it and trains it with the round's miners.
5. **Early stop.** The check after round 3 can end the tournament ([Early stop](#early-stop)).
6. **Boss round, stage one.** The `text_continuous` and `text_r3` seeds are attached and one DPO task is drawn. Who trains each task is in the [text guide](../../docs/miner_text.md#the-boss-round).
7. **Boss round, stage two.** The big instruct task is created last, under the same early-stop check.
8. **Crown and placements.** See [Crown, early stop and placements](#crown-early-stop-and-placements).

Round 1 advances on its task. Rounds 2 and 3 advance on average rank over every round played so far, ranked among the surviving miners, with the same tie-breaks as compression except the first-places count (compression only). Round 3 advances only from the top `TEXT_ROUND_THREE_TASK_TOP` (2) miners with a valid result on its GRPO task (`TextRoundSpec.round_task_top`, `round_task_eligible`); average rank chooses between them. Model sizes and how many miners advance are in the [text guide](../../docs/miner_text.md#rounds) (`TEXT_ROUND_PLAN`).

## Image tournament flow

1. **Round 1.** One group plays one text-to-image task, with the boss assigned to it alongside the miners. Its model type is drawn from `ROUND_ONE_IMAGE_MODEL_TYPES` and its size is capped at `ROUND_ONE_IMAGE_MAX_SYNTH_PAIRS` pairs. The best 8 miners advance (`IMAGE_ROUND_PLAN`).
2. **Entry gates.** As in the text flow, before round 2 is built.
3. **Rounds 2 and 3.** Each is one group on one task, with the boss assigned to it: a slot drawn from `ROUND_TWO_IMAGE_TASK_SPECS` (top 4) in round 2, a slot drawn from `FINAL_ROUND_IMAGE_TASK_SPECS` (top 1) in round 3. A slot is a (model type, training mode) pair.
4. **Early stop.** The check after round 3 can end the tournament ([Early stop](#early-stop)).
5. **Boss round.** Four tasks are created together: `IMAGE_BOSS_ROUND_TASKS_PER_MODE` of each training mode, two edit and two text-to-image, drawn from the `FINAL_ROUND_IMAGE_TASK_SPECS` slots other than round 3's. The round-3 slot is read from round 3's task when the boss round is created; a rerun keeps the slots the round already holds and draws only for missing tasks. The boss and the challenger both train them.
6. **Crown and placements.** See [Crown, early stop and placements](#crown-early-stop-and-placements).

Round 1 advances on its task. Rounds 2 and 3 advance on average rank over every round played so far, ranked among the surviving miners, with the same tie-breaks as text.

The image tournament has no seed tasks: the boss trains each round's task in the same window as the miners. Task details are in the [image guide](../../docs/miner_image.md#rounds).

## Compression tournament flow

1. **Binding.** The compression tournament binds to one text tournament ([Sources](#sources)). Until one qualifies it waits.
2. **Seeds.** When the first round is created, the seven compression seeds are created. Each, except the self-contained `quant_r3` Affine task which is prepped at once, is held until the text boss's model for it has landed, then prepped. None is trained before its round ([Seeds](#seeds)).
3. **Round 1.** A task of the kind the tournament drew for it (`quant_kind_draw.py`: free, fixed, mixed precision, MLX or GGUF; the same holds for every round and boss-round task) on the text boss's `text_r1` model. All enrolled miners and the boss train it.
4. **Entry gates.** As in the text flow, before round 2 is built.
5. **Round 2.** A task on the `text_r2` model. After the cut, the viability cut drops any miner that cannot finish top or joint top after round 3.
6. **Round 3.** The Affine task: Affine-I-9B compressed on the Affine maths rollouts, with the kind and format the slot drew. Only after the fallback is it a task on the `text_r3` model, the medium instruct task. Text round 3's GRPO model is never compressed.
7. **Early stop.** The check after round 3 can end the tournament ([Early stop](#early-stop)).
8. **Boss round.** The four boss-round seeds are attached, and the boss and the challenger train them ([Seeds](#seeds)). The tasks are in the [compression guide](../../docs/miner_compression.md#the-boss-round).
9. **Crown and placements.** See [Crown, early stop and placements](#crown-early-stop-and-placements).

Each round is one task attached from its seed, so the miners and the boss compress the same model, trained at the same time. Formats, advancement and tie-breaks are in the [compression guide](../../docs/miner_compression.md#rounds) (`QUANT_ROUND_PLAN`).

## Crown, early stop and placements

The crown rule below decides every tournament. Miners read the rule in plain words in [The boss and the crown](../../docs/miner.md#the-boss-and-the-crown). What counts as a win on each task is in the miner guides: [text](../../docs/miner_text.md#the-crown), [image](../../docs/miner_image.md#the-crown), [compression](../../docs/miner_compression.md#the-crown).

### The boss in rounds 1-3

The boss is the tournament's defending champion. It has an entry on the task of each of rounds 1-3. In text rounds 1 and 2 it is the seed task the boss trained upfront. In text round 3, in compression and in image the boss trains the round's task with the miners: the GRPO task the round created, the round's seed task and the round's own task. That entry is ranked in the round's standings with the ordering used between miners. A boss entry with no valid result ranks behind every valid entry. The boss never takes an advancement slot. Its three entries are also its side of the first three head-to-heads.

### Seven head-to-heads

The challenger is the one miner left after the round-3 cut. It is compared with the boss on 7 tasks (`CROWN_TASKS`): the tasks of rounds 1-3 and the 4 boss-round tasks. Each head-to-head has one of four outcomes (`crown.HeadToHeadOutcome`).

| Outcome | Meaning |
| --- | --- |
| `win` | The challenger takes the task. |
| `within_smaller` | A non-win where the challenger is better than the boss, short of a win. |
| `within_larger` | A non-win where the challenger is level with the boss, or worse by at most `CROWN_LARGER_ALLOWANCE` of the boss's value. |
| `beyond` | A non-win where the challenger is worse by more than that. |

The challenger is crowned when exactly these 7 are decided and all of the following hold:

- it has at most two non-wins (`CROWN_MAX_NON_WINS`)
- no non-win is beyond the larger allowance
- with two non-wins, at least one is within the smaller allowance

So a crown is one of three results:

| Wins | Non-wins |
| --- | --- |
| 7 | none |
| 6 | one, within either allowance |
| 5 | two, each within an allowance, at least one of them within the smaller |

Any other set of head-to-heads leaves the boss in place.

The tournament details endpoint also reports, for every miner scored on the task of a finished round 1-3, its head-to-head outcome against the boss (`boss_comparisons`, a `crown.HeadToHeadOutcome` value), read the same way as the challenger's.

What a win is depends on the task. A non-win is banded on the compared value alone (score, scalar loss or effective bytes): the reason the task was not won does not move it. The GRPO task adds one test, described below the table. The constants that hold each tournament's numbers, all in `constants.py`:

| Tournament | Task | Win | Non-win bands |
| --- | --- | --- | --- |
| Text | instruct, continuous (chat), DPO | paired test and `TEXT_CROWN_WIN_MARGIN` on the score | `CROWN_LARGER_ALLOWANCE` on the score deficit |
| Text | GRPO | `GRPO_CROWN_MIN_MEAN_GAP` on the score, with a `GRPO_CROWN_BOOTSTRAP_CONFIDENCE` lower bound above zero on the per-prompt results | as in the GRPO paragraph below |
| Image | image | `IMAGE_CROWN_WIN_MARGIN` on the weighted loss | `CROWN_LARGER_ALLOWANCE` on the loss |
| Compression | freeform | `QUANT_FREEFORM_BOSS_BYTE_MARGIN` fewer effective bytes | `CROWN_LARGER_ALLOWANCE` on extra effective bytes |
| Compression | fixed | paired test and `QUANT_FIXED_BOSS_MIN_IMPROVEMENT` on the loss | `CROWN_LARGER_ALLOWANCE` on the scalar loss |

On the GRPO task the score is a mean reward in [0, 1], the gaps are in points of score, and the paired test is run on the per-prompt results with no dead zone and no win-rate requirement. A change to the evaluation settings or to a task's reward functions changes the fingerprint, so such changes are deployed only between tournaments. A pair needs both per-prompt results, of the same length, each with the same eval-set fingerprint. It is a win when the mean gap over the paired prompts is at least `GRPO_CROWN_MIN_MEAN_GAP` and the `GRPO_CROWN_BOOTSTRAP_CONFIDENCE` bootstrap lower bound of the gap is above zero. A non-win is beyond the allowance only when the boss passes the same test against the challenger. When the per-prompt results cannot be paired, a challenger is beyond the allowance when it trails by more than `GRPO_CROWN_UNPAIRABLE_ALLOWANCE` points of score; the comparison is never a win.

<a id="missing-scores"></a>**Missing scores.** An image crown task, or the GRPO task of a text tournament, on which both entries trained and neither has a valid score is not decided (`round_results.CrownEvaluationFault`). This holds even when both evaluations finished (for example both scored as failed): the round is paused and an alert is sent once, at the round-3 early-stop check and in the boss round. A human checks the task; usually the boss keeps the crown. The round resolves on its own once valid results exist. A failed training on either side is decided as usual, never a fault.

### The paired per-example test

`thresholds.compare_paired_losses` compares the two entries example by example on the identical held-out rows. The gap on an example is the boss's loss minus the challenger's.

| Quantity | Rule | Constant |
| --- | --- | --- |
| Decided example | the gap exceeds 0.01 nats either way | `BOSS_ROUND_TIE_DEADZONE_NATS` |
| Win rate | the challenger wins at least 55% of decided examples | `BOSS_ROUND_MIN_WIN_RATE` |
| Mean gap | at least 0.01 nats, or 1% of the boss's mean loss if larger, over all comparable examples | `BOSS_ROUND_MIN_MEAN_GAP_NATS`, `BOSS_ROUND_WIN_MARGIN` |
| Confidence | both statistics must hold at the one-sided 99% bootstrap lower bound | `BOSS_ROUND_BOOTSTRAP_CONFIDENCE` |

The bootstrap resamples examples 10,000 times with a fixed seed, so every validator reaches the same verdict. Examples without a finite loss on both sides are dropped. A draw is a comparison in which no example is decided.

The paired test is applied against the boss only. Miners are ranked against each other on each round's standings.

For a fixed compression task scored on two GPU SKUs, the challenger's per-example losses are first expressed on the boss's SKU ([Compression SKU normalisation](../scoring/README.md#compression-sku-normalisation)).

### Early stop

Every one of rounds 1-3 runs in full. The rounds decide second and third place, and each round's task is one of the crown's head-to-heads, so a round is played even with one miner left. The crown is checked once the round-3 cut leaves the challenger. The rule is applied to its three head-to-heads, with the four boss-round tasks counted as wins. If the crown is out of reach, no boss round is created and the tournament ends with the boss retained.

In the text boss round the big task runs last. It is created only if the crown is in reach after the continuous, instruct and DPO tasks.

### Boss round order

The boss round of every tournament on the round plan (text, image and compression) plays its tasks one at a time (`boss_round_order.py`, `orchestrator.BossRoundOrderHold`, `tournament_manager._close_boss_round_early`).

- **Order.** From the least to the most GPU hours: `hours_to_complete` times the GPUs the task needs (`gpu_requirements.get_task_gpu_requirement`, the figure the scheduler dispatches on). Ties go by task type, then task id. The text big task is created only after the other three are scored, so it plays last.
- **Unknown hours.** A task's GPU hours are known once its prep is done (status `looking_for_nodes` or later). While any unstarted task is still in prep, nothing new is released, so a task is never overtaken by a heavier one.
- **One at a time.** A task is in flight once a player's run on it has begun, until it is scored. A task in flight blocks the next one until every player's training on it is over and `BOSS_ROUND_EVAL_RELEASE_SECONDS` (10 minutes) have passed since the last one ended, deployment wait included: its evaluation runs on eval pods, not on the trainers, and some evaluations take hours. A task waiting for a review of a majority of failed trainings keeps blocking. The next task is released, for both players, once no task in flight blocks. The text boss's run on its continuous seed, made at tournament start, does not count and is never held.
- **Scored.** A task is scored when the round's completion check would count it complete, read without side effects (`round_results.boss_round_task_scored`): `success`, which is set only once every player's training is over and every evaluation is finalised (compression: quality scores written against the bf16 references), and not waiting for a review of a majority of failed trainings. A compression boss-round seed also counts once the boss's side alone died, or the boss's entry failed.
- **Extra releases.** A round with a task in flight that blocks may release its next task too only when the free trainer GPUs fit every run of that task, after what other rounds' extra releases took in the same cycle, and every tournament that is not completed or cancelled is in its boss round with a task in flight or none left to start.
- **Stop.** While a task is unstarted or still training, the crown rule is applied to rounds 1-3 and the boss-round tasks scored so far, every undecided task counted as a win. If the crown is out of reach, every unstarted task is set to `success`, unplayed, in one statement that applies only from a status before training starts and while no run on it has been dispatched; the scheduler reads a released task's status again right before starting a run. Nothing is deleted; the pending rows of a closed task are never fetched. A text continuous seed is closed only once the boss's run on it is trained and evaluated, so its lineage can still be carried forward. A task still training is cancelled first (`boss_round_cancel.py`): it is set to `success` with every run back to `pending`, so it reads exactly like an unplayed task, and each run still on a trainer is stopped there (`POST /v1/trainer/cancel_training`: container killed, GPUs freed). A task past training keeps its evaluation and is scored as usual. Its result cannot bring the crown back, because a further result can only add a non-win. The round completes once nothing is in flight, with the boss retained.
- **Alerts.** A crown-evaluation fault holds the round and alerts once. A round with nothing in flight for over `BOSS_ROUND_STALL_ALERT_SECONDS` because a task is still in prep alerts once, naming the task and its status.
- **Unplayed tasks.** A boss-round task nobody played is left out of the head-to-heads, so it is neither a win nor a loss for the crown, the stored per-task winners or the 2nd and 3rd place bonuses.

### Placements

| Result | 1st | 2nd | 3rd |
| --- | --- | --- | --- |
| Crown | challenger | boss | third-place miner |
| No crown | boss | challenger | third-place miner |

The placements are the same whether the boss round was played and lost or skipped by the early stop.

One compression tournament, `tourn_552dac324b78e7bf_20261123`, does not pay its boss. That boss is the previous text champion, and the challenger took the crown, which would have paid the boss 2nd. The weight setter pays the top three of the round-3 standings instead, in order. Later tournaments are unchanged (`_QUANT_PLACEMENT_OVERRIDES` in `validator/scoring/tournaments.py`).

| Tournament | Third place |
| --- | --- |
| Text | The next miner after the challenger in the cumulative standings after round 3, with round 3's top two on the GRPO task ahead of every other miner. |
| Image | The next miner after the challenger in the cumulative standings after round 3. |
| Compression | The next miner after the challenger in the cumulative standings after round 3. |

When the compression viability cut left the challenger alone in round 3, the round-2 advance set is used. Third is its best other miner on the round 1 and 2 standings, re-ranked within that set.

How the paid places split a tournament's emission is in [Payouts](../../docs/miner.md#payouts).

### Place bonuses

The miner in 2nd place is paid a base share plus a bonus for each task it won head-to-head against the boss; so is the miner in 3rd in a tournament that pays three places. The head-to-heads of both are stored either way. The numbers, and which tournaments pay 3rd, are in [Payouts](../../docs/miner.md#split-over-the-paid-places).

| Place | Head-to-heads that count |
| --- | --- |
| 2nd | The task of each of rounds 1-3 and, if it played the boss round, every boss-round task that was created. |
| 3rd | The task of each of rounds 1-3. |

- A win is `HeadToHeadOutcome.WIN` of the crown rule. The other outcomes earn nothing.
- The outcomes come from `challenger_head_to_heads` in `round_results.py`, the function the crown is decided on.
- The boss has no head-to-heads. When the challenger takes the crown, the old boss in 2nd is paid the base share, and 3rd's head-to-heads are against that old boss.
- A task that cannot be decided, such as an image task with missing evaluation data, has no stored outcome and earns nothing.
- A tournament that does not play the round plan has no stored outcomes and pays the base shares. So does a tournament in `_QUANT_PLACEMENT_OVERRIDES`.

The Affine task prize applies from the Monday 28 December tournaments; tournaments created before 28 December are paid as before, because their rows were stored before the prize existed and hold both flags false ([scoring](../scoring/README.md)). There is no date in code. The prize is decided once, when the tournament completes, and stored with its head-to-heads: each row says whether its task is an Affine task (`is_affine_task` in `affine_tasks.py`: the task has a recorded Affine GRPO build; the Affine compression task counts from its first tournament, added there by its own change). On each Affine task, the miner with the best score on it among the miners other than the boss is marked `affine_top_scorer`; a win on that row earns the prize.

- The best score is the round ranking's order on that task alone (`task_top_scorers` in `round_results.py`). A tie goes to the miner in the better place.
- A top scorer in 2nd or 3rd is marked on its place row. One outside the top three gets a row of its own, with no place, its outcome read by `round_task_boss_comparisons`. A top scorer in 1st gets nothing, and a disqualified challenger never takes the prize.
- The prize is decided only by the call that stores a tournament's first rows, so a tournament stored earlier never gains one. A row is flagged `is_affine_task` only by that call; every row written later (a place filled by a later call, the backfill tool without `--decide-affine-prize`) has both flags false and is paid as an ordinary win.
- When that call cannot decide the prize (a failed Affine task lookup, or on a tournament with an Affine task a place's head-to-heads or a top scorer that cannot be read) it stores nothing for the tournament and logs an error. Completion makes the attempt three times in all, a few seconds apart (`AFFINE_PRIZE_ATTEMPTS`, `AFFINE_PRIZE_RETRY_SECONDS`), on any failure; when every attempt fails it sends a Discord alert naming the tournament and the command that stores its rows with the backfill tool and its `--decide-affine-prize` flag, to run once the tournament shows its winner (the tool refuses a tournament without one).
- When the boss-round challenger is disqualified it is passed over on every Affine task, so the prize goes to the next-best scorer, under the same rules as any top scorer.
- A miner removed from its place after completion keeps its stored prize row unless the row is unflagged or deleted by hand.

The outcomes are computed once at completion and stored in `tournament_boss_head_to_heads`, one row per miner and task (`record_boss_head_to_heads` in `boss_head_to_heads.py`). A place that already has rows is not computed again, so a completed tournament is paid on the outcomes it completed with; a place left without rows is filled by the next call. The weight setter, the audit data (`TournamentResultsWithWinners.boss_head_to_heads`) and the tournament details endpoint all read the stored rows.

`ops/tools/tournament/backfill_boss_head_to_heads.py` stores the rows of a tournament that completed without them, with both Affine flags false unless given `--decide-affine-prize`.

### Per-contender rule

A contender is a miner in a paid place (2nd or 3rd). When the boss keeps the crown, each contender is compared with the boss on average rank over the rounds of 1-3 that rank both.

- If the boss's average rank is strictly better, that place's place share, its bonus included, goes to the defending champion's hotkey. An Affine task prize won by the miner in that place is still paid to the miner.
- On a tie, or if the contender ranks better, the contender is paid.

It is decided per contender. If the boss outranks the 3rd-place contender and not the 2nd, 2nd is paid and 3rd's share goes to the defending champion.

The boss's 1st-place share goes to the same hotkey (`base_winner_hotkey`). A share reaches the burn address only when no defending champion hotkey is known or that hotkey is not registered.

The comparison is computed once at completion and stored in `tournament_boss_rank_comparisons`. The weight setter and the tournament details endpoint both read the stored rows.

<details>
<summary>Edge cases</summary>

- **No valid challenger result.** The task is beyond both allowances, so it rules out the crown.
- **No valid boss result.** With a valid challenger result the task is a win. On freeform, a boss entry over the cap, a scored fail or a missing byte count is not valid.
- **Boss-side seed failure.** The boss side of a compression boss-round task has failed in two cases: the task failed prep after attach with no successful boss run, or the task failed with the boss's run failed. Such a task is a win for the challenger, without a comparison, when the challenger's run there succeeded with no scored fail. If neither side produced a result, the challenger has no valid result and the task is beyond both allowances.
- **Failed seed role.** A round slot filled from a seed (text rounds 1 and 2, compression rounds 1-3) or a compression boss-round slot plays a task drawn with no boss entry, so any valid challenger result wins it. For `text_continuous` and `text_r3`, the boss and the challenger both train the task the boss round draws and it is judged as usual. Either way the crown is decided over seven.
- **Unpairable losses, text.** Missing vectors, different eval sets or no comparable example: the task is a non-win banded on the score.
- **Unpairable losses, fixed.** The same cases, or no same-SKU reference to align on: the task is a non-win banded on the scalar loss, unless the boss has no valid result. A task the boss takes on the paired test is banded the same way.
- **Boundaries.** A value exactly on a win margin or exactly `CROWN_LARGER_ALLOWANCE` worse than the boss meets it (`CROWN_BOUNDARY_RELATIVE_TOLERANCE`), as does the freeform byte bar. Level with the boss is within the larger allowance, never the smaller one: the smaller allowance needs a strictly better value, with no tolerance. The paired test's bounds have no tolerance.
- **Wrong task set.** More than 7 decided, or a compression boss round that is not rounds 1-3 plus its four tasks, never crowns.
- **Undecided round, compression.** A round 1-3 that does not hold exactly one task cannot be decided, so the early stop retains the boss.
- **Missing round task, text.** Treated as a data fault: the check raises and the tournament does not advance.
- **Ranks with the boss.** An exact score tie shares one rank, and so do all entries with no valid result. A tie with the boss therefore pays the contender.
- **Comparison unavailable.** If no round ranks both, or the comparison cannot be computed or stored, the contender is paid.
- **Third place.** If no other miner is ranked, or the computed miner already holds 1st or 2nd, third place is empty.
- **No miner left after the entry gates.** The boss retains.

</details>

## Seeds

A seed is a task the boss trains with its pinned repo and commit, created when the tournament's first round is created (`seed_tasks.py`, table `tournament_seed_tasks`). A round attaches its seed as the round's task, which adds the miners. The text seeds are the text tasks whose models the compression tournament compresses, and the text boss trains them upfront. The GRPO task of text round 3 is never compressed, so it is not a seed: round 3 creates it, and the boss trains it there with the miners. Until the boss is training every one of them (its row on each live seed is training or finished, or failed with no replacement to come), no miner row of the tournament is dispatched, so they take the GPUs first; the miners then train on the GPUs that are left, alongside the boss. If a trainer gives a seed's run back for its next attempt, the miner rows not yet dispatched wait again until that run has restarted. Held miner rows do not count towards the pending-queue thresholds, benchmark rows are never held, and a seed holds for at most the training hours of the tournament's text seeds (with their attempts) plus `MINER_HOLD_MARGIN_HOURS` from its creation: past that it is reported and the miners are dispatched without it. A decided tournament holds nothing. A compression seed is prepped ahead but trained only once its round attaches it, by the boss and the round's players together, so the compression boss trains in round order. A boss-round seed is never trained if the early stop skips the boss round.

| Role | Tournament | Task | Attached by |
| --- | --- | --- | --- |
| `text_r1`, `text_r2` | text | instruct | rounds 1 and 2 |
| `text_r3` | text | medium instruct (4-8B) | boss round |
| `text_continuous` | text | continuous task | boss round |
| `quant_r1` | compression | compression of the `text_r1` model | round 1 |
| `quant_r2` | compression | compression of the `text_r2` model | round 2 |
| `quant_r3` | compression | the Affine task, a compression of Affine-I-9B (of the `text_r3` model after the fallback) | round 3 |
| `boss_r2_freeform` | compression | compression of the `text_r2` model | boss round |
| `boss_r3_fixed` | compression | compression of the `text_r3` model | boss round |
| `boss_r2_fixed` | compression | compression of the `text_r2` model | boss round |
| `boss_continuous_freeform` | compression | compression of the `text_continuous` model | boss round |
| `boss_continuous_fixed` | compression | compression of the `text_continuous` model; only tournaments created before `boss_r2_fixed` was added (`PREVIOUS_SEED_CREATION_ORDER`), which keep it | boss round |

**Text round 3.** Round 3 has no seed in `TEXT_ROUND_PLAN` (`constants.py`). When the round is created it creates the GRPO task on `AFFINE_GRPO_MODEL_ID` from the content service's latest build (or the pinned build, `AFFINE_GRPO_PINNED_BUILD_ID`), and the boss and the round's miners are assigned to that one task: the same train data, the same held-out prompts and the same eval-set fingerprint. The boss's training row is created with the miners', with its pinned repo and commit, and every entry's per-prompt results are stored for the head-to-head. A boss run that fails there is the boss's failed entry. While the task cannot be created the round waits in `PENDING` and retries every cycle; it never plays another kind of task. One Discord alert stream reports the hold, for every failure to create the task, repeated at most every `AFFINE_GRPO_HOLD_ALERT_INTERVAL_HOURS` per build and kind of failure. A GRPO task that fails prep is created again from the latest (or pinned) build and keeps the boss; a replacement that would only repeat a failed task on the same build is capped, and past the cap the round holds instead, with an alert naming the locked-out build. The task needs the content service's Affine worker (`ENABLE_AFFINE_ROLLOUTS_WORKER` in its crawler config, off by default): without it no new build is made and, unless a build is pinned, the round holds once the last build is too stale ([Affine GRPO task](../tasks/synthetics/README.md#affine-grpo-task)).

The boss round reads what round 3 played. After a GRPO round 3 it attaches `text_r3`. After a round 3 that played the `text_r3` seed (a tournament whose round 3 was created under a plan that gave it that seed), the boss round draws a GRPO task in that slot, which the boss and the challenger both train. Change `TEXT_ROUND_PLAN` only between tournaments.

**Lifecycle.** `training` (the boss's run is not finished, or a compression seed waits for its round), `trained` (the boss's run is over and the seed is held for its round's other players), `ready` (the task has completed). A superseded attempt is `replaced`. A role out of replacements is `failed`.

**Limits.**

| Limit | Constant | Value |
| --- | --- | --- |
| Charged replacements per role | `SEED_MAX_REPLACEMENTS` | 2 |
| Uncharged prep-stage dataset rejections of a text instruct seed | `SEED_MAX_PREP_REJECTIONS` | 20 |
| Task-level model-prep failures before a seed is redrawn | `SEED_MAX_PREP_ATTEMPTS` | 3 |

The 20th prep-stage rejection marks the role `failed`.

**Visibility.** Seed data is hidden on public and auditing endpoints.

- A compression tournament is played out once its winner is recorded, its final round is completed and no round is open. One that ends without a boss round waits until it is marked completed or cancelled.
- Compression seeds stay hidden until their compression tournament is played out.
- A text seed, and every compression task chained on it, stay hidden until the text tournament has a winner and the compression tournament bound to it is played out. With none bound, they wait until the text tournament is marked completed or cancelled.

<details>
<summary>Replacement and failure handling</summary>

- A seed whose task dies before its round attaches it is redrawn as the next attempt, and held tasks chained on it are re-pointed to the replacement.
- A prep that cannot fetch or store the seed's data (an HTTP error or timeout on a data URL, an unreachable hub, a failed upload) is not a failure of the seed. The task stays `PENDING` and the same seed is prepped again with a backoff from 1 to 30 minutes, for as long as the outage lasts. The third consecutive failure sends one alert. No replacement is charged and the role is never `failed` for it. Tournament tasks that are not seeds are retried the same way ([Data prep failures](../lifecycle/README.md#data-prep-failures)).
- A prep-stage dataset rejection of a text instruct seed (`text_r1` to `text_r3`) is not charged. The redraw skips every dataset already rejected in the tournament.
- A failed boss training run on a compression seed is not redrawn. It is the boss's failed entry and ranks behind every valid entry.
- A failed boss run on a text seed is redrawn while the seed is unattached and replacements are left. Otherwise it is the boss's failed entry.
- Once attached, a round seed is replaced only for a prep failure, and the replacement takes its place in the round.
- Once attached, a boss-round compression seed is never replaced. See "Boss-side seed failure" above.
- A boss upload that is a LoRA adapter is not a failure. A seed whose model is compressed waits for its merge into a full model.
- A `failed` role never halts the tournament. Its round draws a task for that slot with no boss entry. In the boss round, the task drawn for a `failed` `text_continuous` or `text_r3` role is trained by the boss and the challenger both. The instruct task drawn for `text_r3` has the same 2.5-hour cap as `text_r3`.
- The first round is not created until every text seed exists; an alert is raised and creation is retried every cycle.
- While a role's latest row is `replaced`, its round waits in `PENDING`.
- Once a compression tournament is decided, its unattached seeds are retired untrained (a seed whose prep is in flight is retired once prep ends). None is replaced.
- A role out of replacements raises one Discord alert per tournament and role, per validator process.
- Every slot of every compression tournament draws its kind (free, fixed, mixed precision, MLX or GGUF), named format and, when free, nats budget from one draw seeded by the tournament (`quant_kind_draw.py`): the seven slots in `QUANT_KIND_DRAW_SLOTS` order, kinds without replacement until each has been used, then again without repeating a bit width already picked (`QUANT_DRAW_KINDS` holds each kind's options). The slot's task type follows the kind, so a slot named `*_freeform` can hold a fixed-track task. A redraw of a slot gets the same result.
- A compression task linked to a text task always compresses the model that text task passes in (the text boss's output, or the fallback). Text and input seeds draw only models at least one kind of the draw can use (`quant_shapes.filter_some_kind_supported` over `COMPRESSION_LINKED_KINDS`): no mixture of experts, remote code or architecture outside the lists. A task drawn in place of a failed text role draws from its whole band and is never compressed. When the drawn kind cannot use the model (`quant_shapes.check_quant_kind_fit`), the task's kind is changed to one that can (`quant_kind_draw.slot_draw_for_model`): an option of the same width if a fitting kind has one, else a width no other slot of the tournament drew, else free (whose nats budget is one no other free slot has). The pick is seeded by tournament and slot, so a task created for the same slot on the same model gets the same kind. It is decided at creation (seed, round task without a seed). At each re-point and at release (`quant_sources.refit_chained_task`, after every hold of the release) a held task whose kind does not fit its text model takes the slot's kind on that model, and can change track (`scheduler.change_quant_task_kind`); a task whose kind fits keeps it, so after a re-point a task can hold a kind other than the one a task created on that model would get. A `config.json` that cannot be downloaded (`quant_shapes.QuantConfigUnavailable`) is never taken as a fit: the task keeps its kind, logged as unchecked, and the release checks again. Each change is logged with the old kind, the new kind, the model and the reason. When no kind fits (only a seed drawn before the filter above), the task keeps its drawn kind on that model and an error is logged naming the model. General slots are not affected: their model is drawn to fit their kind.
- The round 3 slot of every compression tournament (`AFFINE_QUANT_SLOT`, `affine_quant.affine_slot`; seed role `quant_r3`) is the Affine task. It takes any kind, GGUF included (`AFFINE_QUANT_EXCLUDED_KINDS` is empty: a GGUF Affine entry is decoded to bf16 and generates in vLLM; a kind put in the set would swap with the nearest slot of the same pass, `quant_kind_draw._keep_affine_slot_loadable`). The round's miners and the boss train it, and the head-to-heads of rounds 1-3 count for the Affine task prize. It is a self-contained task (created `pending`, no text seed, `quant_task_sources.source_kind` `affine`) on Affine's Affine-I-9B as a text-only copy in the team org (`AFFINE_QUANT_MODEL_REPO`, refused at any commit but `AFFINE_QUANT_MODEL_REVISION`), with the slot's kind, format and budget. Its train data is the Affine rollouts file; prep draws 500 test prompts from the Affine test pool (graded by generation) and the calibration prompts from the rest of the pool. A replacement keeps the replaced task's model. The slot takes its normal compression task instead, for the rest of the tournament and with a Discord alert, once `AFFINE_QUANT_FALLBACK_PREP_FAILURES` of its Affine tasks failed prep, or once the Affine task keeps failing to be created well into the tournament (`AFFINE_QUANT_FALLBACK_*` in `constants.py`); a seed replacement and a round-task replacement both apply this. The fallback is recorded in `quant_affine_fallbacks`.

</details>

## Sources

`quant_sources.py` links a compression tournament to the text tournament whose models it compresses (tables `quant_tournament_sources`, `quant_task_sources`).

| Rule | Detail |
| --- | --- |
| Binding | The most recent text tournament that has its four seed roles (`TEXT_SEED_ROLES`: `text_r1`, `text_r2`, `text_r3`, `text_continuous`) and feeds no other compression tournament. |
| Order | An active text tournament first, else one completed within 7 days (`QUANT_SOURCE_COMPLETED_WINDOW_SECONDS`). |
| Waiting | Nothing is created until a binding exists. One Discord alert after 2 hours (`QUANT_SOURCE_WAIT_ALERT_SECONDS`), measured from when the validator process first saw it waiting. |
| Task link | Each compression task records its slot, text seed task and, once released, the exact model repo. |
| Fallback | When the text boss produced no usable model, the task compresses the text task's base model (`source_is_fallback`). |

<details>
<summary>When the fallback is taken</summary>

- At once for a `failed` text seed role. A full model the boss did land is used first.
- At once when the text tournament is over.
- A failed text boss run takes the fallback once its seed row will not be replaced. Before that the task holds and follows the replacement.
- While the text tournament runs and the boss's run succeeded with a missing or non-full-model output: only after the seed row is `trained` or `ready` and unchanged for 30 minutes (`QUANT_SOURCE_FALLBACK_GRACE_SECONDS`).
- An adapter awaiting its merge, and a run that has not finished, hold the task.
- For the continuous task the fallback is its base model if that is a full model, else the lineage's seed model.
- If no fallback candidate is a full model, the task holds and one alert goes out.
- A text seed role whose replacement is pending makes binding and task creation wait.
- A task on a failed seed whose text task was never prepped is released on a freshly drawn instruct dataset.

</details>

## Orchestration

`orchestrator.py` runs these cycles side by side.

| Mechanism | Rule |
| --- | --- |
| Queue buckets | Tournament tasks reach training through three buckets: image, compression, and everything else. Each is fed while it has fewer than 8 pending assignments (`PENDING_QUEUE_THRESHOLD_PER_TYPE`). |
| Reference pre-pass | Each compression task's bf16 reference is measured once before miners train, or copied from a task with the same model and a byte-identical eval set. Training waits for it. |
| Chained release | A compression task is held in `AWAITING_UPSTREAM` until the text boss's model has landed and its nodes are assigned. That repo becomes its `model_id`. |
| General tasks | The slots in `QUANT_GENERAL_SLOTS` (round 2 and boss task 1) compress a public base model from `GENERAL_QUANT_MODELS` on general web text (`quant_general.py`). The task has no upstream: it is `PENDING` from creation and its source row has `source_kind = general`. Kind, format and nats budget still come from the kind draw. A replacement keeps the model and takes the next corpus draw. A slot that already had a text-seed task (a tournament running at the deploy) keeps text seeds. |
| Round hold | A prepped compression seed waits in `LOOKING_FOR_NODES` until its round attaches it. The boss's training row is then created with the miners'. |
| Seed hold | A seed is not finalised until its round has attached it and every assigned miner has finished. |
| Adapter merge | A boss output that is a LoRA adapter is merged into a full model by a trainer model-prep job, and the merged repo becomes the seed's output. |

<details>
<summary>Details and failure handling</summary>

- **Released tasks.** A released task copies the text task's prepped split, calibration data and dataset type, and its training budget is recomputed. The boss and the challenger get the same budget on a boss-round task.
- **Input repo.** The model is always the validator-assigned repo of the text boss's run, never a miner-supplied id.
- **Reference failures.** A failed measurement is an infra error, retried every cycle for as long as it takes; the rows wait. An alert goes out at every third consecutive failure.
- **Calibration reference.** The prepass also measures the reference bf16 model on the calibration rows (per hotkey on an own-model task, once for the task otherwise, or copied from the previous round when the model and the calibration set are identical). When the test-set reference is missing too, one deployment loads the model once and scores both example sets; the calibration reference is stored after the test-set one, and never when the test-set measurement failed. When only one is missing, a deployment measures that one alone. A deployment that returns the test-set reference without the calibration one leaves it to a measurement of its own on the next cycle. It is never used to score. A tournament row waits for it. A stored reference measured on another calibration set than the task's current one counts as missing and is replaced by the re-measurement. A row is never dispatched without its target, its calibration set and the reference losses on it; one that cannot be given all three is held and alerted.
- **Counters.** The failure counters are in memory. A validator restart resets them.
- **Priority.** A running job is never preempted.
- **Seed-time evaluation.** The text boss's entry on a seed is evaluated as soon as it has trained, so the round evaluates only the miners. On round 3's GRPO task every entry, the boss's included, is evaluated as soon as it has trained. Retry rules are in `validator/lifecycle/boss_seed_eval.py`.
- **Challenger rows.** A cycle adds training rows for the miners assigned to each attached seed. A text boss entry that has not finished is logged at WARNING. The round does not wait for it.
- **Merge failures.** The seed waits and is never redrawn or charged. Retries back off from 10 to 60 minutes. Three consecutive failures raise an alert. After six the merge is parked until the orchestrator restarts.
- **Decode results.** A freeform training's decode result is stored on `task_nodes`. Only a miner fault is scored: no decoder snapshot, or the trainer's `quant_failure`. An infra error, a missing result or a snapshot mismatch holds the task and alerts once.
- **Isolation.** A compression row that raises during scheduling is dropped for that cycle, so it does not hold text and image rows.
- **Logging.** Trainer requests are logged with the GitHub token and the presigned decoder URL masked, and URL queries stripped.

</details>

## Enrolment checks

Checks shared by every tournament are in [Entering a tournament](../../docs/miner.md#entering-a-tournament). Compression adds two steps on one clone of the pinned commit. The miner-facing rules are in [Enrolment checks](../../docs/miner_compression.md#enrolment-checks).

| Step | Module | Rule |
| --- | --- | --- |
| Build lint | `registration_lint.py` | Checks the build for hash-pinned pip, SHA-pinned git, checksummed fetches and pinned base images. `QUANT_REGISTRATION_LINT_ENFORCE` is `True`: a miner whose build fails it is excluded. |
| Decoder snapshot | `decoder_snapshot.py` | Archives `decoder/` with `git archive`, compresses it with single-threaded `xz`, and uploads it to MinIO. A miner without a usable snapshot is excluded. |

<details>
<summary>Decoder snapshot rules</summary>

- The snapshot is taken once, at enrolment. A freeform decode only ever runs that tar, never a fresh clone.
- A miner is excluded for: no `decoder/`, a symlink or hardlink inside it, a compressed size over `DECODER_MAX_XZ_BYTES`, no `decoder/decode.py`, extracted members over `DECODER_MAX_EXTRACTED_BYTES`, or a clone or `xz` timeout.
- At most `DECODER_SNAPSHOT_CONCURRENCY` (4) snapshots run at a time.
- The boss is snapshotted and never linted. A boss without a usable decoder keeps empty snapshot fields and scored-fails every freeform task.
- A transient boss snapshot failure is retried while the tournament is pending, no more often than every 10 minutes. A boss with no usable decoder raises one alert and is not retried.
- `decoder_tree_sha` is the git tree id of `decoder/`. It depends on content only, so it matches the published repository after the winner's code is pushed.
- Files over `QUANT_LARGE_FILE_REVIEW_BYTES` are listed for manual review and never fail the lint.

</details>

## Design notes

- **Boss-trained inputs are fair.** The models the compression tournament compresses are trained by the text boss on the validator's draw of base model and dataset. The text boss's code is public, so every miner can read what trained the input. The compression boss and the miners compress the same model.
- **Compression boss entries train with the field.** The compression boss trains each entry when its round is created, alongside the miners. Training containers have no network and run pinned code, so an entry that lands first allows offline study only.
- **Hold rule.** A text seed is a `TRAINING` task whose only row is the boss's until its round attaches it. Any seed is ranked and closed once, when every assigned hotkey has a terminal training row or a persisted `quant_failure`. A text seed of a decided tournament that no round attached closes with the boss's stored result.
- **Chained release does not wait on the round.** It keys on the text boss's model having landed as a full model, so a compression seed's prep, calibration set and reference are ready before its round.
- **Seed-time evaluation is order-independent.** Ranking reads only what the evaluation stored: loss, per-example losses, eval-set fingerprint, eval GPU, bytes and `quant_failure`. Penalty, cap verdict and adjusted loss are derived at ranking from those and the task's pinned policy. The verdict does not depend on when the boss was scored.

## Decoder columns

`TournamentParticipant` (`models.py`) carries the decoder snapshot taken at enrolment.

| Field | Meaning | Public |
| --- | --- | --- |
| `decoder_object_name` | MinIO key of the snapshot `.tar.xz` | never |
| `decoder_xz_bytes`, `decoder_sha256` | counted size and sha256 of the `.tar.xz` | yes, in the scorecard |
| `decoder_tar_sha256` | sha256 of the uncompressed canonical tar | yes, in the scorecard |
| `decoder_tree_sha` | git tree id of `decoder/` | yes, in the scorecard and `release.json` |
| `decoder_xz_version` | `xz --version` line that compressed the snapshot | yes, in the scorecard |
| `decoder_released_url`, `decoder_released_at` | the public release | yes, in the scorecard after release |

Public participant lists have `github_token` and `decoder_object_name` set to null (`_public_participants` in `validator/endpoints/tournament_analytics.py`). The training repo URL stays, because results are labelled by it. The object name can be derived from the commit and sha256 in the same response. The control is that the bucket is private and every MinIO link is presigned.

## Freeform publications

Two publications follow a compression tournament's completion (`freeform_release.py`).

| Publication | What | When |
| --- | --- | --- |
| Decoder release | The champion's snapshot `.tar.xz` and a `release.json`, to a public HF dataset | After the champion's code is pushed |
| Decoded models | The bf16 model of every boss-round freeform submission, as public HF model repos | At completion |

- Both run as background tasks under one lock, so the tournament loop and the code push never wait on uploads.
- Both are idempotent. A failure is logged and alerted, and never undoes completion or the code push.
- A decoder is public only for the tournament's champion. A size or sha256 mismatch against the enrolment snapshot refuses the release.
- `reconcile_freeform_publications` re-derives unpublished work from the database. It runs at validator start and then hourly (`FREEFORM_PUBLICATION_RECONCILE_INTERVAL`).

Run the reconcile by hand. It is read-only unless `--apply` is passed. Flags are in [`ops/tools/README.md`](../../ops/tools/README.md).

```bash
python -m ops.tools.quant.reconcile_freeform_publications
```

## See also

- [Validator scoring](../scoring/README.md): emission split, compression scoring, SKU normalisation.
- [Validator evaluation](../evaluation/README.md): evaluation internals and failure attribution.
- [Migrations](../db/migrations/README.md): schema changes and deploy order.

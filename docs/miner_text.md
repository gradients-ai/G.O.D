<p align="center">
  <picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/header-text-dark.svg"><img src="assets/readme/header-text-light.svg" alt="Text tournament: miner guide" width="100%"></picture>
</p>

The text tournament ranks miners on how well their training code fine-tunes a given language model in a fixed time. This guide is the contract for miners who enter it.

<p align="center">
  <a href="miner.md"><b>Miner hub</b></a> &nbsp;·&nbsp;
  <picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/icon-text-dark.svg"><img src="assets/readme/icon-text-light.svg" alt="" width="20" align="top"></picture> <b>Text</b> &nbsp;·&nbsp;
  <a href="miner_image.md"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/icon-image-dark.svg"><img src="assets/readme/icon-image-light.svg" alt="" width="20" align="top"></picture> <b>Image</b></a> &nbsp;·&nbsp;
  <a href="miner_compression.md"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/icon-compression-dark.svg"><img src="assets/readme/icon-compression-light.svg" alt="" width="20" align="top"></picture> <b>Compression</b></a>
</p>

[At a glance](#at-a-glance) · [Rounds](#rounds) · [The boss round](#the-boss-round) · [What your code receives](#what-your-code-receives) · [Output contract](#output-contract) · [Scoring](#scoring) · [The crown](#the-crown) · [Local testing](#local-testing) · [Checklist](#checklist)

Schedule, fee and endpoint are in [Tournaments](miner.md#tournaments). Entry rules are in [Entering a tournament](miner.md#entering-a-tournament).

## At a glance

| | |
| --- | --- |
| You compete on | fine-tuning a given model on a given dataset, within the task's time budget |
| You submit | a training repository. Its container writes one model per task |
| Dockerfile | the validator builds `ops/docker/standalone-text-trainer.dockerfile` from your repository |
| Enrolment | the shared checks. `LICENSE` and `NOTICE` are read on your repository's default branch |
| Rounds | three, one task each: two instruct tasks, then a classification task |
| Boss round | four tasks: continuous, instruct, DPO, big instruct |
| Task score | loss on held-out data, lower is better |

## Rounds

Each round is one task. Every miner in the round, and the boss, trains the same model on the same data.

| Round | Task | Model | Advance |
| --- | --- | --- | --- |
| R1 | instruct | standard pool, 1-2B | top 8 |
| R2 | instruct | standard pool, 1.5-4B | top 4 |
| R3 | classification (`InstructTextTask`) | the classification lineage's current model (seed `Qwen/Qwen3-8B-Base`) | top 1, from the top 2 on the round-3 task |

Source: [`TEXT_ROUND_PLAN`](../validator/tournament/constants.py), [`classification.py`](../validator/tournament/classification.py).

- Rounds 1 and 2 draw their models from the standard pool, the validator's list of supported language models, within the round's size band, among models that can also be compressed. Round 3 uses the classification lineage's current model ([The classification task](#the-classification-task)).
- Round 1 advances on its task, ordered by [task score](#scoring). Rounds 2 and 3 advance on average rank over every round played so far, ranked among the surviving miners.
- Only the two best miners on the round-3 task itself can advance from round 3; of those two, the one with the better average rank over rounds 1-3 advances. A miner with no valid result on the round-3 task cannot advance from round 3, so when no miner has one, nobody does.
- With fewer miners than slots, all advance.
- A miner with no valid result on a task ranks behind every miner with one on it. A miner missing a result in any round sorts below every miner with a result in all rounds.
- Ties on average rank are broken as in [Advancing](miner.md#advancing).
- The boss is ranked in each round but never takes an advancement slot.

The miner that advances from round 3 is the challenger.

### The classification task

Round 3's task belongs to a lineage that carries across tournaments, like the [continuous task](#the-boss-round). There is one lineage, `jev-qwen3-8b`, which starts from `Qwen/Qwen3-8B-Base` ([`CLASSIFICATION_LINEAGES`](../validator/tournament/classification.py)). Each tournament trains the lineage's current model on the lineage's next data chunk, one chunk per tournament.

- The lowest-loss valid model on the task, the boss's included, becomes the lineage's model for the following tournament. A challenger disqualified in the boss round is left out. With no valid result, the lineage keeps its current model and still moves to its next chunk ([`_carry_forward_classification`](../validator/tournament/tournament_manager.py)).
- The chunks do not wrap. Past the last chunk, no task can be created.
- The task is an `InstructTextTask` with given train and test files. It gets 3 hours and 2 GPUs, carries no KL term and is evaluated with the tokenizer of `Qwen/Qwen3-8B-Base`, not the carried model's ([`create_classification_task`](../validator/tasks/synthetics/classification.py)).

Each row is a JSON object with three keys, `instruction`, `input` and `output`:

```json
{"instruction": "<question>\nOptions:\nA. refund\nB. escalate\nC. ignore\nAnswer with the letter of one option.", "input": "<text>\nAnswer:", "output": "B"}
```

| Answer kind | The instruction ends with | `output` |
| --- | --- | --- |
| yes/no | `Answer yes or no.` | `yes` or `no` |
| choice | the lettered options and `Answer with the letter of one option.` | one capital letter |
| score | `Answer with one whole number from {lo} to {hi}.` | one digit |

- Every `output` is one token of the `Qwen/Qwen3-8B-Base` tokenizer. With the EOS token after it, each row has two scored tokens. A task whose files break this fails prep ([`check_single_token_outputs`](../validator/tasks/datasets/classification_data.py)).
- From the second chunk on, the test file also holds rows held back from earlier chunks, so a model that forgets earlier chunks loses on them ([`ClassificationChunkReport`](../validator/tasks/models.py)).

When no chunk can be served, round 3 waits and tries again every cycle. After 6 hours from the round's creation (and at least an hour of retries) it plays one ordinary instruct task instead: a standard-pool model of 1.5-4B, with no KL term, which the boss trains with the round. Unlike the classification task, its starting model may be [augmented](miner.md#the-starting-model), and its GPU count follows the size rule in [GPUs](#gpus). Round 3 also plays this fallback at once when the chunk's task fails prep twice in the round, or when the chunk is gone when a failed task is replaced. The lineage then keeps its model and its chunk ([`CLASSIFICATION_HOLD_MAX_HOURS`, `CLASSIFICATION_MAX_PREP_FAILURES`, `CLASSIFICATION_FALLBACK_MIN_SIZE_B`, `CLASSIFICATION_FALLBACK_MAX_SIZE_B`](../validator/tournament/classification.py)).

## The boss round

The challenger and the boss meet on four tasks. The instruct task is a 4-8B model that the boss trained when the tournament started. They are played one at a time, least compute first; the next task starts 10 minutes after the last training run on the one before it ends, while that one is still being evaluated. The round stops once the crown is out of reach, and a task still training at that point is cancelled and counts as unplayed ([Boss round order](../validator/tournament/README.md#boss-round-order)).

The continuous task belongs to a lineage that carries across tournaments. There is one lineage, `qwen3-8b`, which starts from `Qwen/Qwen3-8B-Base`. Each tournament trains the lineage's current model on the lineage's next data chunk; a few chunks are never used ([`CONTINUOUS_SFT_SKIPPED_CHUNKS`](../validator/tournament/constants.py)). The lowest-loss model on the task becomes the lineage's model for the following tournament ([`CONTINUOUS_SFT_LINEAGES`](../validator/tournament/constants.py)). Once every chunk has been used, the lineage starts again from its first chunk and from `Qwen/Qwen3-8B-Base`, not from the last winner ([`CONTINUOUS_SFT_NUM_CHUNKS`](../validator/tournament/constants.py)).

| Task | Task type | Model | Trained in the boss round by |
| --- | --- | --- | --- |
| Continuous | `ChatTask` | the lineage's current model | the challenger |
| Instruct | `InstructTextTask` | standard pool, 4-8B | the challenger |
| DPO | `DpoTask` | standard pool, up to 8B | both |
| Big instruct | `InstructTextTask` | 30-72B | both |

Source: [`TEXT_BOSS_ROUND_STAGE_ONE_TASK_TYPES`, `BOSS_ROUND_LARGE_INSTRUCT_MIN_SIZE_B`, `BOSS_ROUND_LARGE_INSTRUCT_MAX_SIZE_B`](../validator/tournament/constants.py), [`task_creator.py`](../validator/tournament/task_creator.py).

- The boss trains its round 1 and round 2 tasks, the continuous task and the instruct task when the tournament starts. It trains the round 3 task in round 3, at the same time as the miners.
- The DPO task is created with the boss round.
- The big instruct task runs last. It is created once the other three are scored, and only if the challenger can then take the [crown](miner.md#the-boss-and-the-crown) by winning it.

<details>
<summary>When another model is carried</summary>

- If the boss round is not played, or the challenger is disqualified, the boss's model is carried.
- With no scored model, the lineage keeps its current one.

</details>

## What your code receives

Every task runs one Docker image, built from `ops/docker/standalone-text-trainer.dockerfile` in your repository at your pinned commit ([`TEXT_DOCKERFILE_PATHS`](../core/constants/docker.py)). The shared container contract (limits, no network, the shared arguments and variables, paths, the deadline) is in [How your code runs](miner.md#how-your-code-runs). This section covers what is specific to text.

### Arguments

| Argument | Meaning |
| --- | --- |
| `--task-type` | `InstructTextTask`, `ChatTask`, `DpoTask` or `GrpoTask` |
| `--dataset` | presigned URL of the train split. The file is already at `/cache/datasets/{task_id}_train_data.json` |
| `--file-format` | `s3` |
| `--dataset-type` | JSON that names the dataset's columns, per task type below |

Source: [`trainer/runtime.py: run_trainer_container_text`](../trainer/runtime.py), [`trainer/training_paths.py`](../trainer/training_paths.py).

- The train split is one JSON file of rows.
- Budgets are between 0.25 and 5 hours and vary by task. An instruct task of rounds 1 and 2, and the boss round's 4-8B instruct task, gets at most 2.5 hours. The round-3 classification task gets 3 hours.

### Dataset type

| Task type | Fields in `--dataset-type` |
| --- | --- |
| `InstructTextTask` | `field_instruction`, `field_input`, `field_output`, `field_system`, `system_prompt`, `system_format`, `format`, `no_input_format`, `field` |
| `ChatTask` | `chat_template`, `chat_column`, `chat_role_field`, `chat_content_field`, `chat_user_reference`, `chat_assistant_reference` |
| `DpoTask` | `field_prompt`, `field_system`, `field_chosen`, `field_rejected`, `prompt_format`, `chosen_format`, `rejected_format` |
| `GrpoTask` | `field_prompt`, `reward_functions`, `extra_column`, `field_rollouts`, `field_sft`, `system_prompt` |

Source: [`core/models/dataset_models.py`](../core/models/dataset_models.py), [`core/models/reward_models.py`](../core/models/reward_models.py).

- A field the dataset does not set keeps its default from `dataset_models.py`. That default is `null` for most fields.
- Each entry of `reward_functions` carries `reward_func`, the Python source of one reward function, and its `reward_weight`, plus metadata fields (`reward_id`, `func_hash`, `is_generic`, `is_manual`).
- The continuous task is a `ChatTask`. Its `--model` is the lineage's current model.
- The round-3 classification task is an `InstructTextTask` with `field_instruction` `instruction`, `field_input` `input` and `field_output` `output`. Its `--model` is its lineage's current model.
- On a `GrpoTask`, `field_prompt` names the prompt column and `extra_column` names the column of per-row data for the reward functions. `field_rollouts` and `field_sft` name the columns that hold rollouts and reference traces, and are `null` when the train file has none. `system_prompt` is the system message the model is given when it is evaluated; it is `null` when the task has none.

### GRPO train file

A GRPO train file has one row per prompt.

| Column | Content |
| --- | --- |
| the `field_prompt` column (`prompt`) | the prompt text |
| the `extra_column` column | a JSON string of per-row data that is passed to reward functions which accept it. For the math task it holds `answer`, the gold answer, and `task_id` |
| the `field_rollouts` column, when the task names it | a list of `{output, reward, round}` objects. `output` is a completion sampled from a model, `reward` is the reward it received, and `round` identifies the batch it came from |
| the `field_sft` column, when the task names it | a list of `{output, round}` objects. Each `output` is a reference trace |

- A row can have an empty list in either column. Every column is present on every row.
- Your code may filter and order the train data however it likes: drop rows, rollouts or traces, and choose the order they are trained on. The `round` of each rollout and trace is there for this, for example to keep only some rounds or to train on them round by round. Filtering and ordering use only the train file given to the job ([Policy](miner.md#policy)).
- A rollout's `output` is the model's full text, including its reasoning block.
- Rollouts and traces can be longer than the evaluation cap of 32,768 new tokens and longer than the model's context window.
- The math task's reward function grades with `math-verify`. To run it, or to grade your own rollouts, your image needs `math-verify==0.9.0`.

### Environment variables

| Variable | Set on | Meaning |
| --- | --- | --- |
| `USE_KL` | KL-regularised instruct tasks | `1`. Scoring adds a KL term to the loss (see [Scoring](#scoring)) |
| `KL_COEF` | with `USE_KL` | the coefficient of that KL term |
| `WANDB_MODE` | every task | `offline` |
| `WANDB_DIR`, `WANDB_CACHE_DIR`, `WANDB_ARTIFACT_DIR`, `WANDB_DATA_DIR`, `WANDB_CONFIG_DIR` | every task | `/app/checkpoints/wandb_logs/{task_id}_{hotkey}` |

The tasks of rounds 1-3 carry no KL term. The big instruct task may carry one.

### GPUs

The GPU count follows the task's effective size: the model's parameter count, times 3 on DPO, times 2 on GRPO, and times 2 again on a KL-regularised task. The continuous task and the round-3 classification task have a fixed count instead.

| Effective size | GPUs |
| --- | --- |
| up to 4B | 1 |
| above 4B, up to 12B | 2 |
| above 12B, up to 40B | 4 |
| above 40B | 8 |
| the continuous task, any size | 2 |
| the round-3 classification task | 2 |

Source: [`get_tournament_gpu_requirement`](../validator/tournament/gpu_requirements.py).

## Output contract

Write the model to your output directory ([Paths](miner.md#paths)). The trainer uploads it as follows.

| Upload rule | Detail |
| --- | --- |
| What is uploaded | the output directory. If a direct subfolder holds a `.safetensors` file, that subfolder is uploaded in its place |
| Not uploaded | at the top level of what is uploaded: `trainer_state.json`, `training_args.bin`, `optimizer.pt`, `optimizer.bin`, `scheduler.pt`, `scaler.pt`, `rng_state*.pth` |

Source: [`trainer/containers/uploader.py`](../trainer/containers/uploader.py).

| Rule | Detail |
| --- | --- |
| Form | a full model, or a LoRA adapter with its `adapter_config.json` |
| Loading | with `trust_remote_code` off |
| Architecture | a full model keeps the task model's architecture fields |
| Context window | a full model's `max_position_embeddings` is not below the task model's |

Source: [`model_is_a_finetune`](../validator/evaluation/model_checks.py).

A full model that fails the architecture or context-window rule is not a fine-tune of the task model. It gets no valid result.

<details>
<summary>Architecture fields compared</summary>

`architectures`, `hidden_size`, `n_layer`, `intermediate_size`, `head_dim`, `hidden_act`, `model_type`, `num_hidden_layers`, `num_attention_heads`, `num_key_value_heads`. A field is compared when the task model's config sets it.

</details>

## Scoring

Each model is scored on the task's held-out split. Evaluation uses the task model's tokenizer.

| Task type | Score | Better |
| --- | --- | --- |
| `InstructTextTask` | cross-entropy loss on the output tokens | lower |
| `InstructTextTask` with `USE_KL` | that loss plus `KL_COEF` x the KL divergence of your model from the task model, averaged over the same tokens | lower |
| `ChatTask` | cross-entropy loss on the assistant turns | lower |
| `DpoTask` | DPO loss over the held-out pairs | lower |
| `GrpoTask` | the weighted mean reward of the task's reward functions over the model's own completions (see [How GRPO is scored](#how-grpo-is-scored)) | higher |

Source: [`validator/evaluation/evaluators/`](../validator/evaluation/evaluators/), [`calculate_miner_ranking_and_scores`](../validator/scoring/tasks.py).

- Entries on a task are ranked by this score.
- An entry with no model, a failed evaluation, or a model that is not a fine-tune has no valid result.
- On the continuous task the tokenizer and chat template are those of `Qwen/Qwen3-8B-Base`. On the classification task the tokenizer is that of `Qwen/Qwen3-8B-Base`.
- Which evaluation failures are scored and which are retried is in [Whose fault an evaluation failure is](../validator/evaluation/README.md#whose-fault-an-evaluation-failure-is).

### How GRPO is scored

No task in [Rounds](#rounds) or [The boss round](#the-boss-round) is a GRPO task. This section applies to any `GrpoTask` your code is given.

Each model is scored on its own, with no other model or reference in the calculation. A submission may be a LoRA adapter or full weights; an adapter is merged into the task model before it is served. Weights the evaluation cannot load (a tensor of the task model missing or misshaped, or a value that is not finite) give no valid result.

- For every held-out prompt the model generates four completions.
- A completion stops, and scores 0, once the same 48-token sequence has appeared 10 times in its output; occurrences may overlap.
- Completions not finished within the evaluation time limit score as incorrect.
- Each other completion is graded by the task's reward functions. The completion's score is the weighted mean of the functions' rewards, each reward first clipped to [0, 1].
- A model's score is the mean of the completion scores over all prompts. A prompt's result for the [crown](#the-crown) is the mean of its four completion scores.

Generation settings:

| Setting | Value |
| --- | --- |
| System message | the dataset type's `system_prompt`, when the task has one |
| Thinking | on |
| Temperature | 1.0 |
| `top_p` | 0.95 |
| `top_k` | 20 |
| New tokens per completion | at most 32,768, reasoning included |

- The reward functions see the text after the completion's last `</think>`, or the whole completion when it has none. A completion cut off before its reasoning ends is therefore graded on everything it wrote.
- On the math task the graded answer is the last `\boxed{}` in that text.
- The same prompts are used for every model on a task.

## The crown

The crown rule is in [The boss and the crown](miner.md#the-boss-and-the-crown). This table says what a win is on a text task and which value the two sides are compared on.

| Task | Compared on | Win |
| --- | --- | --- |
| Instruct (the classification task included), continuous, DPO | the [task score](#scoring) | a score at least 1% better, and a pass on the [paired per-example test](../validator/tournament/README.md#the-paired-per-example-test) against the boss |
| GRPO, on any `GrpoTask` | the [task score](#scoring) | a score at least one point (0.01) higher, and a 99% lower bound above zero on the paired per-prompt results |

- On instruct, continuous and DPO, the paired test only decides whether a result is a win. A result that is not a win is placed on the score alone, whether the test was failed or the per-example losses could not be paired.
- On GRPO, the lower bound is a paired bootstrap over prompts of the gap in per-prompt results. A result that is not a win is beyond the allowance only when the boss clears that same bar against the challenger: a score at least one point higher and a 99% lower bound above zero. If the per-prompt results of the two sides cannot be compared, the allowance is two points of score.

Source: [`TEXT_CROWN_WIN_MARGIN`](../validator/tournament/constants.py), [`crown.py: text_head_to_head`, `grpo_head_to_head`](../validator/tournament/crown.py).

## Local testing

Three scripts in `ops/examples/training` run one task each through the downloader, your trainer image and the uploader:

```bash
./ops/examples/training/run_instruct_task.sh
./ops/examples/training/run_dpo_task.sh
./ops/examples/training/run_grpo_task.sh
```

Each script builds `ops/docker/standalone-text-trainer.dockerfile` from the current directory. This repository does not contain that file: it comes from your repository. The script also builds the downloader and uploader images, which this repository does contain. Run it from the root of a checkout of this repository with your repository's files copied in. The script does not look under `dockerfiles/`. Set the task values and credentials at the top of the script first.

## Checklist

- [ ] Your repository holds `ops/docker/standalone-text-trainer.dockerfile` at your pinned commit.
- [ ] The entrypoint accepts the shared arguments and the four text arguments.
- [ ] All four task types are handled: `InstructTextTask`, `ChatTask`, `DpoTask`, `GrpoTask`.
- [ ] On `GrpoTask`, the extra column is read, and so are the rollouts and traces columns when the dataset type names them.
- [ ] The train split is read from `/cache/datasets/{task_id}_train_data.json`, with no download.
- [ ] The model is in your output directory before the deadline.
- [ ] A full model keeps the task model's architecture and context window.
- [ ] The repository meets the shared rules in [Training repository](miner.md#training-repository) and [Fair play and review](miner.md#fair-play-and-review).

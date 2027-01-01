# Synthetic tasks

Creation of synthetic tasks and their training-hours budgets.

## Contents

| Path | Purpose |
| --- | --- |
| `scheduler.py` | Creates synthetic instruct, DPO, GRPO and compression tasks, and computes training hours. |
| `diffusion.py` | Creates synthetic image tasks. |
| `constants.py` | Synthetic generation constants. |
| `concepts.py`, `image_synth_concepts.json` | Locked-concept synthetic image tasks: LLM templates, creative briefs, render prompts and short captions, with held-out test contexts. |

## Compression task hours

At creation a compression task gets a flat budget from `quant_flat_hours` in `scheduler.py`. After model prep, `quant_hours_after_prep` recomputes it with `quant_training_hours` from the measured stats when they are usable. The constants are in `validator/tasks/datasets/constants.py`.

## Affine GRPO task

`create_affine_grpo_task` makes a GRPO task from the content service's latest Affine build (`GET_AFFINE_GRPO_DATA_ENDPOINT`), or from build `AFFINE_GRPO_PINNED_BUILD_ID` when that is set (`constants.py`). Round 3 of a text tournament creates it when the round starts (`create_text_round_grpo_task` in `validator/tournament/task_creator.py`).

- Source: the content service's crawler makes the builds, and only with `ENABLE_AFFINE_ROLLOUTS_WORKER` on in its config (it is off by default). With it off no new build is made, so the latest build turns stale and is then refused, unless it is pinned.
- Model: always `AFFINE_GRPO_MODEL_ID` (`validator/tournament/constants.py`), trained on a fixed 2x H100 (`validator/tournament/gpu_requirements.py`). No YaRN, no augmentation.
- Data: the build's train and test files as a given split. Train rows carry `prompt`, `extra` (a JSON string with the gold `answer`), `rollouts` and `sft`; test rows carry `prompt` and `extra` only. The test file is the pool of eligible test prompts (Affine's active pool minus every prompt in the train file); prep draws the task's test set from it ([`../datasets/README.md`](../datasets/README.md#grpo-rollout-columns)). Prep writes `extra` as `extra_data` in both files, and the task (and so the miner's dataset type) names `extra_data` from then on.
- `ds`: the build's label as the content service gives it, `affine-grpo:<round>:b<n_batches>:build<build_id>`. It is the task's record of which build it came from; nothing parses it.
- Grading: the math answer reward function (`validator/tasks/rewards/math_answer.py`), weight 1.0, with Affine's instruction as the system prompt.
- Hours: `get_grpo_training_hours` for the model's size.
- Pinned build: while `AFFINE_GRPO_PINNED_BUILD_ID` is set (build 8, `affine-grpo:r000286:b104:build8`, since Affine finished their run in December 2026), every task asks for that build by id and is refused if the answer is another build. A pinned build is never stale and never refused for its age; the size floors and the prep-failure limit still apply. Set it to `None` to follow the latest build again, and turn the content service's worker back on with it.
- Freshness (unpinned): a build's `checked_at` is the last time the content service confirmed it is still the newest build possible. A build checked within `AFFINE_GRPO_MAX_CHECK_AGE_HOURS` is fresh. One checked longer ago but within `AFFINE_GRPO_MAX_STALE_DAYS` is stale and still used: a warning is logged on each use and a Discord alert is sent once per build, after its task is stored.
- Refused: a build checked over `AFFINE_GRPO_MAX_STALE_DAYS` ago, a build that cannot be fetched, or one with fewer than `AFFINE_GRPO_MIN_TEST_PROMPTS` eligible test prompts (one full test sample, `GRPO_ROLLOUT_TEST_SAMPLE_ROWS`) or `AFFINE_GRPO_MIN_MIXED_REWARD_PROMPTS` mixed-reward prompts (`constants.py`). A build whose tasks created in the last `AFFINE_GRPO_PREP_FAILURE_WINDOW_DAYS` days have already failed prep `AFFINE_GRPO_MAX_PREP_FAILURES_PER_BUILD` times is refused too: a task cannot be redrawn, so a new one from that build would be the same task. Creation raises, so the round holds and retries every cycle. Every failure to create the task holds it the same way, a refusal or not: the content service call, the model-size lookup, storing the task or its build record. Each sends a Discord hold alert, at most every `AFFINE_GRPO_HOLD_ALERT_INTERVAL_HOURS` per build and kind of failure (the exception's type), so a failure repeating every cycle alerts once and a different one alerts at once. A build locked out by its prep failures gets an alert of its own, once per build, naming the build and its failure count and saying round 3 waits until those failures age out of the window or a newer build is used; it stands for the refusal's first hold alert. When a task is created after a hold was alerted, a Discord message says so and the hold state is cleared, so the next failure alerts at once. An alert that fails to send is tried again on the next retry. A failed alert never stops creation. Within one call only a network or HTTP error is retried.
- Record: each task's build, its `built_at` and `checked_at`, its check age and whether it was stale are stored in `affine_grpo_task_builds`. Train and test always come from the same build. The build's urls are presigned and are never logged.

## Verifiable maths GRPO task

`create_verifiable_grpo_task` makes a GRPO task from the content service's latest verifiable maths build (`GET_VERIFIABLE_GRPO_DATA_ENDPOINT`), or from build `VERIFIABLE_GRPO_PINNED_BUILD_ID` when that is set (`constants.py`). Round 3 of a text tournament plays it in place of the Affine GRPO task when the tournament's coin draws it ([text round 3](../../tournament/README.md)).

- Source: the content service's verifiable GRPO worker collects maths prompts with gold answers from many Hugging Face datasets and makes the builds. Rows whose question carries answer options are dropped there; this task is maths only.
- Model, hours, GPUs and evaluation: the Affine GRPO task's (`AFFINE_GRPO_MODEL_ID`, `get_grpo_training_hours`, a fixed 2x H100, absolute scoring on 500 test prompts with four completions each). No YaRN, no augmentation.
- Data: the build's train and test files (JSON lines) as a given split. Each row is `{prompt, answer, source, row_id}`, `answer` a string or a list of parts. Prep checks each file's sha256 against the build, then writes `answer` as the JSON string `{"answer": ...}` (`write_verifiable_rows` in `../datasets/verifiable_grpo_data.py`), which becomes `extra_data`. Prep draws the task's test set from the test file as for the Affine task.
- `ds`: the build's label as the content service gives it (never a url).
- Grading: the verifiable maths reward (`verifiable_math_reward_function`, `validator/tasks/rewards/verifiable_math.py`), weight 1.0, with `VERIFIABLE_GRPO_SYSTEM_PROMPT`. The reward is what marks the task as verifiable to prep and as absolutely scored to the evaluator (`is_verifiable_grpo_task`, `grpo_requires_absolute_scoring` in `../models.py`); the evaluator's gold self-test boxes a list gold as one box of its parts separated by commas.
- Freshness: a build checked within `VERIFIABLE_GRPO_MAX_CHECK_AGE_HOURS` is fresh; one checked longer ago but within `VERIFIABLE_GRPO_MAX_STALE_DAYS` is used with a warning and one Discord alert per build. A pinned build is never stale.
- Refused: a build checked over `VERIFIABLE_GRPO_MAX_STALE_DAYS` ago, one of another kind than `VERIFIABLE_GRPO_BUILD_KIND`, one under `VERIFIABLE_GRPO_MIN_TEST_PROMPTS` test or `VERIFIABLE_GRPO_MIN_TRAIN_ROWS` train prompts, one over `MAXIMUM_DATASET_ROWS` with its test sample, one whose tasks failed prep `VERIFIABLE_GRPO_MAX_PREP_FAILURES_PER_BUILD` times in the last `VERIFIABLE_GRPO_PREP_FAILURE_WINDOW_DAYS` days, and any failure to fetch the build. Creation then raises and round 3 plays the Affine task. Within one call only a network or HTTP error is retried.
- Record: each task's build, its `built_at` and `checked_at`, its check age and whether it was stale are stored in `verifiable_grpo_task_builds`. Prep fetches the build again by that id, and replacement reads it to keep the task's kind. The build's urls are presigned and are never logged.

## See also

- [What your code receives](../../../docs/miner_compression.md#what-your-code-receives): the budget as a miner sees it.
- [Validator tournament](../../tournament/README.md): crown rule, seeds, orchestration.

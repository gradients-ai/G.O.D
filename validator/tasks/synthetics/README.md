# Synthetic tasks

Creation of synthetic tasks and their training-hours budgets.

## Contents

| Path | Purpose |
| --- | --- |
| `scheduler.py` | Creates synthetic instruct, DPO, GRPO and compression tasks, and computes training hours. |
| `diffusion.py` | Creates synthetic image tasks. |
| `constants.py` | Synthetic generation constants. |
| `example_prompts.json` | Example prompts for synthetic generation. |
| `image_synth_prompts.json` | Prompt data for synthetic image tasks. |

## Compression task hours

At creation a compression task gets a flat budget from `quant_flat_hours` in `scheduler.py`. After model prep, `quant_hours_after_prep` recomputes it with `quant_training_hours` from the measured stats when they are usable. The constants are in `validator/tasks/datasets/constants.py`.

## Affine GRPO task

`create_affine_grpo_task` makes a GRPO task from the content service's latest Affine build (`GET_AFFINE_GRPO_DATA_ENDPOINT`). Nothing schedules it yet.

- Model: always `AFFINE_GRPO_MODEL_ID` (`validator/tournament/constants.py`), trained on a fixed 2x H100 (`validator/tournament/gpu_requirements.py`). No YaRN, no augmentation.
- Data: the build's train and test files as a given split. Train rows carry `prompt`, `extra` (a JSON string with the gold `answer`), `rollouts` and `sft`; test rows carry `prompt` and `extra` only. The test file is the pool of eligible test prompts (Affine's active pool minus every prompt in the train file); prep draws the task's test set from it ([`../datasets/README.md`](../datasets/README.md#grpo-rollout-columns)). Prep writes `extra` as `extra_data` in both files, and the task (and so the miner's dataset type) names `extra_data` from then on.
- `ds`: the build's label as the content service gives it, `affine-grpo:<round>:b<n_batches>:build<build_id>`. It is the task's record of which build it came from; nothing parses it.
- Grading: the math answer reward function (`validator/tasks/rewards/math_answer.py`), weight 1.0, with Affine's instruction as the system prompt.
- Hours: `get_grpo_training_hours` for the model's size.
- Refused: a build whose `checked_at` (the last time the content service confirmed it is still the newest build possible) is older than `AFFINE_GRPO_MAX_CHECK_AGE_HOURS`, or with fewer than `AFFINE_GRPO_MIN_TEST_PROMPTS` eligible test prompts (one full test sample, `GRPO_ROLLOUT_TEST_SAMPLE_ROWS`) or `AFFINE_GRPO_MIN_MIXED_REWARD_PROMPTS` mixed-reward prompts (`constants.py`). The build's urls are presigned and are never logged.

## See also

- [What your code receives](../../../docs/miner_compression.md#what-your-code-receives): the budget as a miner sees it.
- [Validator tournament](../../tournament/README.md): crown rule, seeds, orchestration.

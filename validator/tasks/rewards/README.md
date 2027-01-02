# Task rewards

Reward functions for GRPO tasks.

## Contents

| Path | Purpose |
| --- | --- |
| `affine.py` | Affine-style reward functions. |
| `code_tests.py` | Code tests reward: the last fenced code block of the text after the last `</think>` run on the row's stdin/stdout tests (extra data `tests`) in a sandbox (empty environment, limits, no network where `unshare` works), 1.0 only if every test passes. `SIDE_CODE_REQUIRE_ISOLATION=1` (set by the code grader) makes it raise unless programs have no network, from their own namespace or the grader's `--network none` container; `SIDE_CODE_PARALLEL` sets how many programs one call runs at once. |
| `if_checks.py` | Instruction-following reward (the IFEval gate; the side tournament's IF stage grades with it through `answer_rules.py`): 1.0 only if the text after the last `</think>` satisfies every constraint of the row (extra data `instruction_ids`, `kwargs`; IFEval / IFTrain ids) and passes a minimum-content check. `validate_if_rows` raises on an unknown constraint id or bad kwargs when a question set is built; the IFEval gate uses the same checks. |
| `answer_rules.py` | The Cascade round 1 reward (IF stage and MCQ term): `answer_rules_reward` holds the unchanged sources of `if_constraints_reward` and `mmlu_pro_reward` and its own `own:` checks. Rules only: the IF grade; a letter without rules: the MMLU-Pro grade; an answer with rules: 1 when the answer is right and every rule holds, the row's `answer_only` when only the answer is right, else 0. |
| `stage_rules.py` | The Cascade round 2 (maths) and final (code) rewards: `math_rules_reward` and `code_rules_reward` each hold the unchanged source of the stage grader (`math_boxed_answer_reward`, `code_tests_reward`) and of `answer_rules_reward`. A row without `instruction_ids` gets the stage grader's score unchanged; a ruled row gets 1 when the grader gives 1 and every rule holds, its `answer_only` (0.5) when only the grader's 1, else 0. Code rules read the one ```python block's text and the prose outside it; the tests decide the answer. Every check is linear in the reply. |
| `ifbench_checks.py` | IFBench reward (the Cascade crown's IFBench benchmark): a stdlib port of IFBench's verifiers, 1.0 only if the text after the last `</think>` satisfies every constraint of the row (extra data `instruction_ids`, `kwargs`; IFBench test ids but `words:start_verb`). |
| `functions.py` | Reward function validation and restricted execution. |
| `math_answer.py` | Math answer reward: the last balanced `\boxed{}` of the text after the last `</think>` (the whole completion when there is none) against the gold answer in the row's extra data. |
| `manual.py` | Built-in reward functions, such as length, format and vocabulary rewards. |
| `templates.py` | Reward templates. Parameters are sampled at task creation, so every miner receives the same function. |

# Task rewards

Reward functions for GRPO tasks.

## Contents

| Path | Purpose |
| --- | --- |
| `affine.py` | Affine-style reward functions. |
| `code_tests.py` | Code tests reward: the last fenced code block of the text after the last `</think>` run on the row's stdin/stdout tests (extra data `tests`) in a sandbox (empty environment, limits, no network where `unshare` works), 1.0 only if every test passes. `SIDE_CODE_REQUIRE_ISOLATION=1` makes it raise unless programs have no network; `SIDE_CODE_PARALLEL` sets how many programs one call runs at once. |
| `functions.py` | Reward function validation and restricted execution. |
| `math_answer.py` | Math answer reward: the last balanced `\boxed{}` of the text after the last `</think>` (the whole completion when there is none) against the gold answer in the row's extra data. |
| `manual.py` | Built-in reward functions, such as length, format and vocabulary rewards. |
| `templates.py` | Reward templates. Parameters are sampled at task creation, so every miner receives the same function. |

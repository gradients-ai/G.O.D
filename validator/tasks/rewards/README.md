# Task rewards

Reward functions for GRPO tasks.

## Contents

| Path | Purpose |
| --- | --- |
| `affine.py` | Affine-style reward functions. |
| `functions.py` | Reward function validation and restricted execution. |
| `math_answer.py` | Math answer reward: the last balanced `\boxed{}` of the text after the last `</think>` (the whole completion when there is none) against the gold answer in the row's extra data. |
| `manual.py` | Built-in reward functions, such as length, format and vocabulary rewards. |
| `templates.py` | Reward templates. Parameters are sampled at task creation, so every miner receives the same function. |

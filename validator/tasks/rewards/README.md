# Task rewards

Reward functions for GRPO tasks.

## Contents

| Path | Purpose |
| --- | --- |
| `affine.py` | Affine-style reward functions. |
| `functions.py` | Reward function validation and restricted execution. |
| `math_answer.py` | Math answer reward: the last balanced `\boxed{}` of the text after the last `</think>` (the whole completion when there is none) against the gold answer in the row's extra data. |
| `manual.py` | Built-in reward functions, such as length, format and vocabulary rewards. |
| `verifiable_math.py` | Verifiable maths reward for GRPO tasks from maths datasets with gold answers: the math answer reward's box rule hardened against gaming (unfinished reasoning, shotgun and false-identity boxes, inputs too costly for sympy), multi-part golds, and a format credit (`VERIFIABLE_MATH_FORMAT_CREDIT`) for one wrong box that parses. |
| `templates.py` | Reward templates. Parameters are sampled at task creation, so every miner receives the same function. |

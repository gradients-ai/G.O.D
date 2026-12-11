"""
Baseline reward probe for GRPO model prep: each task reward function scored on a few base-model completions.

A function that accepts extra_data gets each probed row's extra data, parsed from JSON as the evaluator parses it, so a
function that grades against a per-row answer sees that answer. A function that fails scores 0.0: the probe never
fails prep. Needs no torch, so it is testable on its own.
"""

import inspect
import json
import re

import numpy as np


# The column prep writes a GRPO task's extra column to (STANDARD_GRPO_EXTRA_COLUMN on the validator).
GRPO_EXTRA_DATA_COLUMN = "extra_data"


def row_extra_data(record: dict):
    """A row's extra data: the parsed JSON object when it is a JSON string, else the value as it is (None when absent)."""
    value = record.get(GRPO_EXTRA_DATA_COLUMN)
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def _accepts_extra_data(func) -> bool:
    try:
        return "extra_data" in inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False


def baseline_reward_scores(reward_functions, completions: list[str], extra_data: list) -> dict[str, float]:
    """Mean score of each reward function over completions; extra_data[i] belongs to completions[i]."""
    reward_scores: dict[str, float] = {}
    has_extra_data = any(item is not None for item in extra_data)
    for rf in reward_functions:
        if isinstance(rf, dict):
            func_code = rf.get("reward_func")
        else:
            func_code = rf.reward_func if hasattr(rf, "reward_func") else str(rf)
        # Extract function name from source for clean keys
        name_match = re.match(r"def\s+(\w+)", func_code.strip()) if func_code else None
        fallback_name = name_match.group(1) if name_match else func_code[:30]
        try:
            namespace: dict = {}
            exec(func_code, namespace)  # noqa: S102
            callables = [(k, v) for k, v in namespace.items() if callable(v) and k != "__builtins__"]
            if not callables:
                print(f"Warning: reward function code defined no callables: {func_code[:80]}", flush=True)
                reward_scores[fallback_name] = 0.0
                continue
            func_name, func = callables[0]
            if has_extra_data and _accepts_extra_data(func):
                scores = func(completions, extra_data=extra_data)
            else:
                scores = func(completions)
            reward_scores[func_name] = float(np.mean(scores))
        except Exception as exc:
            print(f"Warning: reward function {fallback_name} failed: {exc}", flush=True)
            reward_scores[fallback_name] = 0.0
    return reward_scores

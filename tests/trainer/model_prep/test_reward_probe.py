"""The GRPO baseline reward probe hands each row's extra data to reward functions that accept it."""

import json

import pytest

from trainer.model_prep.reward_probe import baseline_reward_scores
from trainer.model_prep.reward_probe import row_extra_data
from validator.tasks.rewards.math_answer import math_answer_reward_function


MATCHES_ANSWER = """def matches_answer(completions, extra_data=None, **kwargs):
    return [1.0 if extra and extra.get("answer") in text else 0.0 for text, extra in zip(completions, extra_data or [])]
"""
NO_EXTRA = """def length_cap(completions, **kwargs):
    return [min(len(text) / 10, 1.0) for text in completions]
"""
EXTRA_REQUIRED = """def needs_extra(completions, extra_data=None, **kwargs):
    assert extra_data is None, "called with extra data"
    return [0.5 for _ in completions]
"""
RAISES = """def broken(completions, **kwargs):
    raise RuntimeError("boom")
"""


def test_row_extra_data_parses_json_strings():
    assert row_extra_data({"extra_data": json.dumps({"answer": "4"})}) == {"answer": "4"}
    assert row_extra_data({"extra_data": {"answer": "4"}}) == {"answer": "4"}
    assert row_extra_data({"extra_data": "not json"}) == "not json"
    assert row_extra_data({"prompt": "p"}) is None


def test_extra_data_reaches_functions_that_accept_it():
    completions = ["the answer is 4", "the answer is 5"]
    extra_data = [{"answer": "4"}, {"answer": "4"}]
    scores = baseline_reward_scores([{"reward_func": MATCHES_ANSWER}, {"reward_func": NO_EXTRA}], completions, extra_data)
    assert scores == {"matches_answer": 0.5, "length_cap": 1.0}


def test_rows_without_extra_data_call_functions_as_before():
    scores = baseline_reward_scores([{"reward_func": EXTRA_REQUIRED}], ["a", "b"], [None, None])
    assert scores == {"needs_extra": 0.5}


def test_a_failing_function_scores_zero():
    assert baseline_reward_scores([{"reward_func": RAISES}], ["a"], [None]) == {"broken": 0.0}


def test_math_answer_reward_function_is_graded_against_the_rows_answers():
    pytest.importorskip("math_verify", reason="the math answer reward function needs math-verify")
    rf = math_answer_reward_function()
    completions = ["so \\boxed{\\frac{1}{2}}", "\\boxed{3}"]
    extra_data = [row_extra_data({"extra_data": json.dumps({"answer": "0.5"})}), {"answer": "4"}]
    assert baseline_reward_scores([rf], completions, extra_data) == {"math_boxed_answer_reward": 0.5}

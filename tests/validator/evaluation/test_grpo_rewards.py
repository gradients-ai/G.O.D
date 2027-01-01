import ast
import time
from pathlib import Path

import pytest

from core.models.reward_models import RewardFunction
from validator.evaluation import grpo_rewards
from validator.evaluation.grpo_rewards import GradingChunk
from validator.evaluation.grpo_rewards import RewardFunctionFailed
from validator.evaluation.grpo_rewards import build_trl_reward_wrappers
from validator.evaluation.grpo_rewards import call_reward_function_with_kwargs
from validator.evaluation.grpo_rewards import grade_chunk
from validator.evaluation.grpo_rewards import grade_in_workers
from validator.evaluation.grpo_rewards import load_reward_functions
from validator.evaluation.grpo_rewards import parse_extra_data
from validator.evaluation.grpo_scoring import aggregate
from validator.evaluation.grpo_scoring import normalised_weights
from validator.tasks.datasets.constants import STANDARD_GRPO_EXTRA_COLUMN
from validator.tasks.rewards.functions import supports_extra_data
from validator.tasks.rewards.functions import validate_reward_function


REPO_ROOT = Path(__file__).resolve().parents[3]

LENGTH_FN = """def length_reward(completions, **kwargs):
    return [min(len(c), 10) / 10 for c in completions]
"""
# Records whether it saw extra data, by answering 1.0 only when the row's answer is in the completion.
ANSWER_FN = """def answer_reward(completions, extra_data=None, **kwargs):
    import json
    extra = extra_data or [None] * len(completions)
    scores = []
    for completion, item in zip(completions, extra):
        if isinstance(item, str):
            item = json.loads(item)
        scores.append(1.0 if isinstance(item, dict) and item.get("answer") in completion else 0.0)
    return scores
"""
# Fails if extra data were ever passed: it has no extra_data parameter and no **kwargs.
COMPLETIONS_ONLY_FN = """def constant_reward(completions):
    return [0.5 for _ in completions]
"""
RAISING_FN = """def raising_reward(completions, **kwargs):
    raise RuntimeError("bug in the customer's function")
"""
SHORT_FN = """def short_reward(completions, **kwargs):
    return [1.0]
"""
NAN_FN = """def nan_reward(completions, **kwargs):
    return [float("nan") for _ in completions]
"""
# Uses a signal-based timeout, as math-verify does: only works in a process's main thread.
SIGNAL_FN = """def signal_reward(completions, **kwargs):
    import signal
    previous = signal.signal(signal.SIGALRM, lambda *args: None)
    signal.signal(signal.SIGALRM, previous)
    return [1.0 for _ in completions]
"""

SAMPLE_ROWS = [{"prompt": "What is 2+2?", STANDARD_GRPO_EXTRA_COLUMN: '{"answer": "4"}'}]


def _rf(source: str, weight: float) -> RewardFunction:
    return RewardFunction(reward_func=source, reward_weight=weight)


def test_weighted_sum_over_several_functions():
    loaded = load_reward_functions([_rf(LENGTH_FN, 0.25), _rf(ANSWER_FN, 0.75)], SAMPLE_ROWS)
    chunk = GradingChunk(completions=[["the answer is 4", "five"]], extra_data=[{"answer": "4"}])

    raw = grade_chunk(loaded, chunk)
    score = aggregate(raw, [f.name for f in loaded], [f.weight for f in loaded])

    assert raw == [[[1.0, 1.0], [0.4, 0.0]]]
    # Sample scores 0.25*1 + 0.75*1 = 1.0 and 0.25*0.4 + 0.75*0 = 0.1.
    assert score.eval_loss == pytest.approx((1.0 + 0.1) / 2)
    assert score.final_raw_rewards == {"reward_func_0_weight_0.25": pytest.approx(0.7), "reward_func_1_weight_0.75": 0.5}
    assert sum(score.final_weighted_rewards.values()) == pytest.approx(score.eval_loss)


def test_extra_data_reaches_only_functions_that_accept_it():
    loaded = load_reward_functions([_rf(ANSWER_FN, 0.5), _rf(COMPLETIONS_ONLY_FN, 0.5)], SAMPLE_ROWS)
    assert [f.supports_extra for f in loaded] == [True, False]

    raw = grade_chunk(loaded, GradingChunk(completions=[["4"], ["no"]], extra_data=[{"answer": "4"}, {"answer": "7"}]))

    assert raw == [[[1.0, 0.5]], [[0.0, 0.5]]]


def test_without_an_extra_column_no_function_gets_extra_data():
    loaded = load_reward_functions([_rf(ANSWER_FN, 1.0)], None)

    raw = grade_chunk(loaded, GradingChunk(completions=[["4"]], extra_data=None))

    assert raw == [[[0.0]]]


@pytest.mark.parametrize(
    "source,message",
    [
        (RAISING_FN, "raised RuntimeError: bug in the customer's function"),
        (SHORT_FN, "returned 1 values"),
        (NAN_FN, "non-finite"),
    ],
)
def test_a_failing_function_fails_the_grading_instead_of_scoring_zero(source, message):
    # A function that misbehaves only on real completions: validated as a well-behaved one, then swapped in.
    loaded = load_reward_functions([_rf(LENGTH_FN, 1.0)], None)
    namespace: dict = {}
    exec(source, namespace)
    loaded[0] = loaded[0].model_copy(update={"func": next(v for v in namespace.values() if callable(v))})

    with pytest.raises(RewardFunctionFailed, match=message):
        grade_chunk(loaded, GradingChunk(completions=[["a", "b"]], extra_data=None))


BOOL_FN = """def bool_reward(completions, **kwargs):
    return ["4" in c for c in completions]
"""


def test_bool_rewards_are_numbers_as_validation_accepts_them():
    # validate_reward_function accepts any numbers.Number, bools included, so grading must too.
    loaded = load_reward_functions([_rf(BOOL_FN, 1.0)], SAMPLE_ROWS)

    raw = grade_chunk(loaded, GradingChunk(completions=[["it is 4", "five"]], extra_data=None))

    assert raw == [[[1.0], [0.0]]]
    assert all(type(reward) is float for reward in raw[0][0] + raw[0][1])


def test_an_invalid_function_is_refused_at_load():
    with pytest.raises(ValueError, match="Invalid reward function"):
        load_reward_functions([_rf(RAISING_FN, 1.0)], SAMPLE_ROWS)


def test_extra_data_is_parsed_from_json_and_bad_json_is_kept():
    assert parse_extra_data(['{"answer": "4"}', "not json", {"answer": "5"}, None]) == [
        {"answer": "4"},
        "not json",
        {"answer": "5"},
        None,
    ]


def test_grading_in_worker_processes_matches_inline_and_runs_in_their_main_thread():
    functions = [_rf(ANSWER_FN, 0.5), _rf(SIGNAL_FN, 0.5)]
    chunks = [
        GradingChunk(completions=[["4", "x"], ["7"]], extra_data=[{"answer": "4"}, {"answer": "7"}]),
        GradingChunk(completions=[["9"]], extra_data=[{"answer": "8"}]),
    ]

    inline = grade_in_workers(functions, SAMPLE_ROWS, chunks, processes=0)
    in_workers = grade_in_workers(functions, SAMPLE_ROWS, chunks, processes=2)

    assert inline == in_workers == [[[1.0, 1.0], [0.0, 1.0]], [[1.0, 1.0]], [[0.0, 1.0]]]


@pytest.mark.parametrize("processes", [0, 2])
def test_grading_progress_ends_at_the_total(monkeypatch, processes):
    lines = []
    monkeypatch.setattr(grpo_rewards.logger, "info", lines.append)
    chunks = [GradingChunk(completions=[["4"]], extra_data=[{"answer": "4"}]) for _ in range(3)]

    grade_in_workers([_rf(ANSWER_FN, 1.0)], SAMPLE_ROWS, chunks, processes=processes)

    progress = [line for line in lines if line.startswith("Eval progress [grpo grading]")]
    assert progress[0].startswith("Eval progress [grpo grading]: 0/3 ")
    assert progress[-1].startswith("Eval progress [grpo grading]: 3/3 (100.0%)")
    assert sum("3/3" in line for line in progress) == 1


def test_a_function_raising_in_a_worker_fails_the_grading():
    functions = [_rf(LENGTH_FN.replace("min(len(c), 10) / 10", "1 / (len(c) - 1)"), 1.0)]

    with pytest.raises(RewardFunctionFailed, match="ZeroDivisionError"):
        grade_in_workers(functions, None, [GradingChunk(completions=[["a"]])], processes=1)


DYING_FN = """def dying_reward(completions, **kwargs):
    import os
    if any(c == "die" for c in completions):
        os._exit(1)
    return [1.0 for _ in completions]
"""
SLEEPING_FN = """def sleeping_reward(completions, **kwargs):
    import time
    if any(c == "sleep" for c in completions):
        time.sleep(120)
    return [1.0 for _ in completions]
"""


def test_a_worker_that_dies_fails_the_grading_instead_of_hanging():
    with pytest.raises(grpo_rewards.GradingFailed, match="died or could not start"):
        grade_in_workers([_rf(DYING_FN, 1.0)], None, [GradingChunk(completions=[["die"]])], processes=1, timeout_seconds=60)


def test_a_worker_whose_initializer_raises_fails_the_grading_instead_of_hanging():
    # Each worker validates the functions in its initializer; this one cannot import its library there.
    invalid = [_rf("def broken(completions, **kwargs):\n    import not_a_module\n    return []\n", 1.0)]
    with pytest.raises(grpo_rewards.GradingFailed, match="died or could not start"):
        grade_in_workers(invalid, None, [GradingChunk(completions=[["a"]])], processes=1, timeout_seconds=60)


def test_grading_past_its_wall_clock_bound_kills_the_workers_and_fails():
    started = time.monotonic()
    chunks = [GradingChunk(completions=[["sleep"]]), GradingChunk(completions=[["a"]])]

    with pytest.raises(grpo_rewards.GradingFailed, match="ran past 3 s"):
        grade_in_workers([_rf(SLEEPING_FN, 1.0)], None, chunks, processes=2, timeout_seconds=3)

    assert time.monotonic() - started < 30


# ---- The TRL wrappers evaluators/grpo.py builds through the lifted plumbing ----


def _reference_wrappers(reward_functions, has_extra_column):
    """evaluators/grpo.py's wrapper construction before the plumbing moved to grpo_rewards, logging left out. Its two
    branches (function takes extra data and the dataset has the column, or not) differed only in what they logged."""
    callables, names, weights = [], [], []
    for i, reward_function in enumerate(reward_functions):
        _, _, func = validate_reward_function(reward_function.reward_func, SAMPLE_ROWS)
        callables.append(func)
        names.append(f"{getattr(reward_function, 'name', f'reward_func_{i}')}_weight_{reward_function.reward_weight:.2f}")
        weights.append(reward_function.reward_weight)
    captured = {name: [] for name in names}
    raw = {name: [] for name in names}
    wrappers = []
    for original_func, func_name, weight in zip(callables, names, weights):

        def create_wrapper(original_func, func_name, weight):
            supports_extra = supports_extra_data(original_func)

            def call_reward_func(completions, kwargs):
                try:
                    return original_func(completions, **kwargs)
                except TypeError:
                    return original_func(completions)

            def wrapper(completions, **kwargs):
                assert isinstance(supports_extra and has_extra_column, bool)
                raw_results = call_reward_func(completions, kwargs)
                raw[func_name].extend(raw_results)
                weighted_results = [r * weight for r in raw_results]
                captured[func_name].extend(weighted_results)
                return weighted_results

            return wrapper

        wrappers.append(create_wrapper(original_func, func_name, weight))
    return wrappers, captured, raw


@pytest.mark.parametrize("has_extra_column", [True, False])
def test_trl_wrappers_give_the_same_results_as_before(has_extra_column):
    functions = [_rf(LENGTH_FN, 0.3), _rf(ANSWER_FN, 0.5), _rf(COMPLETIONS_ONLY_FN, 0.2)]
    trl_kwargs = {"prompts": ["p1", "p2"], STANDARD_GRPO_EXTRA_COLUMN: ['{"answer": "4"}', '{"answer": "x"}']}
    completions = ["4 is it", "nope"]

    built = build_trl_reward_wrappers(load_reward_functions(functions, SAMPLE_ROWS), has_extra_column=has_extra_column)
    reference_wrappers, reference_captured, reference_raw = _reference_wrappers(functions, has_extra_column)

    for _ in range(2):
        assert [w(completions, **trl_kwargs) for w in built.wrappers] == [
            w(completions, **trl_kwargs) for w in reference_wrappers
        ]
    assert built.captured_rewards == reference_captured
    assert built.raw_rewards == reference_raw
    assert built.names == list(reference_captured)
    assert built.weights == [0.3, 0.5, 0.2]


def test_trl_call_falls_back_to_completions_only_on_type_error():
    namespace: dict = {}
    exec(COMPLETIONS_ONLY_FN, namespace)

    assert call_reward_function_with_kwargs(namespace["constant_reward"], ["a"], {"prompts": ["p"]}) == [0.5]


def test_grpo_evaluator_uses_the_lifted_plumbing():
    # evaluators/grpo.py imports TRL and axolotl, so it is checked by its source here.
    tree = ast.parse((REPO_ROOT / "validator/evaluation/evaluators/grpo.py").read_text())
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == grpo_rewards.__name__
        for alias in node.names
    }
    defined = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}

    assert {"build_trl_reward_wrappers", "load_reward_functions", "parse_extra_data"} <= imported
    assert "create_wrapper" not in defined


# ---- Weights and out-of-range rewards (grpo_scoring.aggregate) ----


RAW = [[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], [[0.0, 0.0], [1.0, 0.5], [0.2, 0.8]]]
NAMES = ["a", "b"]


@pytest.mark.parametrize("weights", [[2.0, 2.0], [0.3, 0.3], [5.0, 5.0]])
def test_weights_are_normalised_so_any_scale_gives_the_same_score(weights):
    reference = aggregate(RAW, NAMES, [0.5, 0.5])
    scaled = aggregate(RAW, NAMES, weights)

    assert scaled.eval_loss == pytest.approx(reference.eval_loss)
    assert scaled.per_example_losses == pytest.approx(reference.per_example_losses)
    assert scaled.final_weighted_rewards == pytest.approx(reference.final_weighted_rewards)
    assert scaled.final_raw_rewards == reference.final_raw_rewards
    assert sum(scaled.final_weighted_rewards.values()) == pytest.approx(scaled.eval_loss)


def test_unequal_weights_are_a_weighted_mean():
    score = aggregate([[[1.0, 0.0]]], NAMES, [3.0, 1.0])

    assert score.eval_loss == pytest.approx(0.75)
    assert score.per_example_losses == pytest.approx([0.25])


@pytest.mark.parametrize("weights", [[0.0, 0.0], [1.0, -0.5], [float("inf"), 1.0], [float("nan"), 1.0], []])
def test_weights_that_cannot_be_normalised_are_refused(weights):
    with pytest.raises(ValueError, match="reward weights"):
        normalised_weights(weights)


def test_rewards_outside_zero_one_are_clipped_counted_and_the_vector_is_kept():
    raw = [[[1.7, 1.0], [-0.2, 0.0]], [[0.5, 0.5], [1.0, 1.0]]]

    score = aggregate(raw, NAMES, [0.5, 0.5])

    # 1.7 counts as 1.0 and -0.2 as 0.0: sample scores 1.0, 0.0, 0.5, 1.0.
    assert score.per_example_losses == pytest.approx([0.5, 0.25])
    assert score.eval_loss == pytest.approx(2.5 / 4)
    assert (score.clipped_rewards, score.clipped_reward_rate) == (2, pytest.approx(2 / 8))
    # Raw means stay the unclipped values (a diagnostic); weighted means are of the clipped ones and sum to eval_loss.
    assert score.final_raw_rewards["a"] == pytest.approx((1.7 - 0.2 + 0.5 + 1.0) / 4)
    assert sum(score.final_weighted_rewards.values()) == pytest.approx(score.eval_loss)


def test_rewards_inside_zero_one_are_not_clipped():
    assert aggregate(RAW, NAMES, [0.5, 0.5]).clipped_rewards == 0

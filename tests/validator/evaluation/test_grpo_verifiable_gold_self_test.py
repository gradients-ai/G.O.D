"""The evaluator's gold self-test for the verifiable maths reward: recognised by its function name like the math answer
reward, each self-test row's gold answer boxed (a list of parts as one box, separated by commas) must grade 1.0.

A stand-in named verifiable_math_reward grades here: 1.0 for a last box equal to the gold, or for a list gold, a box
whose comma-separated parts are the gold's parts in any order. The real reward ships in G.O.D#1595; its test is skipped
with importorskip until that change is in this branch.
"""

import pytest

from core.models.dataset_models import GrpoDatasetType
from core.models.reward_models import RewardFunction
from validator.evaluation.evaluators import grpo_absolute
from validator.evaluation.grpo_generation import rows_from_records
from validator.tasks.models import grades_verifiable_math
from validator.tasks.models import grpo_requires_absolute_scoring


STAND_IN = r"""def verifiable_math_reward(completions, extra_data=None, **kwargs):
    import json
    import re
    scores = []
    for completion, item in zip(completions, extra_data or [None] * len(completions)):
        if isinstance(item, str):
            item = json.loads(item)
        gold = item.get("answer") if isinstance(item, dict) else None
        found = re.findall(r"\\boxed\{([^{}]*)\}", completion or "")
        box = found[-1].strip() if found else None
        if box is None or gold is None:
            scores.append(0.0)
        elif isinstance(gold, list):
            scores.append(1.0 if sorted(part.strip() for part in box.split(",")) == sorted(gold) else 0.0)
        else:
            scores.append(1.0 if box == str(gold) else 0.0)
    return scores
"""
RENAMED = STAND_IN.replace("def verifiable_math_reward(", "def some_other_reward(")


def _dataset_type(source: str = STAND_IN) -> GrpoDatasetType:
    return GrpoDatasetType(
        field_prompt="prompt", extra_column="extra_data", reward_functions=[RewardFunction(reward_func=source, reward_weight=1.0)]
    )


def _self_test(records, dataset_type=None):
    dataset_type = dataset_type or _dataset_type()
    return grpo_absolute.self_test(dataset_type.reward_functions, rows_from_records(records, dataset_type), dataset_type, 0)


def test_a_list_gold_is_boxed_as_one_box_of_its_parts():
    assert grpo_absolute.boxed_gold(["2", "-2"]) == "\\boxed{2, -2}"
    assert grpo_absolute.boxed_gold("\\frac{1}{2}") == "\\boxed{\\frac{1}{2}}"


def test_string_and_list_golds_pass_the_self_test():
    records = [
        {"prompt": "Q0", "extra_data": '{"answer": "42"}'},
        {"prompt": "Q1", "extra_data": '{"answer": ["2", "-2"]}'},
        {"prompt": "Q2", "extra_data": '{"answer": ["1", "3", "5"]}'},
    ]

    assert len(_self_test(records)) == 1


@pytest.mark.parametrize(
    "extra",
    [
        pytest.param('{"gold": ["1", "2"]}', id="answer-under-another-key"),
        pytest.param('{"answer": null}', id="no-answer"),
    ],
)
def test_a_broken_gold_column_fails_the_self_test(extra):
    records = [{"prompt": "Q0", "extra_data": extra}, {"prompt": "Q1", "extra_data": extra}]

    with pytest.raises(grpo_absolute.GrpoSelfTestFailed, match=r"gold answer of test rows \[0, 1\]"):
        _self_test(records)


def test_another_reward_with_list_golds_is_not_gold_checked():
    records = [{"prompt": "Q0", "extra_data": '{"gold": "1"}'}]

    _self_test(records, _dataset_type(RENAMED))


def test_the_verifiable_reward_is_recognised_by_name_and_scored_absolutely():
    assert grades_verifiable_math(_dataset_type().reward_functions)
    assert not grades_verifiable_math(_dataset_type(RENAMED).reward_functions)
    assert grpo_requires_absolute_scoring(_dataset_type())
    assert not grpo_requires_absolute_scoring(_dataset_type(RENAMED))


def test_the_real_reward_grades_its_boxed_list_golds_as_correct():
    real = pytest.importorskip(
        "validator.tasks.rewards.verifiable_math", reason="verifiable_math.py ships in G.O.D#1595, not yet in this branch"
    )
    dataset_type = GrpoDatasetType(
        field_prompt="prompt", extra_column="extra_data", reward_functions=[real.verifiable_math_reward_function()]
    )
    records = [
        {"prompt": "Q0", "extra_data": '{"answer": "\\\\frac{1}{2}"}'},
        {"prompt": "Q1", "extra_data": '{"answer": ["2", "-2"]}'},
    ]

    _self_test(records, dataset_type)

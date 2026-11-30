"""The math answer reward function: the last boxed answer of a completion against the row's gold answer.

math-verify is replaced by a small stand-in (string equality after stripping the box), so these tests cover the function's
own logic: box extraction, extra-data handling and what scores zero. The cases under `needs_math_verify` run only where the
real library is installed.
"""

import hashlib
import importlib.util
import json
import sys
import types

import pytest

from validator.evaluation.grpo_generation import answer_text
from validator.tasks.datasets.constants import STANDARD_GRPO_EXTRA_COLUMN
from validator.tasks.datasets.constants import STANDARD_GRPO_PROMPT_COLUMN
from validator.tasks.models import GrpoRawTask
from validator.tasks.rewards.functions import supports_extra_data
from validator.tasks.rewards.functions import validate_reward_function
from validator.tasks.rewards.math_answer import math_answer_reward_function
from validator.tasks.rewards.math_answer import math_boxed_answer_reward


HAS_MATH_VERIFY = importlib.util.find_spec("math_verify") is not None
needs_math_verify = pytest.mark.skipif(not HAS_MATH_VERIFY, reason="math-verify is not installed")


def _strip_box(text: str) -> str:
    return text[len("\\boxed{") : -1].replace(" ", "")


@pytest.fixture
def stand_in(monkeypatch):
    """A math_verify whose parse strips the box and whose verify is string equality; 'UNPARSEABLE' parses to nothing."""
    module = types.ModuleType("math_verify")
    module.parse = lambda text: [] if "UNPARSEABLE" in text else [_strip_box(text)]
    module.verify = lambda gold, predicted: bool(gold) and gold == predicted
    monkeypatch.setitem(sys.modules, "math_verify", module)
    return module


def _extra(answer) -> dict:
    return {"answer": answer, "task_id": "t:1"}


class TestScoring:
    def test_matching_boxed_answer_scores_one(self, stand_in):
        assert math_boxed_answer_reward(["So the answer is \\boxed{42}"], extra_data=[_extra("42")]) == [1.0]

    def test_wrong_answer_scores_zero(self, stand_in):
        assert math_boxed_answer_reward(["\\boxed{41}"], extra_data=[_extra("42")]) == [0.0]

    def test_the_last_box_is_the_answer(self, stand_in):
        completion = "First \\boxed{1}, on reflection \\boxed{2}"
        assert math_boxed_answer_reward([completion, completion], extra_data=[_extra("2"), _extra("1")]) == [1.0, 0.0]

    def test_nested_braces_stay_inside_the_box(self, stand_in):
        completion = "\\boxed{\\frac{1}{2}}"
        assert math_boxed_answer_reward([completion], extra_data=[_extra("\\frac{1}{2}")]) == [1.0]

    @pytest.mark.parametrize("completion", ["no box at all", "", "\\boxed{42", "the answer is 42"])
    def test_no_closed_box_scores_zero(self, stand_in, completion):
        assert math_boxed_answer_reward([completion], extra_data=[_extra("42")]) == [0.0]

    def test_an_unclosed_last_box_falls_back_to_the_closed_one_before_it(self, stand_in):
        assert math_boxed_answer_reward(["\\boxed{7} then \\boxed{8"], extra_data=[_extra("7")]) == [1.0]

    def test_unparseable_gold_scores_zero(self, stand_in):
        assert math_boxed_answer_reward(["\\boxed{42}"], extra_data=[_extra("UNPARSEABLE")]) == [0.0]

    def test_a_raising_library_scores_zero_and_does_not_raise(self, stand_in):
        def boom(gold, predicted):
            raise RuntimeError("timeout")

        stand_in.verify = boom
        assert math_boxed_answer_reward(["\\boxed{42}"], extra_data=[_extra("42")]) == [0.0]

    def test_chat_message_completions_are_read_from_their_content(self, stand_in):
        completions = [{"content": "\\boxed{3}"}, [{"role": "assistant", "content": "\\boxed{3}"}], "\\boxed{3}"]
        assert math_boxed_answer_reward(completions, extra_data=[_extra("3")] * 3) == [1.0, 1.0, 1.0]


class TestGradedText:
    """The text after the last </think>, or the whole completion: the evaluator's and the content service's rule."""

    def test_a_completion_cut_off_while_reasoning_is_graded_on_its_whole_text(self, stand_in):
        assert math_boxed_answer_reward(["<think>so the answer is \\boxed{4}"], extra_data=[_extra("4")]) == [1.0]

    def test_a_box_after_the_reasoning_wins_over_one_inside_it(self, stand_in):
        completion = "<think>first guess \\boxed{3}</think>The answer is \\boxed{4}"
        assert math_boxed_answer_reward([completion, completion], extra_data=[_extra("4"), _extra("3")]) == [1.0, 0.0]

    def test_a_box_only_inside_finished_reasoning_does_not_count(self, stand_in):
        assert math_boxed_answer_reward(["<think>\\boxed{4}</think>it is four"], extra_data=[_extra("4")]) == [0.0]

    def test_the_text_after_the_last_of_two_close_tags_is_graded(self, stand_in):
        completion = "<think>a</think>\\boxed{3}</think>\\boxed{4}"
        assert math_boxed_answer_reward([completion], extra_data=[_extra("4")]) == [1.0]

    def test_without_tags_the_whole_completion_is_graded(self, stand_in):
        assert math_boxed_answer_reward(["plain \\boxed{4}"], extra_data=[_extra("4")]) == [1.0]

    @pytest.mark.parametrize(
        "completion",
        ["<think>so \\boxed{4}", "<think>x \\boxed{3}</think>\\boxed{4}", "a</think>b</think>\\boxed{4}", "\\boxed{4}"],
    )
    def test_applying_the_evaluators_split_first_changes_nothing(self, stand_in, completion):
        extra = [_extra("4")]
        assert math_boxed_answer_reward([answer_text(completion)], extra_data=extra) == math_boxed_answer_reward(
            [completion], extra_data=extra
        )

    def test_answer_text_then_the_reward_scores_a_box_in_unfinished_reasoning(self, stand_in):
        assert math_boxed_answer_reward([answer_text("<think>... \\boxed{4}")], extra_data=[_extra("4")]) == [1.0]


class TestBoxRule:
    """The content service's last_balanced_boxed: the last \\boxed{} whose braces balance, escaped braces skipped."""

    @pytest.mark.parametrize(
        "completion, gold",
        [
            # An unmatched escaped brace (a piecewise or set-builder answer closed with \\right.) stays inside the box.
            ("\\boxed{\\left\\{ x \\mid x>0 \\right.}", "\\left\\{x\\midx>0\\right."),
            ("\\boxed{3} then \\boxed{\\{1,2}", "\\{1,2"),
            ("\\boxed{\\}}", "\\}"),
            # Balanced escaped braces: both rules agree.
            ("\\boxed{\\{1,2\\}}", "\\{1,2\\}"),
            ("\\boxed{\\frac{1}{2}}", "\\frac{1}{2}"),
            ("\\boxed{\\boxed{5}}", "5"),
        ],
    )
    def test_the_box_is_the_last_balanced_one_with_escaped_braces_skipped(self, stand_in, completion, gold):
        assert math_boxed_answer_reward([completion], extra_data=[_extra(gold)]) == [1.0]

    @pytest.mark.parametrize("completion", ["\\boxed{3} then \\boxed{4", "\\boxed{2}\\boxed{\\{1,2\\}"])
    def test_an_unbalanced_last_box_falls_back_to_the_balanced_one_before_it(self, stand_in, completion):
        assert math_boxed_answer_reward([completion], extra_data=[_extra(completion[7])]) == [1.0]


class TestExtraData:
    def test_extra_data_as_json_strings(self, stand_in):
        assert math_boxed_answer_reward(["\\boxed{5}"], extra_data=[json.dumps(_extra("5"))]) == [1.0]

    def test_extra_data_from_kwargs(self, stand_in):
        assert math_boxed_answer_reward(["\\boxed{5}"], **{"extra_data": [_extra("5")]}) == [1.0]

    def test_one_row_of_extra_data_serves_every_sample_of_its_prompt(self, stand_in):
        completions = ["\\boxed{5}", "\\boxed{6}", "\\boxed{5}"]
        assert math_boxed_answer_reward(completions, extra_data=[_extra("5")]) == [1.0, 0.0, 1.0]
        assert math_boxed_answer_reward(completions, extra_data=_extra("5")) == [1.0, 0.0, 1.0]

    @pytest.mark.parametrize("extra", [None, [], [{}], ["not json"], [{"task_id": "t:1"}], [7]])
    def test_missing_or_malformed_extra_data_scores_zero(self, stand_in, extra):
        assert math_boxed_answer_reward(["\\boxed{5}"], extra_data=extra) == [0.0]

    def test_one_score_per_completion_when_extra_data_is_short(self, stand_in):
        scores = math_boxed_answer_reward(["\\boxed{5}"] * 3, extra_data=[_extra("5"), _extra("5")])
        assert scores == [1.0, 1.0, 0.0]

    def test_a_numeric_gold_answer_is_read_as_text(self, stand_in):
        assert math_boxed_answer_reward(["\\boxed{5}"], extra_data=[_extra(5)]) == [1.0]


class TestAsATaskRewardFunction:
    def test_the_source_stands_alone_and_validates_on_sample_rows(self, stand_in):
        reward_function = math_answer_reward_function()
        rows = [{STANDARD_GRPO_PROMPT_COLUMN: "What is 2+2?", STANDARD_GRPO_EXTRA_COLUMN: json.dumps(_extra("4"))}]
        is_valid, error, function = validate_reward_function(reward_function.reward_func, rows)
        assert is_valid, error
        # The first callable its source defines is the function itself, not something it imports.
        assert function.__name__ == "math_boxed_answer_reward"
        assert supports_extra_data(function)
        assert function(["\\boxed{4}"], extra_data=[_extra("4")]) == [1.0]

    def test_the_weight_and_flags(self):
        reward_function = math_answer_reward_function(reward_weight=0.5)
        assert reward_function.reward_weight == 0.5
        assert reward_function.is_generic is False

    def test_the_task_hashes_the_source_and_the_hash_follows_the_version(self):
        reward_function = math_answer_reward_function()
        task = GrpoRawTask.model_construct(reward_functions=[reward_function])
        task.validate_reward_functions()
        source = reward_function.reward_func
        assert task.reward_functions[0].func_hash == hashlib.sha256(source.encode()).hexdigest()
        assert '"2/math-verify-0.9.0"' in source
        bumped = source.replace("2/math-verify-0.9.0", "3/math-verify-0.9.0")
        assert hashlib.sha256(bumped.encode()).hexdigest() != task.reward_functions[0].func_hash


@needs_math_verify
class TestWithMathVerify:
    @pytest.mark.parametrize(
        "completion, gold",
        [
            ("\\boxed{\\frac{1}{2}}", "0.5"),
            ("\\boxed{0.5}", "\\frac{1}{2}"),
            ("\\boxed{2\\sqrt{2}}", "\\sqrt{8}"),
            ("\\boxed{42}", "42"),
        ],
    )
    def test_equivalent_forms_score_one(self, completion, gold):
        assert math_boxed_answer_reward([completion], extra_data=[_extra(gold)]) == [1.0]

    def test_a_different_value_scores_zero(self):
        assert math_boxed_answer_reward(["\\boxed{43}"], extra_data=[_extra("42")]) == [0.0]

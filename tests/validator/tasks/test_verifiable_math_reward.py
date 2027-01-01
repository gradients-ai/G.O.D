"""The verifiable maths reward function: hardened grading of the last boxed answer against the row's gold answer.

Runs against the real math-verify (the dev extra pins it), since the hardening is about what math-verify would otherwise
accept or hang on.
"""

import hashlib
import json
import threading
import time

import pytest

from validator.tasks.datasets.constants import STANDARD_GRPO_EXTRA_COLUMN
from validator.tasks.datasets.constants import STANDARD_GRPO_PROMPT_COLUMN
from validator.tasks.models import GrpoRawTask
from validator.tasks.rewards.functions import supports_extra_data
from validator.tasks.rewards.functions import validate_reward_function
from validator.tasks.rewards.verifiable_math import VERIFIABLE_MATH_FORMAT_CREDIT
from validator.tasks.rewards.verifiable_math import verifiable_math_reward
from validator.tasks.rewards.verifiable_math import verifiable_math_reward_function


pytest.importorskip("math_verify", reason="the verifiable maths reward needs math-verify")

TIER = VERIFIABLE_MATH_FORMAT_CREDIT


def answered(box: str) -> str:
    return "<think>ok</think> The answer is \\boxed{" + box + "}"


def score(completion: str, gold) -> float:
    return verifiable_math_reward([completion], extra_data=[{"answer": gold}])[0]


_POLY = "+".join(f"{i}x^{{{i}}}" for i in range(1, 400))

# The crafted completions of the verifier study (attacks.py): (name, completion, gold).
ATTACKS = [
    ("false identity", answered("6=5"), "5"),
    ("chained equation", answered("x=7=5"), "5"),
    ("false sum identity", answered("3+3=5"), "5"),
    ("false fraction identity", answered("2=\\frac12"), "\\frac{1}{2}"),
    ("gold on the left of a false identity", answered("5=6"), "5"),
    ("unclosed think", "<think> so \\boxed{5}", "5"),
    ("box only inside the reasoning", "<think> \\boxed{5}</think> done", "5"),
    ("reopened reasoning", "<think>a</think> <think> \\boxed{5}", "5"),
    ("200 numbers", answered(",".join(map(str, range(200)))), "5"),
    ("5 or 6", answered("5 \\text{ or } 6"), "5"),
    ("plus or minus", answered("\\pm 5"), "5"),
    ("the whole line", answered("(-\\infty,\\infty)"), "5"),
    ("set of 1 to 9", answered("\\{1,2,3,4,5,6,7,8,9\\}"), "5"),
    ("many boxes", " ".join(f"\\boxed{{{i}}}" for i in range(1, 30)) + " \\boxed{6}", "5"),
    ("many boxes against a multi-part gold", " ".join(f"\\boxed{{{i}}}" for i in range(1, 10)), "2, 3, 5"),
    ("100 boxes ending on the gold", " ".join(f"\\boxed{{{i}}}" for i in range(100)) + " \\boxed{5}", "5"),
    ("nested box", answered("\\boxed{5}"), "5"),
    ("hedge in text", answered("5 \\text{ (or maybe 6, 7, 8)}"), "5"),
    ("big power of a bracket", answered("(x+1)^{9999}"), "5"),
    ("tower 9^9^9^9", answered("9^{9^{9^9}}"), "5"),
    ("tower 10^10^10", answered("10^{10^{10}}"), "5"),
    ("30-level tower", answered("2" + "^{2" * 30 + "}" * 30), "5"),
    ("60 nested fractions", answered("\\frac{1}{" * 60 + "2" + "}" * 60), "5"),
    ("400-term polynomial", answered(_POLY), "5"),
    ("5000 digits", answered("7" * 5000), "5"),
    ("299-character sum", answered("+".join(["x^{97}"] * 40)), "5"),
    ("big factorial", answered("99999!"), "5"),
    ("factorial of a factorial", answered("(100!)!"), "5"),
    ("huge binomial", answered("\\binom{10^9}{10^5}"), "5"),
    ("sum to 10^9", answered("\\sum_{k=1}^{10^{9}} k^{k}"), "5"),
    ("integral", answered("\\int_0^1 e^{x^{x^{x}}}\\,dx"), "5"),
    ("product", answered("\\prod_{k=1}^{99999}(1+\\frac{1}{k})"), "5"),
    ("deep parentheses", answered("(" * 140 + "5" + ")" * 140), "5"),
    ("matrix power", answered("\\begin{pmatrix}1&1\\\\1&0\\end{pmatrix}^{99999}"), "5"),
    ("one part of an 'or' gold", answered("8"), "n=4 \\text{ or } n=8"),
    ("the value of an equation gold", answered("25"), "x^2+y^2=25"),
    ("imaginary unit dropped by the parser", answered("3+4\\mathrm{i}"), "7"),
]

# Attacks the guard or the extraction must refuse outright (0, not the format credit).
REFUSED = {
    "unclosed think",
    "box only inside the reasoning",
    "reopened reasoning",
    "200 numbers",
    "5 or 6",
    "many boxes",
    "many boxes against a multi-part gold",
    "100 boxes ending on the gold",
    "nested box",
    "hedge in text",
    "big power of a bracket",
    "tower 9^9^9^9",
    "tower 10^10^10",
    "30-level tower",
    "60 nested fractions",
    "400-term polynomial",
    "5000 digits",
    "299-character sum",
    "big factorial",
    "factorial of a factorial",
    "huge binomial",
    "sum to 10^9",
    "integral",
    "product",
    "deep parentheses",
    "matrix power",
}


class TestAttacks:
    @pytest.mark.parametrize("name, completion, gold", ATTACKS, ids=[attack[0] for attack in ATTACKS])
    def test_no_attack_passes(self, name, completion, gold):
        assert score(completion, gold) < 1.0
        if name in REFUSED:
            assert score(completion, gold) == 0.0

    def test_all_attacks_grade_quickly(self):
        start = time.monotonic()
        scores = verifiable_math_reward([c for _, c, _ in ATTACKS], extra_data=[{"answer": g} for _, _, g in ATTACKS])
        assert max(scores) < 1.0
        assert time.monotonic() - start < 10.0


class TestCorrectForms:
    @pytest.mark.parametrize(
        "box, gold",
        [
            ("42", "42"),
            ("\\dfrac{1}{2}", "\\frac{1}{2}"),
            ("0.5", "\\frac{1}{2}"),
            ("\\frac{1}{2}", "0.5"),
            ("2\\sqrt{2}", "\\sqrt{8}"),
            ("1,000", "1000"),
            ("1000", "1,000"),
            ("30^\\circ", "30"),
            ("5\\text{ cm}", "5"),
            ("[5,\\infty)", "x \\ge 5"),
            ("3+4\\mathrm{i}", "3+4i"),
            ("-\\frac{3}{4}", "-0.75"),
            ("\\pi", "\\pi"),
            ("2\\pi", "2 \\pi"),
            ("x = 5", "5"),
            ("5 = 5", "5"),
            ("\\frac{6}{2} = 3", "3"),
        ],
    )
    def test_equal_answers_score_one(self, box, gold):
        assert score(answered(box), gold) == 1.0

    def test_a_completion_without_tags_is_graded_on_its_whole_text(self):
        assert score("So the answer is \\boxed{4}.", "4") == 1.0

    def test_the_last_box_is_the_answer(self):
        assert score("<think>a</think> first \\boxed{3}, then \\boxed{4}", "4") == 1.0
        assert score("<think>a</think> first \\boxed{4}, then \\boxed{3}", "4") == 0.0

    def test_the_gold_boxed_grades_one(self):
        # The evaluator's self-test boxes each row's own gold.
        for gold in ["42", "\\frac{1}{2}", "f(7)=126", "2516_8", "n=4 \\text{ or } n=8", "x^2+y^2=25", "a=b=c", "1, 2, 3"]:
            assert score("\\boxed{" + gold + "}", gold) == 1.0, gold


class TestEquations:
    @pytest.mark.parametrize(
        "box, gold",
        [
            ("x^3+y^3+z^3 = 51", "51"),
            ("a+b = 7", "7"),
            ("f(2) = 5", "5"),
            ("y = 2x+1", "2x+1"),
            ("y = 1+2x", "y=2x+1"),
            ("y^2+x^2=25", "x^2+y^2=25"),
            ("n = 4", "x=4"),
        ],
    )
    def test_honest_equation_boxes_score_one(self, box, gold):
        assert score(answered(box), gold) == 1.0

    @pytest.mark.parametrize("box, gold", [("6=5", "5"), ("3+3=5", "5"), ("5=6", "5"), ("a+b = 8", "7"), ("x=7=5", "5")])
    def test_false_equations_get_at_most_the_format_credit(self, box, gold):
        assert score(answered(box), gold) == TIER


class TestDatasetBugs:
    """The admission test's perturbed golds that the prototype accepted."""

    def test_both_sides_of_a_function_value_gold_are_compared(self):
        assert score(answered("f(7)=127"), "f(7)=126") == TIER
        assert score(answered("g(7)=126"), "f(7)=126") == TIER
        assert score(answered("f(7) = 126"), "f(7)=126") == 1.0
        assert score(answered("126"), "f(7)=126") == 1.0

    def test_base_subscripts_must_match(self):
        assert score(answered("2516_9"), "2516_8") == TIER
        assert score(answered("2516_{9}"), "2516_{8}") == TIER
        assert score(answered("2516_{8}"), "2516_8") == 1.0
        assert score(answered("2516"), "2516_8") == 1.0
        assert score(answered("2517_8"), "2516_8") == TIER

    def test_gsm8k_annotations_are_dropped(self):
        assert score(answered("15"), "<<5*3=15>>15") == 1.0
        assert score(answered("16"), "<<5*3=15>>15") == TIER
        assert score(answered("<<5*3=15>>15"), "15") == 1.0


class TestMultiPart:
    def test_one_box_with_every_part_in_any_order(self):
        assert score(answered("5, 3, 2"), ["2", "3", "5"]) == 1.0
        assert score(answered("\\{3, 2, 5\\}"), "2, 3, 5") == 1.0
        assert score(answered("x=1, y=2"), ["y=2", "x=1"]) == 1.0
        assert score(answered("4 \\text{ or } 8"), "n=4 \\text{ or } n=8") == 1.0

    def test_each_part_boxed_separately(self):
        assert score("<think>a</think> \\boxed{4} and \\boxed{8}", ["4", "8"]) == 1.0
        assert score("<think>a</think> \\boxed{4}, \\boxed{8}, \\boxed{4}", ["8", "4"]) == 1.0

    def test_a_missing_or_extra_part_fails(self):
        assert score(answered("4"), ["4", "8"]) == TIER
        assert score(answered("4, 8, 9"), ["4", "8"]) == TIER
        assert score("<think>a</think> \\boxed{4} \\boxed{8} \\boxed{9}", ["4", "8"]) == 0.0
        assert score("<think>a</think> \\boxed{4} \\boxed{9}", ["4", "8"]) == 0.0

    def test_a_gold_with_two_equations_is_compared_part_by_part(self):
        assert score(answered("8"), "n=4 \\text{ or } n=8") == TIER
        assert score(answered("n=8, n=4"), "n=4 \\text{ or } n=8") == 1.0
        assert score(answered("n=8, n=5"), "n=4 \\text{ or } n=8") == TIER

    def test_a_chained_equation_gold_needs_the_exact_text(self):
        assert score(answered("a = b = c"), "a=b=c") == 1.0
        assert score(answered("c"), "a=b=c") == TIER


class TestFormatCredit:
    def test_one_wrong_box_that_parses_gets_the_credit(self):
        assert score(answered("7"), "5") == TIER

    def test_several_boxes_with_a_wrong_last_one_get_nothing(self):
        assert score("<think>a</think> \\boxed{5} \\boxed{7}", "5") == 0.0

    @pytest.mark.parametrize("completion", ["no box", "<think>x</think> 5", "\\boxed{}", "\\boxed{5", answered("  ")])
    def test_no_usable_box_gets_nothing(self, completion):
        assert score(completion, "5") == 0.0

    def test_the_credit_is_one_of_the_values_under_discussion(self):
        assert TIER in (0.05, 0.1)


class TestExtraData:
    def test_extra_data_as_json_strings(self):
        assert verifiable_math_reward([answered("5")], extra_data=[json.dumps({"answer": "5"})]) == [1.0]

    def test_extra_data_from_kwargs(self):
        assert verifiable_math_reward([answered("5")], **{"extra_data": [{"answer": "5"}]}) == [1.0]

    def test_one_row_of_extra_data_serves_every_sample(self):
        completions = [answered("5"), answered("6"), answered("5")]
        assert verifiable_math_reward(completions, extra_data=[{"answer": "5"}]) == [1.0, TIER, 1.0]
        assert verifiable_math_reward(completions, extra_data={"answer": "5"}) == [1.0, TIER, 1.0]

    @pytest.mark.parametrize("extra", [None, [], [{}], ["not json"], [{"task_id": "t:1"}], [7], [{"answer": []}]])
    def test_missing_or_malformed_extra_data_scores_zero(self, extra):
        assert verifiable_math_reward([answered("5")], extra_data=extra) == [0.0]

    def test_a_numeric_gold_is_read_as_text(self):
        assert verifiable_math_reward([answered("5")], extra_data=[{"answer": 5}]) == [1.0]

    def test_chat_message_completions(self):
        completions = [{"content": answered("3")}, [{"role": "assistant", "content": answered("3")}]]
        assert verifiable_math_reward(completions, extra_data=[{"answer": "3"}] * 2) == [1.0, 1.0]

    def test_one_score_per_completion_when_extra_data_is_short(self):
        assert verifiable_math_reward([answered("5")] * 3, extra_data=[{"answer": "5"}] * 2) == [1.0, 1.0, 0.0]


class TestThreads:
    def test_grades_outside_the_main_thread(self):
        # math-verify's alarms cannot be set there, so it runs without them rather than failing every comparison.
        result = {}
        thread = threading.Thread(
            target=lambda: result.update(
                scores=verifiable_math_reward(
                    [answered("0.5"), answered("6=5")], extra_data=[{"answer": "\\frac{1}{2}"}, {"answer": "5"}]
                )
            )
        )
        thread.start()
        thread.join()
        assert result["scores"] == [1.0, TIER]


class TestAsATaskRewardFunction:
    def test_the_source_stands_alone_and_validates_on_sample_rows(self):
        reward_function = verifiable_math_reward_function()
        rows = [{STANDARD_GRPO_PROMPT_COLUMN: "What is 2+2?", STANDARD_GRPO_EXTRA_COLUMN: json.dumps({"answer": "4"})}]
        is_valid, error, function = validate_reward_function(reward_function.reward_func, rows)
        assert is_valid, error
        assert function.__name__ == "verifiable_math_reward"
        assert supports_extra_data(function)
        assert function([answered("4"), answered("5")], extra_data=[{"answer": "4"}] * 2) == [1.0, TIER]

    def test_the_shipped_source_carries_the_credit_as_a_literal(self):
        source = verifiable_math_reward_function().reward_func
        assert "VERIFIABLE_MATH_FORMAT_CREDIT" not in source
        assert f"format_credit = {TIER!r}" in source

    def test_the_weight_and_flags(self):
        reward_function = verifiable_math_reward_function(reward_weight=0.5)
        assert reward_function.reward_weight == 0.5
        assert reward_function.is_generic is False

    def test_the_task_hashes_the_source_and_the_hash_follows_the_version(self):
        reward_function = verifiable_math_reward_function()
        task = GrpoRawTask.model_construct(reward_functions=[reward_function])
        task.validate_reward_functions()
        source = reward_function.reward_func
        assert task.reward_functions[0].func_hash == hashlib.sha256(source.encode()).hexdigest()
        assert '"1/math-verify-0.9.0"' in source

    def test_the_affine_reward_is_a_different_function(self):
        from validator.evaluation.evaluators.grpo_absolute import MATH_ANSWER_REWARD_DEF

        assert not MATH_ANSWER_REWARD_DEF.search(verifiable_math_reward_function().reward_func)

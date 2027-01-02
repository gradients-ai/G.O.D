"""The maths and code stages' rewards with rules (validator/tasks/rewards/stage_rules.py): plain rows are the stage grader's
score unchanged, ruled rows score 1 / answer_only / 0, every rule holds and breaks where its check says, and the places that
recognise a stage grader recognise the wrappers."""

import inspect
import json
import random
import socket
import textwrap

import pytest

from core.models.payload_models import GrpoDatasetType
from ops.tools.side_tournament import stage_item_rules as sir
from validator.evaluation.evaluators import grpo_absolute
from validator.evaluation.grpo_generation import rows_from_records
from validator.tasks.rewards import code_tests
from validator.tasks.rewards import stage_rules
from validator.tasks.rewards.code_tests import code_tests_reward
from validator.tasks.rewards.code_tests import uses_code_tests_reward
from validator.tasks.rewards.math_answer import math_boxed_answer_reward
from validator.tasks.rewards.stage_rules import code_rules_reward
from validator.tasks.rewards.stage_rules import math_rules_reward


MATHS = math_rules_reward([], _parts=True)
CODE = code_rules_reward([], _parts=True)
STEM = "A shop sells 12 pens for 3 dollars each and 4 books for 10 dollars each. What is the total in dollars?"


def _ruled(ids, kwargs, answer="76", **more) -> dict:
    return {"answer": answer, "task_id": "m1", "instruction_ids": ids, "kwargs": kwargs, "answer_only": 0.5, "stem": STEM,
            **more}  # fmt: skip


# ---- the sources ----------------------------------------------------------------------------------------------------------


def test_each_wrapper_holds_its_stage_graders_source_unchanged():
    for source, grader in (
        (stage_rules.MATH_RULES_REWARD_SOURCE, math_boxed_answer_reward),
        (stage_rules.CODE_RULES_REWARD_SOURCE, code_tests_reward),
    ):
        assert textwrap.indent(inspect.getsource(grader), "    ") in source
    assert stage_rules.MATH_RULES_REWARD_SOURCE.startswith("def math_rules_reward(")
    assert stage_rules.CODE_RULES_REWARD_SOURCE.startswith("def code_rules_reward(")


def test_the_own_rules_are_the_registrys():
    assert stage_rules.MATH_OWN_RULES == sir.OWN_KWARGS[sir.MATHS]
    assert stage_rules.CODE_OWN_RULES == sir.OWN_KWARGS[sir.CODE]


# ---- maths ----------------------------------------------------------------------------------------------------------------

PLAIN_MATHS = [
    ("So the answer is \\boxed{42}", {"answer": "42"}),
    ("\\boxed{41}", {"answer": "42"}),
    ("First \\boxed{1}, on reflection \\boxed{2}", {"answer": "2"}),
    ("\\boxed{\\frac{1}{2}}", {"answer": "\\frac{1}{2}"}),
    ("\\boxed{42", {"answer": "42"}),
    ("\\boxed{7} then \\boxed{8", {"answer": "7"}),
    ("<think>\\boxed{5}</think> so \\boxed{6}", {"answer": "6"}),
    ("<think>cut off \\boxed{5}", {"answer": "5"}),
    ("no box", {"answer": "1"}),
    ("\\boxed{3}", {"gold": "3"}),
]


def test_plain_maths_rows_are_the_graders_score_exactly():
    completions = [c for c, _ in PLAIN_MATHS]
    extras = [e for _, e in PLAIN_MATHS]
    assert math_rules_reward(completions, extra_data=extras) == math_boxed_answer_reward(completions, extra_data=extras)
    as_text = [json.dumps(e) for e in extras]
    assert math_rules_reward(completions, extra_data=as_text) == math_boxed_answer_reward(completions, extra_data=as_text)
    assert math_rules_reward(["\\boxed{1}", "\\boxed{2}"], extra_data=[{"answer": "1"}]) == [1.0, 0.0]  # one row, two samples


def test_a_ruled_maths_row_scores_one_half_or_zero():
    row = _ruled(["own:numbered_steps"], [{"n": 2}])
    held = "1. Pens cost 12 times 3 = 36.\n2. Books cost 4 times 10 = 40.\nSo \\boxed{76}"
    assert math_rules_reward([held, "\\boxed{76}", "\\boxed{75}"], extra_data=[row, row, row]) == [1.0, 0.5, 0.0]
    wrong_held = held.replace("76}", "75}")
    assert math_rules_reward([wrong_held], extra_data=[row]) == [0.0]  # rules only: 0
    assert math_rules_reward([held], extra_data=[{**row, "answer_only": 2}]) == [1.0]
    assert math_rules_reward(["\\boxed{76}"], extra_data=[{**row, "answer_only": 2}]) == [0.0]  # bad partial: 0
    assert math_rules_reward(["<think>x \\boxed{76}"], extra_data=[row]) == [0.5]  # graded 1, no visible text: no rule


TABLE = "| Step | Calculation | Result |\n|---|---|---|\n| 1 | 12*3 | 36 |\n"
MATHS_CASES = [
    ("own:bullet_summary", {"k": 2}, "- Pens cost thirty six dollars\n- Books cost forty dollars\n\\boxed{76}",
     "- Pens cost thirty six dollars\n- Books cost forty dollars \\boxed{76}"),
    ("own:md_headings", {"names": ["Working", "Result"]}, "## Working\n36 plus 40.\n## Result\n\\boxed{76}",
     "## Working\n36 plus 40. \\boxed{76}\n## Result\nDone."),
    ("own:numbered_steps", {"n": 2}, "1. Pens are 36 dollars.\n2. Books are 40 dollars.\n\\boxed{76}",
     "\\boxed{76}\n1. Pens are 36 dollars.\n2. Books are 40 dollars."),
    ("own:given_numbers", {"k": 2}, "Given: 12, 3\n\\boxed{76}", "Given: 12, 99\n\\boxed{76}"),
    ("own:stem_quote", {"n": 3}, '"sells 12 pens" so \\boxed{76}', '"sells twelve pens" so \\boxed{76}'),
    ("own:check_line", {}, "Check: 12*3 + 4*10 = 76\n\\boxed{76}", "\\boxed{76}\nCheck: 12*3 + 4*10 = 76"),
    ("own:precision", {"places": 2}, "\\boxed{76.00}", "\\boxed{76}"),
    ("own:working_table", {}, TABLE + "| 2 | 36+40 | 76 |\n\\boxed{76}", TABLE + "\\boxed{76}"),
    ("own:confidence_line", {}, "Confidence: 90%\n\\boxed{76}", "\\boxed{76}\nConfidence: 90%"),
    ("own:no_hedging", {}, "It is \\boxed{76}", "It is probably \\boxed{76}"),
    ("keywords:existence", {"keywords": ["zebra"]}, "zebra \\boxed{76}", "\\boxed{76}"),
    ("detectable_format:title", {}, "<<Total>>\n\\boxed{76}", "\\boxed{76}"),
    ("length_constraints:number_words", {"relation": "at most", "num_words": 5}, "\\boxed{76}", "a b c d e f \\boxed{76}"),
    ("punctuation:punctuation_exclamation", {}, "\\boxed{76}", "Done! \\boxed{76}"),
]  # fmt: skip


@pytest.mark.parametrize("rule_id, kwargs, good, bad", MATHS_CASES, ids=[c[0] for c in MATHS_CASES])
def test_each_maths_rule_holds_and_breaks(rule_id, kwargs, good, bad):
    row = _ruled([rule_id], [kwargs])
    assert math_rules_reward([good, bad], extra_data=[row, row]) == [1.0, 0.5]


def test_text_after_the_box_breaks_nothing_by_itself():
    row = _ruled(["own:numbered_steps"], [{"n": 2}])
    reply = "1. Pens are 36 dollars.\n2. Books are 40 dollars.\n\\boxed{76}\nThat is all."
    assert math_rules_reward([reply], extra_data=[row]) == [1.0]


def test_the_box_reader_is_the_graders_last_balanced_box():
    box = MATHS["box_span"]
    assert box("a \\boxed{1} b \\boxed{\\frac{1}{2}} c \\boxed{x")[2] == "\\frac{1}{2}"
    assert box("\\boxed{\\{a\\}}")[2] == "\\{a\\}"
    assert box("no box") is None and box("\\boxed{open") is None


def test_every_drawn_maths_row_validates():
    rng = random.Random(5)
    for i in range(400):
        gold = rng.choice(["42", "3.5", "\\frac{1}{2}", "-7", "x+1"])
        draw = sir.draw_stage_rules(sir.MATHS, STEM, random.Random(i), gold)
        sir.check_stage_rules(sir.MATHS, draw.ids)
        stage_rules.validate_stage_rows("maths", [{"answer": gold, **sir.row_extra(STEM, draw)}])
        if not sir.plain_number(gold):
            assert not {"own:check_line", "own:precision", "own:working_table"} & set(draw.ids)


# ---- code -----------------------------------------------------------------------------------------------------------------

PROGRAM = (
    'import sys\n\n\ndef solve():\n    """Read one number and print its double."""\n    print(int(sys.stdin.read()) * 2)\n'
    "\n\nsolve()"
)
TESTS = [{"input": "3\n", "output": "6\n"}, {"input": "21", "output": "42"}]


def _fence(code: str = PROGRAM) -> str:
    return "```python\n" + code + "\n```"


def _code_row(ids, kwargs, **more) -> dict:
    return {"task_id": "c1", "tests": TESTS, "instruction_ids": ["own:single_code_block", *ids], "kwargs": [{}, *kwargs],
            "answer_only": 0.5, "stem": "Read an integer and print twice its value, as one line of output.", **more}  # fmt: skip


def test_plain_code_rows_are_the_graders_score_exactly():
    completions = [_fence(), _fence("print(1)"), "no code", "```\nprint(int(input()) * 2)\n```", _fence() + "\n" + _fence("x")]
    extras = [{"tests": TESTS}] * len(completions)
    assert code_rules_reward(completions, extra_data=extras) == code_tests_reward(completions, extra_data=extras)


def test_a_ruled_code_row_scores_one_half_or_zero():
    row = _code_row(["own:complexity_line"], [{}])
    held = _fence() + "\nTime complexity: O(1)"
    results = code_rules_reward([held, _fence(), _fence("print(0)") + "\nTime complexity: O(1)"], extra_data=[row] * 3)
    assert results == [1.0, 0.5, 0.0]
    # the tests still decide the answer: two blocks run the last one, which passes; single_code_block breaks
    two = "```python\nprint(0)\n```\n" + _fence() + "\nTime complexity: O(1)"
    assert code_tests_reward([two], extra_data=[row]) == [1.0] and code_rules_reward([two], extra_data=[row]) == [0.5]


def test_the_code_wrapper_lets_the_graders_exceptions_through(monkeypatch, tmp_path):
    if not [name for _, name in socket.if_nameindex() if name != "lo"]:
        pytest.skip("this host has no network interface, so a program without namespaces has none either")
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv(code_tests.REQUIRE_ISOLATION_ENV, "1")
    with pytest.raises(RuntimeError, match="can reach the network"):
        code_rules_reward([_fence()], extra_data=[_code_row([], [])])


def test_the_test_timeout_reaches_the_grader():
    slow = _fence("import time\ntime.sleep(2)\nprint(int(input()) * 2)")
    assert code_rules_reward([slow], extra_data=[{"tests": TESTS}], _test_timeout_s=0.5) == [0.0]


CODE_CASES = [
    ("own:code_position", {"where": "last"}, "Doubling it.\n" + _fence(), _fence() + "\nDone."),
    ("own:code_position", {"where": "first"}, _fence() + "\n" + " ".join(["word"] * 25), "Intro.\n" + _fence() + " word" * 25),
    ("own:md_headings", {"names": ["Approach", "Code"]}, "## Approach\nDouble it.\n## Code\n" + _fence(),
     "## Approach\n" + _fence() + "\n## Code\nDouble it."),
    ("own:md_headings", {"names": ["Code", "Explanation"]}, "## Code\n" + _fence() + "\n## Explanation\nDouble it.",
     "## Code\nDouble.\n## Explanation\n" + _fence()),
    ("own:approach_bullets", {"k": 2}, "- read the number from input\n- print twice its value\n" + _fence(),
     _fence() + "\n- read the number from input\n- print twice its value"),
    ("own:complexity_line", {}, _fence() + "\nTime complexity: O(1)", "Time complexity: constant\n" + _fence()),
    ("own:named_function", {"name": "solve"}, _fence(), _fence(PROGRAM.replace("\nsolve()", "\nprint()"))),
    ("own:docstring", {}, _fence(), _fence(PROGRAM.replace('"""Read one number and print its double."""', '"""Double."""'))),
    ("own:stdlib_only", {}, _fence(), _fence("import os\n" + PROGRAM)),
    ("own:max_lines", {"n": 60}, _fence(), _fence(PROGRAM + "\n" + "\n".join(["pass"] * 60))),
    ("own:explanation_budget", {"n": 5}, "Double it.\n" + _fence(), "one two three four five six\n" + _fence()),
    ("own:stem_quote", {"n": 3}, '"print twice its" value\n' + _fence(), "No quote.\n" + _fence()),
    ("keywords:existence", {"keywords": ["zebra"]}, "A zebra.\n" + _fence(), _fence(PROGRAM + "\n# zebra")),
    ("detectable_content:postscript", {"postscript_marker": "P.S."}, _fence() + "\nP.S. it doubles.", _fence()),
]  # fmt: skip


@pytest.mark.parametrize("rule_id, kwargs, good, bad", CODE_CASES, ids=[f"{c[0]}-{i}" for i, c in enumerate(CODE_CASES)])
def test_each_code_rule_holds_and_breaks_on_text_alone(rule_id, kwargs, good, bad):
    row = _code_row([rule_id], [kwargs])
    results = CODE["rule_results"]
    assert results(good, row) == {"own:single_code_block": True, rule_id: True}
    assert results(bad, row)[rule_id] is False


def test_each_code_rule_is_scored_through_the_grader():
    row = _code_row(["own:explanation_budget"], [{"n": 5}])
    assert code_rules_reward(["Double it.\n" + _fence(), "one two three four five six\n" + _fence()], extra_data=[row] * 2) == [
        1.0,
        0.5,
    ]


@pytest.mark.parametrize(
    "reply",
    [
        _fence() + "\n" + _fence("print(1)"),
        "```py\n" + PROGRAM + "\n```",
        "```\n" + PROGRAM + "\n```",
        "```python\n" + PROGRAM + "```",
        _fence() + " and more",
        "no code at all",
    ],
)
def test_one_python_block_or_the_single_code_block_rule_breaks(reply):
    assert CODE["rule_results"](reply, _code_row([], []))["own:single_code_block"] is False


def test_bullets_and_a_complexity_line_inside_the_program_are_not_prose():
    program = "# - read the number from input\n# - print twice its value\n# Time complexity: O(1)\n" + PROGRAM
    inside = "- read the number from input\n- print twice its value\nTime complexity: O(1)\n" + PROGRAM
    for code in (program, inside):
        results = CODE["rule_results"](_fence(code), _code_row(["own:approach_bullets", "own:complexity_line"], [{"k": 2}, {}]))
        assert results["own:approach_bullets"] is False and results["own:complexity_line"] is False


def test_every_drawn_code_row_validates():
    for i in range(400):
        draw = sir.draw_stage_rules(sir.CODE, "Read an integer and print twice its value, on one line.", random.Random(i))
        assert draw.ids[0] == "own:single_code_block" and draw.sentences[0] == sir.CODE_BLOCK_SENTENCE
        sir.check_stage_rules(sir.CODE, draw.ids)
        stage_rules.validate_stage_rows("code", [{"tests": TESTS, **sir.row_extra("x", draw)}])


def test_a_bad_ruled_row_fails_validation():
    with pytest.raises(ValueError, match="unknown own rule"):
        stage_rules.validate_stage_rows("code", [_code_row(["own:json_schema"], [{}])])
    with pytest.raises(ValueError, match="answer_only"):
        stage_rules.validate_stage_rows("maths", [{**_ruled(["own:check_line"], [{}]), "answer_only": 1.0}])
    with pytest.raises(ValueError, match="kwarg"):
        stage_rules.validate_stage_rows("maths", [_ruled(["own:numbered_steps"], [{"n": "two"}])])


# ---- the places that recognise a stage grader -----------------------------------------------------------------------------


def test_the_code_grader_dispatch_recognises_the_wrapper():
    assert uses_code_tests_reward([stage_rules.code_rules_reward_function()])
    assert uses_code_tests_reward([code_tests.code_tests_reward_function()])
    assert not uses_code_tests_reward([stage_rules.math_rules_reward_function()])
    from validator.tasks.models import grpo_requires_absolute_scoring

    dataset_type = GrpoDatasetType(field_prompt="prompt", reward_functions=[stage_rules.code_rules_reward_function()])
    assert grpo_requires_absolute_scoring(dataset_type)


def test_the_maths_gold_self_test_passes_on_a_set_with_ruled_rows():
    dataset_type = GrpoDatasetType(
        field_prompt="prompt", extra_column="extra_data", reward_functions=[stage_rules.math_rules_reward_function()]
    )
    ruled = _ruled(["own:numbered_steps"], [{"n": 3}], answer="42")
    records = [{"prompt": f"Q{i}", "extra_data": json.dumps(ruled if i % 2 else {"answer": "42"})} for i in range(6)]
    grpo_absolute.self_test(dataset_type.reward_functions, rows_from_records(records, dataset_type), dataset_type, 0)
    broken = [{"prompt": f"Q{i}", "extra_data": json.dumps({**ruled, "answer": None})} for i in range(4)]
    with pytest.raises(grpo_absolute.GrpoSelfTestFailed, match="gold answer"):
        grpo_absolute.self_test(dataset_type.reward_functions, rows_from_records(broken, dataset_type), dataset_type, 0)
    assert grpo_absolute._gold_pass_score(stage_rules.math_rules_reward_function(), ruled) == 0.5
    from validator.tasks.rewards.math_answer import math_answer_reward_function

    assert grpo_absolute._gold_pass_score(math_answer_reward_function(), ruled) == 1.0  # the plain grader: unchanged


# ---- review f781ac4f fixes ----------------------------------------------------------------------------------------------

ARG_STRLEN = 131072  # Linux MAX_ARG_STRLEN: the longest single env string a pod's exec accepts
ENV_HEADROOM = 2048  # fail here well before a pod would fail at exec


@pytest.mark.parametrize("factory", [stage_rules.code_rules_reward_function, stage_rules.math_rules_reward_function])
def test_the_stage_dataset_type_fits_one_env_string(factory):
    """docker_evaluation passes DATASET_TYPE as one env string; over MAX_ARG_STRLEN the pod never starts."""
    dataset_type = GrpoDatasetType(field_prompt="prompt", reward_functions=[factory()], extra_column="extra")
    assert len(dataset_type.model_dump_json().encode()) < ARG_STRLEN - ENV_HEADROOM


def test_both_stdlib_lists_agree():
    listed = stage_rules.CODE_RULES_REWARD_SOURCE.split("stdlib_modules = (", 1)[1].split(")", 1)[0]
    assert tuple(name.strip().strip('"') for name in listed.split(",")) == sir.STDLIB_MODULES


def test_typed_starter_code_keeps_stdlib_only():
    typed = (
        "from __future__ import annotations\nfrom typing import List\n\n\n"
        "def solve(xs: List[int]) -> int:\n    return sum(xs)\n"
    )
    row = _code_row(["own:stdlib_only"], [{}])
    assert CODE["rule_results"](_fence(typed), row) == {"own:single_code_block": True, "own:stdlib_only": True}


def test_the_opening_fence_must_open_its_line():
    assert CODE["split_code"]("Here: " + _fence()) is None
    assert CODE["split_code"]("Here:\n  " + _fence()) is not None

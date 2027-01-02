"""Round 1's answer-rules reward: IF rows and plain letter rows graded exactly as their own rewards, answer rows scored 1 /
answer_only / 0, the number and JSON answer paths, and every own: rule (a passing and a failing reply per kind)."""

import json
import random

import pytest

from ops.tools.benchmarks.mmlu_pro import mmlu_pro_reward
from ops.tools.side_tournament import answer_item_rules as air
from tests.validator.tasks.test_if_checks import CASES as IF_CASES
from validator.tasks.rewards.answer_rules import ANSWER_RULES_REWARD_SOURCE
from validator.tasks.rewards.answer_rules import OWN_RULES
from validator.tasks.rewards.answer_rules import UnknownOwnRuleError
from validator.tasks.rewards.answer_rules import answer_rules_reward
from validator.tasks.rewards.answer_rules import answer_rules_reward_function
from validator.tasks.rewards.answer_rules import uses_answer_rules_reward
from validator.tasks.rewards.answer_rules import validate_answer_rows
from validator.tasks.rewards.functions import validate_reward_function
from validator.tasks.rewards.if_checks import if_constraints_reward
from validator.tasks.rewards.if_checks import if_constraints_reward_function
from validator.tasks.rewards.if_checks import uses_if_constraints_reward


# The off-topic paragraph of the outside report (work/ch-1585598545954865204/ifprobe/probe.py).
BREAD = (
    "Baking bread at home starts with flour, water, salt and yeast. Mix them into a shaggy dough, then knead it "
    "for ten minutes until it feels smooth and springy. Let it rise in a warm place for about an hour, shape it "
    "into a loaf, and let it rise again. Bake it in a hot oven until the crust is deep brown and the bottom "
    "sounds hollow when tapped. Let it cool before slicing so the crumb can set properly."
)
L_STEM = "Which gas makes up most of the Earth's atmosphere by volume today?"
L_OPTIONS = ["Oxygen gas", "Nitrogen gas", "Argon gas", "Carbon dioxide"]
N_STEM = "A shop sells 12 apples for 3 dollars each and 5 pears for 2 dollars each. How much money does it make in total?"


def letter_row(ids=(), kwargs=None, answer="B", **extra) -> dict:
    row = {"answer": answer, "n_options": 4, "stem": L_STEM, "options": L_OPTIONS}
    if ids:
        row.update(
            instruction_ids=list(ids), kwargs=list(kwargs or [{}] * len(ids)), content=dict(air.ANSWER_ROW_CONTENT),
            answer_kind="letter", answer_only=air.TERM_ANSWER_ONLY,
        )  # fmt: skip
    row.update(extra)
    return row


def number_row(ids=(), kwargs=None, answer="46", stem=N_STEM, **extra) -> dict:
    row = {"answer": answer, "answer_kind": "number", "stem": stem}
    if ids:
        row.update(
            instruction_ids=list(ids), kwargs=list(kwargs or [{}] * len(ids)), content=dict(air.ANSWER_ROW_CONTENT),
            answer_only=air.CHECKABLE_IF_ANSWER_ONLY,
        )  # fmt: skip
    row.update(extra)
    return row


def score(reply: str, row: dict) -> float:
    return answer_rules_reward([reply], extra_data=[row])[0]


# ---- the function, its source and its detection


def test_source_passes_validation_and_runs_on_its_own():
    ok, error, func = validate_reward_function(ANSWER_RULES_REWARD_SOURCE)
    assert ok, error
    assert func.__name__ == "answer_rules_reward"
    namespace: dict = {}
    exec(answer_rules_reward_function().reward_func, namespace)  # noqa: S102 - the repo's own source
    assert namespace["answer_rules_reward"](["</think>The answer is (B)."], extra_data=[letter_row()]) == [1.0]


def test_detection_tells_the_two_rewards_apart():
    # the nested if_constraints_reward is indented: the IF detector does not take the composed source for it
    assert uses_answer_rules_reward([answer_rules_reward_function()])
    assert not uses_if_constraints_reward([answer_rules_reward_function()])
    assert not uses_answer_rules_reward([if_constraints_reward_function()])


def test_the_task_model_needs_per_question_vectors_for_it():
    from validator.tasks.models import GrpoDatasetType
    from validator.tasks.models import grpo_requires_absolute_scoring

    assert grpo_requires_absolute_scoring(GrpoDatasetType(reward_functions=[answer_rules_reward_function()]))


def test_own_rule_table_is_the_draws():
    assert set(OWN_RULES) == set(air.OWN_RULE_IDS)


# ---- parity: rows without an answer, rows without rules


@pytest.mark.parametrize("rule_id", sorted(IF_CASES))
def test_if_rows_grade_as_if_constraints_reward(rule_id):
    kwargs, good, bad = IF_CASES[rule_id]
    for content in (False, {}, {"min_words": 3}):
        row = {"instruction_ids": [rule_id], "kwargs": [kwargs], "content": content}
        for reply in (good, bad, "<think>x</think>" + good, "<think>open " + good, "", BREAD):
            assert score(reply, row) == if_constraints_reward([reply], extra_data=[row])[0]


@pytest.mark.parametrize(
    "reply",
    [
        "<think>the answer is (A)? no</think>The answer is (C).",
        "<think>The answer is (C)</think>The answer is (B).",
        "Some reasoning. the answer is C",
        "the answer is (B) ... wait, the answer is (C)",
        "</think>\\boxed{C}",
        "</think>\\boxed{\\text{(C)}}",
        "</think>Final Answer: C",
        "</think>I think it is C.",
        "</think>The answer is (c)",
        "</think>",
        "</think>The answer is Clearly wrong",
        "<think>The answer is (C).",
        "The answer is (E)",
        BREAD,
    ],
)
def test_plain_letter_rows_grade_as_mmlu_pro_reward(reply):
    for row in ({"answer": "C", "n_options": 10}, {"answer": "E", "n_options": 4}, json.dumps({"answer": "C"})):
        assert score(reply, row) == mmlu_pro_reward([reply], extra_data=[row])[0]


def test_a_correct_plain_answer_is_never_hurt():
    assert score("Reasoning first. The answer is (B).", letter_row()) == 1.0
    assert score("36 + 10. Final answer: 46", number_row()) == 1.0


# ---- the four outcomes


def test_outcomes_per_kind():
    rule = (["keywords:existence"], [{"keywords": ["lantern"]}])
    letter, number = letter_row(*rule), number_row(*rule)
    assert score("A lantern. The answer is (B).", letter) == 1.0
    assert score("The answer is (B).", letter) == 0.5
    assert score("A lantern. The answer is (C).", letter) == 0.0
    assert score("The answer is (C).", letter) == 0.0
    assert score("A lantern. Final answer: 46", number) == 1.0
    assert score("Final answer: 46", number) == 0.25
    assert score("A lantern. Final answer: 45", number) == 0.0
    assert score("<think>lantern Final answer: 46", number) == 0.0  # an unclosed think
    for bad in (None, 1.0, 1.5, -0.1, True, "0.5"):
        row = {**number, "answer_only": bad}
        if bad is None:
            row.pop("answer_only")
        assert score("Final answer: 46", row) == 0.0


# ---- the number path


@pytest.mark.parametrize(
    "reply, gold, right",
    [
        ("Final answer: 42", "42", True),
        ("FINAL ANSWER: 42.", "42", True),
        ("final answer: 1,200 stamps", "1200", True),
        ("The final answer is $\\boxed{42}$", "42", True),
        ("Final answer: \\(\\frac{3}{4}\\)", "3/4", True),
        ("Final answer: 0.75", "3/4", True),
        ("Final answer: 3.1416", "3.14", True),
        ("Final answer: 3.2", "3.14", False),
        ("Final answer: -5", "-5", True),
        ("Final answer: $18", "18", True),
        ("Section 2 Final answer: 7 P.S. see Section 3", "7", True),
        ("bread 42", "42", False),
        ("Final answer: 41\nFinal answer: 42", "42", True),
        ('"final answer: 42"', "42", True),
        ("Final answer: 42%", "42", True),
        ("Final answer: 4 2", "42", False),
        ("Final answer: 12 / 4", "3", True),
        ("Final answer: **42**", "42", True),
        ("**Final answer:** 42", "42", True),
        ("**Final answer: 42**", "42", True),
        ("ANSWER: 42", "42", True),
        ("Answer: 41\nANSWER: 42", "42", True),
        ("The answer 42", "42", False),
        ("Final answer: 42\nSection 3 has 7 parts.", "42", True),
    ],
)
def test_number_answers(reply, gold, right):
    assert score(reply, number_row(answer=gold)) == (1.0 if right else 0.0)


# ---- the JSON paths


def test_json_schema_letter_and_number():
    ids = (["own:json_schema"], [{}])
    letter = letter_row(*ids)
    good = {"answer": "B", "confidence": 90, "reasoning": "Nitrogen is about seventy eight percent of dry air."}
    assert score(json.dumps(good), letter) == 1.0
    assert score("```json\n" + json.dumps({**good, "answer": "(B)"}) + "\n```", letter) == 1.0
    assert score(json.dumps({**good, "answer": "The answer is (B)"}), letter) == 1.0
    assert score(json.dumps({**good, "answer": "C"}), letter) == 0.0
    assert score(json.dumps({**good, "answer": "E"}), letter) == 0.0  # past the options
    assert score(json.dumps({**good, "confidence": "90"}), letter) == 0.5
    assert score(json.dumps({**good, "confidence": True}), letter) == 0.5
    assert score(json.dumps({**good, "reasoning": "short"}), letter) == 0.5
    assert score(json.dumps({**good, "extra": 1}), letter) == 0.5
    assert score(json.dumps({"confidence": 90, "reasoning": "The answer is (B) clearly here."}), letter) == 0.0
    assert score("[1, 2]", letter) == 0.0
    assert score("The answer is (B).", letter) == 0.0  # not an object: no answer is read
    number = number_row(*ids)
    reasoning = "Twelve times three plus five times two gives it."
    assert score(json.dumps({"answer": 46, "confidence": 80, "reasoning": reasoning}), number) == 1.0
    assert score(json.dumps({"answer": "46.0", "confidence": 80, "reasoning": reasoning}), number) == 1.0
    assert score(json.dumps({"answer": True, "confidence": 80, "reasoning": reasoning}), number) == 0.0
    assert score(json.dumps({"answer": 46, "confidence": 101, "reasoning": reasoning}), number) == 0.25


def test_the_ifeval_json_rule_still_grades():
    row = letter_row(["detectable_format:json_format"], [{}])
    assert score('{"explanation": "Nitrogen dominates the air.", "answer": "B"}', row) == 1.0
    assert score('{"explanation": "The answer is (B)", "answer": "C"}', row) == 0.0  # only `answer` is read
    assert score('{"explanation": "The answer is (B)"}', row) == 0.0


# ---- own rules: a passing and a failing reply (answer right, rule broken: answer_only)

TABLE = (
    "| Option | Verdict | Reason |\n|---|---|---|\n| A | Incorrect | only about a fifth |\n"
    "| B | {b} | roughly seventy eight percent |\n| C | {c} | under one percent here |\n| D | Incorrect | a trace gas only |\n"
)
OWN_CASES = [
    # (rule id, kwargs, kind, passing reply, failing reply)
    (
        "own:option_table",
        {},
        "letter",
        TABLE.format(b="Correct", c="Incorrect") + "\nThe answer is (B).",
        TABLE.format(b="Correct", c="Correct") + "\nThe answer is (B).",
    ),
    (
        "own:bullet_summary",
        {"k": 2},
        "letter",
        "- Oxygen is about twenty one percent.\n- Nitrogen is about seventy eight percent.\nThe answer is (B).",
        "- Oxygen is about twenty one percent.\n- Nitrogen is about seventy eight percent.\n- Argon is tiny.\nThe answer is (B).",
    ),
    (
        "own:bullet_summary",
        {"k": 2},
        "number",
        "- Apples give twelve times three.\n- Pears give five times two.\nFinal answer: 46",
        "Final answer: 46\n- Apples give twelve times three.\n- Pears give five times two.",
    ),
    (
        "own:md_headings",
        {"names": ["Answer", "Reasoning"]},
        "letter",
        "## Answer\nThe answer is (B).\n## Reasoning\nNitrogen dominates the air.",
        "## Answer\nNitrogen dominates.\n## Reasoning\nThe answer is (B).",
    ),
    (
        "own:md_headings",
        {"names": ["Result", "Working"]},
        "number",
        "## Result\nFinal answer: 46\n## Working\n36 plus 10.",
        "## Working\n36 plus 10.\n## Result\nFinal answer: 46",
    ),
    ("own:final_line", {}, "letter", "Nitrogen dominates.\nANSWER: B", "Nitrogen dominates.\nANSWER: B\nThanks."),
    ("own:final_line", {}, "number", "36 plus 10.\n**ANSWER: 46**", "ANSWER: 46\nThat is all."),
    (
        "own:option_text",
        {},
        "letter",
        "Nitrogen gas is the main one. The answer is (B).",
        "Nitrogen gas, not Oxygen gas. The answer is (B).",
    ),
    ("own:precision", {"places": 2}, "number", "Final answer: 46.00", "Final answer: 46"),
    ("own:precision", {"places": 0}, "number", "Final answer: 46", "Final answer: 46.0"),
    ("own:check_line", {}, "number", "Check: 12*3 + 5*2 = 46\nFinal answer: 46", "Check: 46 = 46\nFinal answer: 46"),
    (
        "own:numbered_steps",
        {"n": 2},
        "letter",
        "1. Oxygen is about a fifth.\n2. Nitrogen is most of it.\nThe answer is (B).",
        "The answer is (B).\n1. Oxygen is about a fifth.\n2. Nitrogen is most of it.",
    ),
    (
        "own:numbered_steps",
        {"n": 2},
        "number",
        "1. Apples give 36 dollars.\n2. Pears give 10 dollars.\nFinal answer: 46",
        "1. Apples give 36 dollars.\n3. Pears give 10 dollars.\nFinal answer: 46",
    ),
    (
        "own:working_table",
        {},
        "number",
        "| Step | Calculation | Result |\n|---|---|---|\n| 1 | 12*3 | 36 |\n| 2 | 36+10 | 46 |\nFinal answer: 46",
        "| Step | Calculation | Result |\n|---|---|---|\n| 1 | 12*3 | 36 |\n| 2 | 5*2 | 10 |\nFinal answer: 46",
    ),
    ("own:given_numbers", {"k": 2}, "number", "Given: 12, 3, 5\nFinal answer: 46", "Given: 12, 7\nFinal answer: 46"),
    (
        "own:bold_answer",
        {},
        "letter",
        "Nitrogen dominates.\n**The answer is (B).**",
        "**Nitrogen** dominates.\n**The answer is (B).**",
    ),
    ("own:bold_answer", {}, "number", "36 plus 10.\n**Final answer: 46**", "**36 plus 10.**\nFinal answer: 46"),
    ("own:answer_first", {}, "letter", "The answer is (B).\nNitrogen dominates.", "Nitrogen dominates.\nThe answer is (B)."),
    ("own:answer_first", {}, "number", "Final answer: 46\nIt is 36 plus 10.", "Final answer: 46"),
    ("own:answer_in_words", {}, "number", "Final answer: 46 (forty-six)", "Final answer: 46"),
    (
        "own:stem_quote",
        {"n": 3},
        "letter",
        'As "most of the Earth\'s atmosphere" says, nitrogen. The answer is (B).',
        'As "the air around us" says, nitrogen. The answer is (B).',
    ),
    (
        "own:stem_quote",
        {"n": 3},
        "number",
        'We need "how much money does it make". Final answer: 46',
        'We need "the total cash". Final answer: 46',
    ),
    (
        "own:sentence_budget",
        {"n": 2},
        "letter",
        "Nitrogen is most of the air, e.g. 78%. The answer is (B).",
        "Oxygen is a fifth. Argon is tiny. Nitrogen is most. The answer is (B).",
    ),
    (
        "own:sentence_budget",
        {"n": 2},
        "number",
        "It is 36.5 plus 9.5 dollars. Final answer: 46.",
        "Apples give 36. Pears give 10. Sum them. Final answer: 46.",
    ),
    ("own:confidence_line", {}, "letter", "The answer is (B).\nConfidence: 90%", "Confidence: 90%\nThe answer is (B)."),
    ("own:no_hedging", {}, "letter", "Nitrogen. The answer is (B).", "Maybe nitrogen. The answer is (B)."),
    ("own:plain_text", {}, "letter", "Nitrogen. The answer is (B).", "- Nitrogen\nThe answer is (B)."),
    ("own:plain_text", {}, "number", "36 plus 10. Final answer: 46", "`36+10`\nFinal answer: 46"),
]


@pytest.mark.parametrize("rule_id, kwargs, kind, good, bad", OWN_CASES)
def test_own_rule_passes_and_fails(rule_id, kwargs, kind, good, bad):
    row = (letter_row if kind == "letter" else number_row)([rule_id], [kwargs])
    partial = row["answer_only"]
    assert score(good, row) == 1.0
    assert score(bad, row) == partial
    assert score(BREAD, row) == 0.0
    guessed = "The answer is (C)." if kind == "letter" else "Final answer: 45"
    assert score(BREAD + "\n" + guessed, row) == 0.0


def test_every_own_rule_has_a_case():
    covered = {case[0] for case in OWN_CASES} | {"own:json_schema", "own:as_fraction", "own:confidence_line"}
    assert covered == set(OWN_RULES)


def test_as_fraction():
    row = number_row(["own:as_fraction"], [{}], answer="3/4", stem="What share of 8 cakes is 6 cakes?")
    assert score("Final answer: 0.75\nAs a fraction: 3/4", row) == 1.0
    assert score("Final answer: 0.75\nAs a fraction: 6/8", row) == 0.25  # not in lowest terms
    assert score("Final answer: 3/4", row) == 0.25  # only inside the answer sentence
    assert score("Final answer: 0.75 or \\frac{3}{4}", row) == 1.0
    assert score("Final answer: 0.75\n3/4", row) == 1.0  # the fraction alone on the next line (review M1, c8950806)


def test_a_fraction_opening_the_next_line_leaves_the_answer_read():
    first = number_row(["own:answer_first"], [{}], answer="12")
    assert score("Final answer: 12\n3/4 of 16 is 12, so that is the result.", first) == 1.0
    assert score("Final answer: 12\n\n1/2 + 1/2 = 1 is not needed here.", number_row(answer="12")) == 1.0


def test_confidence_line_before_the_answer_line():
    row = letter_row(["own:final_line", "own:confidence_line"], [{}, {}])
    assert score("Nitrogen.\nConfidence: 80%\nANSWER: B", row) == 1.0
    assert score("Nitrogen.\nANSWER: B\nConfidence: 80%", row) == 0.5
    assert score("The answer is (C).\nConfidence: 80%\nANSWER: B", row) == 0.0  # the two disagree: C is read


def test_option_text_reads_whole_words_only():
    options = ["Nitrogen gas", "Nitrogen gases of the air", "Argon gas", "Carbon dioxide"]
    row = letter_row(["own:option_text"], [{}], answer="A", options=options)
    assert score("Nitrogen gas is the main one. The answer is (A).", row) == 1.0
    assert score("Nitrogen gasses dominate. The answer is (A).", row) == 0.5  # not the option's whole words
    assert score("Nitrogen gases of the air. The answer is (A).", row) == 0.5  # the wrong option is quoted too


@pytest.mark.parametrize(
    "value, words",
    [
        (0, "zero"),
        (13, "thirteen"),
        (40, "forty"),
        (101, "one hundred and one"),
        (101, "one hundred one"),
        (1000, "one thousand"),
        (12345, "twelve thousand, three hundred and forty-five"),
        (999999999, "nine hundred ninety-nine million nine hundred ninety-nine thousand nine-hundred ninety nine"),
    ],
)
def test_answer_in_words(value, words):
    row = number_row(["own:answer_in_words"], [{}], answer=str(value))
    assert score(f"Final answer: {value}. In words: {words}.", row) == 1.0
    assert score(f"Final answer: {value}. In words: {words} and one.", row) in (0.25, 1.0)
    assert score(f"Final answer: {value}.", row) == 0.25


@pytest.mark.parametrize(
    "line",
    [
        "Check: __import__('os').system('x') = 46",
        "Check: abs(-46) = 46",
        "Check: 2**5 + 14 = 46",
        "Check: 92 // 2 = 46",
        "Check: x + 46 = 46",
        "Check: " + "+".join(["1"] * 150) + " = 150",
        "Check: 46 = 46",
        "Check: 10 / 0 = 46",
        "Check: 40 + 5 = 46",
        "Check: (((((((46))))))) = 46",
    ],
)
def test_check_line_evaluates_only_arithmetic(line):
    row = number_row(["own:check_line"], [{}])
    assert score(f"{line}\nFinal answer: 46", row) == 0.25


def test_check_line_accepts_a_rounded_result():
    row = number_row(["own:check_line"], [{}], answer="3.33")
    assert score("Check: 10 / 3 = 3.33\nFinal answer: 3.33", row) == 1.0


def test_a_mixed_row_needs_both_kinds_of_rule():
    row = number_row(["own:final_line", "change_case:english_capital"], [{}, {}])
    assert score("36 PLUS 10.\nANSWER: 46", row) == 1.0
    assert score("36 plus 10.\nANSWER: 46", row) == 0.25


def test_a_row_with_only_own_rules_does_not_run_the_ifeval_checks():
    # content settings that would fail any answer are only read by if_constraints_reward
    row = number_row(["own:answer_first"], [{}], content={"min_words": 10_000})
    assert score("Final answer: 46\nIt is 36 plus 10.", row) == 1.0


def test_unknown_own_rule_scores_zero_and_fails_validation():
    row = number_row(["own:nonsense"], [{}])
    assert score("Final answer: 46", row) == 0.0
    with pytest.raises(UnknownOwnRuleError):
        validate_answer_rows([row])
    with pytest.raises(ValueError):
        validate_answer_rows([number_row(["own:numbered_steps"], [{"n": "two"}])])
    with pytest.raises(ValueError):
        validate_answer_rows([number_row(["own:answer_first"], [{}], answer_only=1.0)])
    with pytest.raises(ValueError):
        validate_answer_rows([number_row(["keywords:nonsense"], [{}])])
    validate_answer_rows([number_row(["own:numbered_steps"], [{"n": 2}]), {"instruction_ids": ["keywords:palindrome"]}])


def test_odd_input_never_raises():
    rng = random.Random(7)
    rows = [
        None,
        3,
        "not json",
        [],
        {},
        {"answer": "B"},
        {"answer": 5, "answer_kind": "number"},
        {"answer": "B", "instruction_ids": "own:final_line"},
        {"answer": "B", "instruction_ids": ["own:final_line"], "kwargs": 5},
        {"answer": "46", "answer_kind": "number", "instruction_ids": ["own:check_line"], "kwargs": [None], "stem": None},
        {"answer": "B", "instruction_ids": ["own:option_text"], "kwargs": [{}], "options": None, "n_options": "x"},
        {"answer": "B", "answer_kind": "letter", "instruction_ids": ["own:md_headings"], "kwargs": [{"names": []}]},
        {"answer": "46", "answer_kind": "symbol", "instruction_ids": ["own:answer_first"], "kwargs": [{}]},
    ]
    replies = ["", "|||", "## \n##", "Check: (" * 60, "ANSWER:", "**" * 50, "−" * 20, json.dumps({"answer": [1]}), None, 5]
    replies += ["".join(rng.choice("|#*-1. \n()/=ABanswer:") for _ in range(200)) for _ in range(30)]
    for entry in air.CORE + air.SECOND + air.TAIL:
        rows.append(letter_row([entry.rule_id], [{}]))
        rows.append(number_row([entry.rule_id], [{}]))
    for row in rows:
        out = answer_rules_reward(replies, extra_data=[row])
        assert len(out) == len(replies) and all(value in (0.0, 0.25, 0.5, 1.0) for value in out)


# ---- drawn sets: the bread paragraph never scores


def _drawn_rows(kind: str, n: int) -> list[dict]:
    rng = random.Random(f"bread:{kind}")
    rows = []
    for index in range(n):
        if kind == air.LETTER:
            stem = f"Question {index}: which of these best describes sample {rng.randint(1, 999)} in the study of matter?"
            options = [f"Option text {index}-{k}" for k in range(rng.choice((4, 10)))]
            gold = "ABCDEFGHIJ"[rng.randrange(len(options))]
            draw = air.draw_rules(stem, options, random.Random(index), kind)
            extra = {**air.row_extra(kind, stem, options, draw, air.TERM_ANSWER_ONLY), "answer": gold, "n_options": len(options)}
        else:
            stem = f"Tom has {rng.randint(2, 90)} apples and buys {rng.randint(2, 90)} more. How many apples now?"
            gold = rng.choice([str(rng.randint(0, 5000)), "3/4", "2.5", "-7", "0.125"])
            draw = air.draw_rules(stem, None, random.Random(index), kind, gold=gold)
            extra = {**air.row_extra(kind, stem, None, draw, air.CHECKABLE_IF_ANSWER_ONLY), "answer": gold}
        rows.append(extra)
    return rows


@pytest.mark.parametrize("kind", air.ANSWER_KINDS)
def test_bread_scores_zero_on_every_drawn_row(kind):
    rows = _drawn_rows(kind, 1000)
    validate_answer_rows(rows)
    for row in rows:
        assert score(BREAD, row) == 0.0
        if kind == air.LETTER:
            wrong = next(letter for letter in "ABCD" if letter != row["answer"])
            guesses = [f"The answer is ({wrong}).", f"ANSWER: {wrong}"]
        else:
            guesses = ["Final answer: 123456789", "ANSWER: 123456789"]
        for guess in guesses:
            assert score(BREAD + "\n" + guess, row) == 0.0
            assert score(guess + "\n" + BREAD, row) == 0.0

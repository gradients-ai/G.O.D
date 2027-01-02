"""The maths and code stages' rule checks on hostile replies: every check is linear (150,000-character adversarial replies
are checked in under a second on every rule, a 1 MB program too), and the maths box reader finds what the maths grader's
last_boxed finds (a seeded fuzz against its code, kept here verbatim)."""

import random
import time

import pytest

from validator.tasks.rewards.stage_rules import code_rules_reward
from validator.tasks.rewards.stage_rules import math_rules_reward


MATHS = math_rules_reward([], _parts=True)
CODE = code_rules_reward([], _parts=True)
N = 150_000
STEM = "A shop sells 12 pens for 3 dollars each and 4 books for 10 dollars each. What is the total in dollars?"


def old_last_boxed(text):
    """math_boxed_answer_reward's last_boxed and balanced_content (validator/tasks/rewards/math_answer.py), verbatim."""

    def balanced_content(text, start):
        depth = 1
        index = start
        while index < len(text):
            if text[index] == "\\" and index + 1 < len(text):
                index += 2
                continue
            if text[index] == "{":
                depth += 1
            elif text[index] == "}":
                depth -= 1
                if depth == 0:
                    return text[start:index]
            index += 1
        return None

    opening = "\\boxed{"
    start = text.rfind(opening)
    while start != -1:
        content = balanced_content(text, start + len(opening))
        if content is not None:
            return opening + content + "}"
        start = text.rfind(opening, 0, start)
    return None


TOKENS = ["\\boxed{", "{", "}", "\\", "\\{", "\\}", "a", "1", " ", "\n", "\\frac", "boxed{", "\\\\"]


def test_the_box_reader_finds_what_the_graders_last_boxed_finds():
    rng = random.Random(7)
    for _ in range(30_000):
        text = "".join(rng.choice(TOKENS) for _ in range(rng.randint(1, 16)))
        found = MATHS["box_span"](text)
        assert (None if found is None else "\\boxed{" + found[2] + "}") == old_last_boxed(text), repr(text)
        if found is not None:
            assert text[found[0] : found[1]] == "\\boxed{" + found[2] + "}"


HOSTILE = {
    "spaces": " " * N,
    "newlines": "\n" * N,
    "open boxes": "\\boxed{" * (N // 7),
    "open braces": "{" * N,
    "backslashes": "\\" * N,
    "bullets": "- a\n" * (N // 4),
    "numbered": "1. a b c\n" * (N // 9),
    "headings": "## a\n" * (N // 5),
    "pipes": "|" * N,
    "table rows": "| 1 | 2 | 3 |\n" * (N // 14),
    "quotes": '"a' * (N // 2),
    "check lines": "Check: 1+" * (N // 9),
    "given lines": "Given: 1 2\n" * (N // 11),
    "confidence + spaces": "Confidence: 80" + " " * N + "x",
    "hashes": "#" * N,
    "fences": "```" * (N // 3),
    "fence then spaces": "```python" + " " * N,
    "imports": "import a, " * (N // 10),
    "defs": "def solve(\n" * (N // 11),
    "triple quotes": '"""' * (N // 3),
    "time complexity": "Time complexity: O(" * (N // 19),
    "digits": "1" * N,
}

MATHS_KWARGS = {
    "own:bullet_summary": {"k": 2}, "own:md_headings": {"names": ["Working", "Result"]}, "own:numbered_steps": {"n": 3},
    "own:given_numbers": {"k": 2}, "own:stem_quote": {"n": 3}, "own:precision": {"places": 2},
}  # fmt: skip
CODE_KWARGS = {
    "own:code_position": {"where": "first"}, "own:md_headings": {"names": ["Approach", "Code"]},
    "own:approach_bullets": {"k": 2}, "own:named_function": {"name": "solve"}, "own:max_lines": {"n": 60},
    "own:explanation_budget": {"n": 50}, "own:stem_quote": {"n": 3},
}  # fmt: skip
IFEVAL = {
    "keywords:existence": {"keywords": ["zebra"]},
    "keywords:frequency": {"keyword": "zebra", "relation": "at least", "frequency": 2},
    "keywords:palindrome": None,
    "first_word:first_word_answer": {"first_word": "zebra"},
    "detectable_format:title": None,
    "length_constraints:number_words": {"relation": "at most", "num_words": 200},
    "punctuation:punctuation_exclamation": None,
    "detectable_format:number_highlighted_sections": {"num_highlights": 2},
    "detectable_content:postscript": {"postscript_marker": "P.S."},
}


def _maths_rows():
    rows = [{"instruction_ids": [rid], "kwargs": [MATHS_KWARGS.get(rid, {})]} for rid in MATHS["checks"]]
    rows += [{"instruction_ids": [rid], "kwargs": [kw]} for rid, kw in IFEVAL.items() if rid != "detectable_content:postscript"]
    return [{**row, "answer": "76", "answer_only": 0.5, "stem": STEM} for row in rows]


def _code_rows():
    rows = [
        {"instruction_ids": ["own:single_code_block", rid], "kwargs": [{}, CODE_KWARGS.get(rid, {})]} for rid in CODE["checks"]
    ]
    rows += [
        {"instruction_ids": ["own:single_code_block", rid], "kwargs": [{}, IFEVAL[rid]]}
        for rid in ("keywords:existence", "detectable_content:postscript")
    ]
    return [{**row, "answer_only": 0.5, "stem": STEM} for row in rows]


def _timed(check, text, row, name):
    start = time.perf_counter()
    check(text, row)
    elapsed = time.perf_counter() - start
    assert elapsed < 1.0, f"{name} on {row['instruction_ids']} took {elapsed:.2f} s"


@pytest.mark.parametrize("name", sorted(HOSTILE))
def test_a_hostile_reply_is_checked_in_under_a_second_on_every_maths_rule(name):
    for text in (HOSTILE[name], HOSTILE[name] + "\n\\boxed{76}", "\\boxed{76}\n" + HOSTILE[name]):
        assert len(text) >= N - 20
        for row in _maths_rows():
            _timed(MATHS["rule_results"], text, row, name)
            _timed(MATHS["rules_hold"], text, row, name)


@pytest.mark.parametrize("name", sorted(HOSTILE))
def test_a_hostile_reply_is_checked_in_under_a_second_on_every_code_rule(name):
    program = "```python\nprint(1)\n```"
    for text in (
        HOSTILE[name],
        HOSTILE[name] + "\n" + program,
        program + "\n" + HOSTILE[name],
        "```python\n" + HOSTILE[name] + "\n```",
    ):
        for row in _code_rows():
            _timed(CODE["rule_results"], text, row, name)
            _timed(CODE["rules_hold"], text, row, name)


@pytest.mark.parametrize("name", sorted(set(HOSTILE) - {"open boxes"}))
def test_the_whole_maths_reward_on_a_hostile_reply_with_a_right_box(name):
    """The wrapper end to end (the grader first). "open boxes" is left out: the maths grader's own last_boxed (unchanged,
    math_answer.py) is quadratic on thousands of unclosed boxes; the rule checks above are not."""
    text = HOSTILE[name] + "\n\\boxed{76}"
    rows = _maths_rows()
    start = time.perf_counter()
    scores = math_rules_reward([text] * len(rows), extra_data=rows)
    assert time.perf_counter() - start < 1.0 * len(rows)
    assert set(scores) <= {0.5, 1.0}


def test_a_1_mb_program_is_checked_in_linear_time():
    program = "def solve():\n" + "    x = 1  # import os; - a b c; Time complexity: O(n)\n" * 20_000 + "solve()\n"
    assert len(program) > 1_000_000
    reply = "- read the input line\n- print the answer\n```python\n" + program + "```\nTime complexity: O(n)"
    for row in _code_rows():
        _timed(CODE["rule_results"], reply, row, "1 MB program")

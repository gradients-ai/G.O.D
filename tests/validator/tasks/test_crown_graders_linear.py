"""The crown graders' reply patterns are linear and give the results of the patterns they replaced (review M3 and M4 at
c8950806): four IFEval checks of if_constraints_reward (json_format's closing fence, postscript, number_bullet_lists,
title) and mmlu_pro_reward's two "answer" letter rules. The old patterns are kept here verbatim as the reference; a
seeded fuzz of short random and adversarial replies (short enough for the old patterns to finish) gives the same
matches, and 150,000-character hostile replies grade in under a second."""

import inspect
import json
import random
import re
import textwrap
import time

import pytest

from ops.tools.benchmarks.mmlu_pro import mmlu_pro_reward
from validator.tasks.rewards.if_checks import if_constraints_reward


N = 150_000

# ---- the old patterns (if_checks.py and mmlu_pro.py at c8950806), verbatim


def old_json_value(text):
    value = text.strip()
    value = re.sub(r"^```(?:json|JSON)?\s*", "", value)
    value = re.sub(r"\s*```$", "", value)
    try:
        return json.loads(value)
    except ValueError:
        return None


def old_postscript_pattern(marker):
    marker = str(marker).strip()
    if marker.upper() == "P.P.S":
        return r"^\s*p\.\s?p\.\s?s\.?(.*)$"
    if marker.upper() == "P.S.":
        return r"^\s*p\.\s?s\.(.*)$"
    return r"^\s*" + re.escape(marker.lower()) + r"(.*)$"


def old_postscripts(r, marker):
    return re.findall(old_postscript_pattern(marker), r.lower(), flags=re.MULTILINE)


def old_bullets(r):
    return re.findall(r"^\s*\*[^\*].*$", r, re.MULTILINE) + re.findall(r"^\s*-.*$", r, re.MULTILINE)


def old_titles(r):
    return re.findall(r"<<([^\n]+?)>>", r)


OLD_LETTER_RULES = (
    re.compile(r"(?i:answer\s+is)\s*:?\s*\(?\s*([A-J])\s*\)?(?![A-Za-z])"),
    re.compile(r"\\boxed\{\s*(?:\\text\{\s*)?\(?([A-J])\)?\s*\}"),
    re.compile(r"(?i:answer)\s*:\s*\(?\s*([A-J])\s*\)?(?![A-Za-z])"),
)


def has_word(text):
    return re.search(r"[^\W_]", text) is not None


# ---- the new helpers, run from the graders' own source (they live inside the self-contained functions)


def _inner(function, first: str, last: str) -> dict:
    """Exec the lines of function's body from the one starting with `first` up to the one starting with `last`."""
    body = textwrap.dedent(inspect.getsource(function).split('"""', 2)[2])
    lines = body.split("\n")
    start = next(i for i, line in enumerate(lines) if line.startswith(first))
    end = next(i for i, line in enumerate(lines) if i > start and line.startswith(last))
    namespace = {"re": re, "json": json}
    exec("\n".join(lines[start:end]), namespace)  # noqa: S102 - the repo's own source
    return namespace


IF_PARTS = {
    **_inner(if_constraints_reward, "space = ", "def json_strings"),
    **_inner(if_constraints_reward, "def titles", "def title("),
}
MMLU_RULES = _inner(mmlu_pro_reward, "letter_end = ", "def final_answer")["rules"]
line_findall, titles, json_value = IF_PARTS["line_findall"], IF_PARTS["titles"], IF_PARTS["json_value"]

LINE_RESTS = [r"\*[^\*].*$", r"-.*$", r"p\.\s?p\.\s?s\.?(.*)$", r"p\.\s?s\.(.*)$"]
MARKERS = ["P.S.", "P.P.S", "p.s.", "Note:", "-", "*", "ps", "p.s", "", "N.B."]
LINE_RESTS += [re.escape(m.lower()) + r"(.*)$" for m in MARKERS if m.upper() not in ("P.S.", "P.P.S")]

SPACES = [" ", "  ", "\t", "\n", "\n\n", "\r", "\r\n", "\x0b", "\x0c", "\x1c", "\x1f", "\x85", "\u00a0", "\u2028", "\u3000"]
IF_TOKENS = SPACES * 2 + [
    "*", "**", "***", "-", "- ", "* ", "p", "P", ".", "s", "S", "p.s.", "P.S.", "p. s.", "p.p.s", "P.P.S.", "p.\ns.", "ps",
    "note:", "Note:", "n.b.", "<<", ">>", "<", ">", "<<a>>", "a", "word", "x1", "_", "```", "```json", "```JSON", "json",
    "{", "}", "[", "]", '"', '"a"', ":", ",", "1", "null", "NaN", '{"a": "b"}', "[1]", '["w"]',
]  # fmt: skip
MMLU_TOKENS = SPACES + [
    "answer", "Answer", "ANSWER", " answer", "answer is", "The answer is", "the answer is", " is", "is", ":", "(", ")",
    "( ", " )", "A", "B", "C", "J", "K", "a", "x", "I", "\\boxed{", "\\text{", "}", ".", "Answer:", "**", "</think>",
]  # fmt: skip


def _random(n: int, seed: int, tokens, longest: int = 16) -> list[str]:
    rng = random.Random(seed)
    return ["".join(rng.choice(tokens) for _ in range(rng.randint(1, longest))) for _ in range(n)]


def _adversarial(n: int, seed: int, tokens) -> list[str]:
    """Long whitespace runs (mixed kinds, across lines) between the tokens the patterns read."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        parts = []
        for _ in range(rng.randint(1, 6)):
            parts.append("".join(rng.choice(SPACES) for _ in range(rng.randint(0, 30))))
            parts.append("".join(rng.choice(tokens) for _ in range(rng.randint(0, 3))))
        out.append("".join(parts))
    return out


def _replies(seed: int, tokens) -> list[str]:
    return _random(25_000, seed, tokens) + _adversarial(15_000, seed + 100, tokens)


# ---- the same results


def test_the_whitespace_class_is_the_strip_whitespace():
    """The reply is str.strip()-ed before the checks and the old patterns read \\s: both mean the same characters."""
    assert all(bool(re.match(r"\s", chr(c))) == chr(c).isspace() for c in range(0x110000))


def test_the_line_reader_finds_what_the_old_multiline_patterns_found():
    for text in _replies(1, IF_TOKENS):
        for rest in LINE_RESTS:
            assert line_findall(re.compile(rest, re.MULTILINE), text) == re.findall(r"^\s*" + rest, text, re.MULTILINE), (
                rest,
                text,
            )


def test_titles_and_the_json_value_are_read_as_before():
    for text in _replies(2, IF_TOKENS):
        assert titles(text) == old_titles(text), repr(text)
        assert repr(json_value(text)) == repr(old_json_value(text)), repr(text)
    for text in _replies(3, ["<<", ">>", "<", ">", "a", "\n", " ", "<<<", ">>>"]):
        assert titles(text) == old_titles(text), repr(text)


def _if_row(instruction_id, kwargs):
    return {"instruction_ids": [instruction_id], "kwargs": [kwargs], "content": False}


def _old_if_grade(instruction_id, kwargs, text):
    r = text.strip()
    if not r:
        return 0.0
    if instruction_id == "detectable_format:json_format":
        value = old_json_value(r)
        strings = []

        def walk(v):
            if isinstance(v, str):
                strings.append(v)
            elif isinstance(v, dict):
                for key, item in v.items():
                    walk(key)
                    walk(item)
            elif isinstance(v, list):
                for item in v:
                    walk(item)

        walk(value)
        held = isinstance(value, (dict, list)) and bool(value) and any(has_word(s) for s in strings)
    elif instruction_id == "detectable_content:postscript":
        held = any(has_word(rest) for rest in old_postscripts(r, kwargs["postscript_marker"]))
    elif instruction_id == "detectable_format:number_bullet_lists":
        bullets = old_bullets(r)
        held = len(bullets) == int(kwargs["num_bullets"]) and all(has_word(b) for b in bullets)
    else:
        held = any(has_word(t) for t in old_titles(r))
    return 1.0 if held else 0.0


def test_the_four_ifeval_checks_grade_as_before():
    rng = random.Random(4)
    for text in _replies(5, IF_TOKENS):
        bullets = len(old_bullets(text.strip())) + rng.choice((-1, 0, 0, 1))
        cases = [
            ("detectable_format:json_format", {}),
            ("detectable_content:postscript", {"postscript_marker": rng.choice([m for m in MARKERS if m])}),
            ("detectable_format:number_bullet_lists", {"num_bullets": bullets}),
            ("detectable_format:title", {}),
        ]  # fmt: skip
        for instruction_id, kwargs in cases:
            if kwargs.get("num_bullets", 1) < 0:
                continue
            new = if_constraints_reward([text], extra_data=[_if_row(instruction_id, kwargs)])[0]
            assert new == _old_if_grade(instruction_id, kwargs, text), (instruction_id, kwargs, text)


def _matches(pattern, text):
    return [(m.group(1), m.span()) for m in pattern.finditer(text)]


def _old_mmlu_grade(text, gold, n_options=10):
    _, close, after = text.rpartition("</think>")
    text = after if close else text
    letter = None
    for rule in OLD_LETTER_RULES:
        found = rule.findall(text)
        if found:
            letter = found[-1]
            break
    valid = letter is not None and "ABCDEFGHIJ".index(letter) < n_options
    return 1.0 if valid and letter == gold else 0.0


def test_the_mmlu_pro_letter_rules_find_what_the_old_ones_found_letter_and_span():
    for text in _replies(6, MMLU_TOKENS):
        for new, old in zip(MMLU_RULES, OLD_LETTER_RULES):
            assert _matches(new, text) == _matches(old, text), repr(text)


def test_mmlu_pro_reward_grades_as_before():
    rng = random.Random(7)
    for text in _random(20_000, 8, MMLU_TOKENS) + _adversarial(10_000, 9, MMLU_TOKENS):
        gold, n_options = rng.choice("ABCJ"), rng.choice((4, 10))
        new = mmlu_pro_reward([text], extra_data=[{"answer": gold, "n_options": n_options}])[0]
        assert new == _old_mmlu_grade(text, gold, n_options), repr(text)


# ---- linear on hostile replies

IF_HOSTILE = {
    "title <<": "<<" * (N // 2),
    "title <<a on many lines": "<<a\n" * (N // 4),
    "title <<a>> pairs": "<<a>>" * (N // 5),
    "title << then >> far": "<<" * (N // 4) + "\n" * (N // 2) + ">>",
    "title <<a then >> on each line": "<<a" * (N // 6) + "\n>>" * (N // 6),
    "newlines": "a" + "\n" * N + "b",
    "spaces": "a" + " " * N + "b",
    "space newline": "a" + " \n" * (N // 2) + "b",
    "mixed runs": "a" + "\n \t\r\x0b\x0c\u00a0" * (N // 7) + "b",
    "bullets": "* a\n" * (N // 4),
    "star newline": "*\n" * (N // 2),
    "dashes": "-\n" * (N // 2),
    "ps": "p.s.\n" * (N // 5),
    "p. newline": "p.\n" * (N // 3),
    "fence + spaces": "```json\n{" + " " * N + "}\n```",
    "fence + spaces no close": "```json" + " " * N + "x",
    "spaces + fence": "x" + " " * N + "```",
    "fences": "```" * (N // 3),
}
IF_IDS = [
    ("detectable_format:json_format", {}),
    ("detectable_content:postscript", {"postscript_marker": "P.S."}),
    ("detectable_content:postscript", {"postscript_marker": "P.P.S"}),
    ("detectable_content:postscript", {"postscript_marker": "Note:"}),
    ("detectable_format:number_bullet_lists", {"num_bullets": 2}),
    ("detectable_format:title", {}),
]
MMLU_HOSTILE = {
    "answer is + newlines": "The answer is" + "\n" * N,
    "answer is + spaces": "The answer is" + " " * N + "x",
    "answer: + spaces": "Answer:" + " " * N,
    "answer: + newlines + x": "Answer:" + "\n" * N + "x",
    "answer is ( + spaces": "answer is (" + " " * N + "b",
    "answer is : ( + runs": "answer is" + " " * (N // 3) + ":" + " " * (N // 3) + "(" + " " * (N // 3),
    "letter + spaces + letter": "The answer is A" + " " * N + "b",
    "answer + spaces": "answer" + " " * N,
    "repeated answer is": "answer is " * (N // 10),
    "repeated answer:": "Answer: " * (N // 8),
    "boxed + spaces": "\\boxed{" + " " * N,
}


@pytest.mark.parametrize("name", sorted(IF_HOSTILE))
def test_a_hostile_reply_grades_the_four_ifeval_checks_in_under_a_second(name):
    text = IF_HOSTILE[name]
    assert len(text) >= N - 20
    for instruction_id, kwargs in IF_IDS:
        for content in (False, None):
            row = _if_row(instruction_id, kwargs)
            if content is None:
                row.pop("content")
            start = time.perf_counter()
            if_constraints_reward([text], extra_data=[row])
            elapsed = time.perf_counter() - start
            assert elapsed < 1.0, f"{name} on {instruction_id} took {elapsed:.2f} s"


@pytest.mark.parametrize("name", sorted(MMLU_HOSTILE))
def test_a_hostile_reply_grades_mmlu_pro_in_under_a_second(name):
    text = MMLU_HOSTILE[name]
    assert len(text) >= N - 20
    start = time.perf_counter()
    mmlu_pro_reward([text], extra_data=[{"answer": "A"}])
    elapsed = time.perf_counter() - start
    assert elapsed < 1.0, f"{name} took {elapsed:.2f} s"

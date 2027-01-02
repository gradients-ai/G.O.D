"""answer_rules_reward on hostile replies: every pattern it runs on a reply is linear (150,000-character adversarial replies
grade in under a second), and the rewritten readers find what the old patterns found on ordinary replies (a seeded fuzz
against the old patterns, kept here verbatim)."""

import json
import random
import re
import time

import pytest

from ops.tools.benchmarks.mmlu_pro import mmlu_pro_reward
from validator.tasks.rewards.answer_rules import answer_rules_reward


PARTS = answer_rules_reward([], _parts=True)
N = 150_000

# The patterns of answer_rules.py before the linear rewrite (16c14f6c), verbatim.
OLD_NUMBER_TEXT = r"[-+\u2212]?\s*(?:\\frac\s*\{\s*\d+\s*\}\s*\{\s*\d+\s*\}|\d[\d,]*(?:\.\d+)?(?:\s*/\s*\d+)?|\.\d+)"
OLD_NUMBER_RULE = re.compile(
    r"(?:(?i:final\s+answer)\*{0,2}\s*(?i:is)?\s*\*{0,2}\s*[:=]?|(?<![A-Za-z])(?i:answer)\*{0,2}\s*:)"
    r"\s*\*{0,2}\s*(?:\\\(|\$)?\s*(?:\\boxed\{)?\s*\$?\s*(" + OLD_NUMBER_TEXT + r")"
)
OLD_LETTER_VALUE = re.compile(r"\s*(?:(?i:the\s+answer\s+is)\s*:?\s*)?\(?\s*([A-J])\s*\)?\.?\s*")
OLD_LETTER_RULES = (
    re.compile(r"(?i:answer\s+is)\s*:?\s*\(?\s*([A-J])\s*\)?(?![A-Za-z])"),
    re.compile(r"\\boxed\{\s*(?:\\text\{\s*)?\(?([A-J])\)?\s*\}"),
    re.compile(r"(?i:answer)\s*:\s*\(?\s*([A-J])\s*\)?(?![A-Za-z])"),
)
OLD_HEADING = re.compile(r"^#{2,3}\s+(.+?)\s*$")
OLD_QUOTES = re.compile(r'"([^"\n]+)"|\u201c([^\u201d\n]+)\u201d')
OLD_CONFIDENCE = re.compile(r"(?im)^\s*\**confidence:\s*(\d{1,3})\s*%?\s*\**\s*$")
OLD_PLAIN = re.compile(r"(?m)^\s*(?:#|- |\* |\d+\. )")
OLD_FRACTION = re.compile(r"(-?)(\d+)\s*/\s*(\d+)")
NEW_FRACTION = re.compile(r"(-?)(?<!\d)(\d+)\s*/\s*(\d+)")

TOKENS = [
    "Final", "final", " answer", "answer", "Answer", "ANSWER", " is", "is", ":", "=", "*", "**", " ", "  ", "\n", "\n\n",
    "\t", "$", "\\(", "\\boxed{", "\\text{", "}", "(", ")", "-", "+", "1", "23", "4.5", "3/4", " / ", "\\frac{1}{2}", ",",
    ".", "C", "J", "A", "x", "the answer is", "The answer is", "Confidence:", "confidence: 80", "%", "#", "##", "###",
    '"', "\u201c", "\u201d", "- ", "* ", "1. ", "e3", "word",
]  # fmt: skip


def _fuzz(n: int, seed: int, tokens=TOKENS, longest: int = 14) -> list[str]:
    rng = random.Random(seed)
    return ["".join(rng.choice(tokens) for _ in range(rng.randint(1, longest))) for _ in range(n)]


def _matches(pattern, text):
    return [(m.group(1), m.span()) for m in pattern.finditer(text)]


def _old_plain(text):
    return not any(mark in text for mark in ("**", "__", "`", "|")) and not OLD_PLAIN.search(text)


# --- the same results on ordinary replies --------------------------------------------------------------------------------


def test_the_number_reader_finds_what_the_old_pattern_found():
    for text in _fuzz(30_000, 1):
        assert _matches(PARTS["number_rule"], text) == _matches(OLD_NUMBER_RULE, text), repr(text)


def test_the_letter_readers_find_what_the_old_patterns_found_letter_and_span():
    for text in _fuzz(30_000, 2):
        for new, old in zip(PARTS["letter_rules"], OLD_LETTER_RULES):
            assert _matches(new, text) == _matches(old, text), repr(text)
        new_value = PARTS["letter_value"].fullmatch(text)
        old_value = OLD_LETTER_VALUE.fullmatch(text)
        assert (new_value and new_value.group(1)) == (old_value and old_value.group(1)), repr(text)


def test_the_crown_grader_gives_the_same_letter_on_the_one_spaced_reply():
    rng = random.Random(3)
    for text in _fuzz(20_000, 3):
        gold = rng.choice("ACJ")
        item = {"answer": gold, "n_options": 10}
        one_spaced = re.sub(r"\s+", " ", text)
        assert mmlu_pro_reward([one_spaced], extra_data=[item]) == mmlu_pro_reward([text], extra_data=[item]), repr(text)
        assert answer_rules_reward([text], extra_data=[item]) == mmlu_pro_reward([text], extra_data=[item]), repr(text)


def test_headings_quotes_confidence_plain_text_and_fractions_read_as_before():
    lines = ["## Answer", "##  ", "## ", "###x", "#### a", "## a  b  ", "##\tName\t", "### Result **", "## \u201cq\u201d"]
    for text in lines + _fuzz(20_000, 4, longest=8):
        line = text.split("\n")[0]
        old = OLD_HEADING.match(line)
        assert PARTS["heading"](line) == (old.group(1) if old else None), repr(line)
    for text in _fuzz(30_000, 5):
        old = [m.group(1) or m.group(2) for m in OLD_QUOTES.finditer(text)]
        assert PARTS["quotes"](text) == old, repr(text)
        assert PARTS["own_checks"]["own:plain_text"][0](text, {}, {}) == _old_plain(text), repr(text)
        assert _matches(NEW_FRACTION, text) == _matches(OLD_FRACTION, text), repr(text)
    check = PARTS["own_checks"]["own:confidence_line"][0]
    # lines without blank ones between them (the old pattern's \\s also ran across a blank line to the next)
    kinds = ["Confidence: 80%", "confidence: 7", "**Confidence: 50%**", "Confidence: 80 %", "Confidence: 101%",
             " confidence: 5 ", "Confidence: 8 x", "x", "The answer is (C).", "ANSWER: C"]  # fmt: skip
    rng = random.Random(6)
    for _ in range(20_000):
        text = "\n".join(rng.choice(kinds) for _ in range(rng.randint(1, 5)))
        for ctx in ({"ids": [], "span": (0, 3)}, {"ids": ["own:final_line"], "span": None}):
            found = [m for m in OLD_CONFIDENCE.finditer(text) if 0 <= int(m.group(1)) <= 100]
            last = max(i for i, line in enumerate(text.split("\n")) if line.strip())
            if ctx["ids"]:
                old = any(text.count("\n", 0, m.start()) < last for m in found)
            else:
                old = any(m.start() >= 3 for m in found)
            assert check(text, {}, ctx) == old, repr(text)


# --- linear on hostile replies -------------------------------------------------------------------------------------------

HOSTILE = {
    "final answer + spaces": "Final answer" + " " * N + "x",
    "final answer is + spaces": "Final answer is" + " " * N + "x",
    "answer: + spaces": "Answer:" + " " * N + "x",
    "answer is + spaces": "answer is" + " " * N + "x",
    "answer is ( + spaces": "answer is (" + " " * N + "x",
    "newlines": "\n" * N + "x",
    "newlines then confidence": "The answer is (C).\n" + "\n" * N + "Confidence: 80%",
    "confidence + spaces": "The answer is (C).\nConfidence: 80" + " " * N + "x",
    "ANSWER: + spaces": "work\nANSWER: 4" + " " * N + "x",
    "heading + spaces": "## a" + " " * N + "b",
    "curly quotes": "\u201ca" * (N // 2),
    "straight quotes": '"a' * (N // 2),
    "digits": "1" * N,
    "digits + spaces": "1" + " " * N + "x",
    "repeated final answer": "Final answer: " * (N // 14),
    "repeated answer is": "the answer is " * (N // 14),
    "stars": "*" * N,
    "bold opener": "**" + "a" * N,
    "json + spaces": '{"answer": "the answer is' + " " * N + 'x"}',
    "json fence + spaces": "```json\n{" + " " * N + "}",
    "dots": "." * N,
    "pipes": "|" * N,
    "hashes": "#" * N,
    "dashes": "- " * (N // 2),
}


def _rows() -> list[dict]:
    """A row per rule path: plain letter and number items, and every own rule on its kind."""
    stem = "What is 6 times 7 given 6 and 7?"
    options = ["forty one apples", "forty two apples", "forty three apples", "forty four apples"]
    rows = [
        {"answer": "B", "n_options": 4},
        {"answer": "42", "answer_kind": "number", "answer_only": 0.25, "instruction_ids": [], "kwargs": []},
    ]
    kwargs = {"k": 2, "names": ["Answer", "Reasoning"], "places": 0, "n": 3}
    for rule_id, spec in PARTS["own_checks"].items():
        entry = {name: kwargs[name] for name in spec[1]}
        for kind, answer in (("letter", "B"), ("number", "42")):
            row = {"answer": answer, "answer_kind": kind, "answer_only": 0.5, "instruction_ids": [rule_id], "kwargs": [entry],
                   "stem": stem, "options": options, "n_options": 4}  # fmt: skip
            rows.append(row)
    rows.append({"answer": "B", "answer_kind": "letter", "answer_only": 0.5, "n_options": 4, "options": options,
                 "instruction_ids": ["detectable_format:json_format"], "kwargs": [None]})  # fmt: skip
    return rows


@pytest.mark.parametrize("name", sorted(HOSTILE))
def test_a_hostile_reply_grades_in_under_a_second_on_every_rule(name):
    text = HOSTILE[name]
    assert len(text) >= N - 20
    rows = _rows()
    for row in rows:
        start = time.perf_counter()
        score = answer_rules_reward([text], extra_data=[json.dumps(row)])
        elapsed = time.perf_counter() - start
        assert elapsed < 1.0, f"{name} on {row.get('instruction_ids')} took {elapsed:.2f} s"
        assert score[0] in (0.0, 0.25, 0.5, 1.0)


def test_the_number_reader_refuses_the_front_of_a_longer_number():
    pick = PARTS["pick"]
    for text in ("Final answer: 1.5e3", "Final answer: 10^3", "Final answer: 3 1/2", "Final answer: 1.5 \\times 10^3",
                 "Final answer: 5 x 10^3", "Final answer: 5x10^3", "Final answer: 0x1F"):  # fmt: skip
        assert pick(text, {}, "number", [])[0] is None, text
    for text, want in (("Final answer: 42.", "42"), ("Final answer: 3/4", "3/4"), ("Final answer: **42** eggs", "42"),
                       ("Final answer: 5 xylophones", "5")):  # fmt: skip
        assert pick(text, {}, "number", [])[0] == want, text
    # review M1 (c8950806): what opens the next line is not part of the number
    for text, want in (("Final answer: 0.75\n3/4", "0.75"), ("Final answer: 12\n3/4 of 16 is 12, so that is the result.", "12"),
                       ("Final answer: 12\n\n1/2 + 1/2 = 1 is not needed here.", "12"), ("Final answer: 12\n\\times 2", "12"),
                       ("Final answer: 5\nx 10", "5")):  # fmt: skip
        assert pick(text, {}, "number", [])[0] == want, text


def test_rounding_to_the_gold_places_is_half_up():
    row = {"answer_kind": "number", "answer_only": 0.25, "instruction_ids": [], "kwargs": []}
    assert answer_rules_reward(["Final answer: 0.125"], extra_data=[{**row, "answer": "0.13"}]) == [1.0]
    assert answer_rules_reward(["Final answer: 0.135"], extra_data=[{**row, "answer": "0.14"}]) == [1.0]
    assert answer_rules_reward(["Final answer: -0.125"], extra_data=[{**row, "answer": "-0.13"}]) == [1.0]
    assert answer_rules_reward(["Final answer: 0.124"], extra_data=[{**row, "answer": "0.13"}]) == [0.0]

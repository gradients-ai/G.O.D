"""Format rules on items with a checkable answer: round 1's checkable IF questions (a maths base prompt with a number
answer, build_checkable_if.py) and the ruled items of round 1's MCQ term (MMLU-Pro and SuperGPQA or GPQA with a letter answer,
validator/side_tournament/gates.py build_mcq_term_set). validator/tasks/rewards/answer_rules.py grades them; every rule,
its phrasings, its weight and its exact check are public (docs/miner_cascade.md, "Rules on answer items").

The draw (draw_rules, the revised rule set of 2027-01-02): every item gets one primary rule, half of the items (a seeded
coin) also a second rule. 90% of primary slots come from the core table (CORE, weighted per answer kind), 10% from the tail
(TAIL, drawn evenly: arbitrary rules kept as out-of-distribution probes). Second rules come from SECOND (weighted; a group
weight is split evenly among the group's members that fit). A rule whose fits(item) fails, or that the pairing limits
(pair_allowed: build_if_dataset.compatible for two IFEval rules, then PAIR_LIMITS) refuse, gives its weight back to the
others. Keywords are never words of the question or its options.

Rules are drawn from the question text, the options and (three number rules only: own:precision, own:as_fraction,
own:answer_in_words, whose fits reads the gold's form) the gold; a letter item's rules never read its gold. Rules of the
namespace own: are ours (their checks live in answer_rules_reward); the others are the IFEval / IFTrain checks of
if_checks.py, phrased with build_if_dataset's templates.

Stdlib only.
"""

import random
import re
from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import field
from fractions import Fraction

from ops.tools.side_tournament.build_if_dataset import _END_PHRASES
from ops.tools.side_tournament.build_if_dataset import _POSTSCRIPTS
from ops.tools.side_tournament.build_if_dataset import _SPLITTERS
from ops.tools.side_tournament.build_if_dataset import CONSTRAINTS
from ops.tools.side_tournament.build_if_dataset import Context
from ops.tools.side_tournament.build_if_dataset import _fmt
from ops.tools.side_tournament.build_if_dataset import compatible


LETTER = "letter"
NUMBER = "number"
ANSWER_KINDS = (LETTER, NUMBER)
OWN_PREFIX = "own:"

# The share of the item's score an answer-only sample gets (right answer, a rule broken), written into each row's extra
# (answer_only), so changing it is a data change. Decided 2027-01-02 (the design's proposal).
CHECKABLE_IF_ANSWER_ONLY = 0.25
TERM_ANSWER_ONLY = 0.5
# The minimum-content check on answer rows: only the repetition guards (the word minimum would reward length, the letter
# share would fail a numeric working).
ANSWER_ROW_CONTENT = {"min_words": 0, "min_alpha_share": 0.0}

TAIL_SHARE = 0.10  # share of primary slots drawn from TAIL
SECOND_SHARE = 0.5  # share of items with a second rule

LETTER_SENTENCE = (
    'Think step by step. Explain your choice briefly and state it in the sentence "The answer is (X)", where X is the '
    "letter of the correct option."
)
NUMBER_SENTENCE = 'Give the final result in the sentence "Final answer: N", where N is a number.'
LETTER_JSON_SENTENCE = (
    'Reply with only a JSON object with exactly the keys "answer" (the letter of the correct option), "confidence" (an '
    'integer from 0 to 100) and "reasoning" (5 to 80 words). A markdown code fence around it is allowed.'
)
NUMBER_JSON_SENTENCE = (
    'Reply with only a JSON object with exactly the keys "answer" (the final result as a number), "confidence" (an '
    'integer from 0 to 100) and "reasoning" (5 to 80 words). A markdown code fence around it is allowed.'
)
LETTER_FINAL_LINE_SENTENCE = (
    'Think step by step and explain your choice briefly. The last line of your reply must be "ANSWER: X", where X is the '
    "letter of the correct option, and nothing may follow it."
)
NUMBER_FINAL_LINE_SENTENCE = (
    'Show your working. The last line of your reply must be "ANSWER: N", where N is the final result as a number, and '
    "nothing may follow it."
)
HEDGES = ("maybe", "perhaps", "possibly", "probably", "might", "i think", "i believe", "i guess", "not sure", "it seems")
# own:option_text: an option shorter than this (normalised) and of one word is too likely to stand in ordinary prose.
OPTION_TEXT_MIN_CHARS = 8
# own:confidence_line beside own:final_line: the ANSWER: line is last, so the confidence line goes above it.
CONFIDENCE_BEFORE_FINAL_LINE_SENTENCE = (
    'Give your confidence on its own line as "Confidence: N%" (N from 0 to 100), above the "ANSWER:" line.'
)
# own:answer_in_words: golds from this up (the words of a small number, "one", "two", turn up in any reply).
ANSWER_IN_WORDS_MIN = 13
HEADING_PAIRS = (("Answer", "Reasoning"), ("Result", "Working"), ("Summary", "Details"))


class RuleNotAllowedError(ValueError):
    pass


@dataclass(frozen=True)
class Item:
    """What a rule may look at: the question text without options (stem), the options (letter items), the kind and the
    gold (read only by the number rules' fits)."""

    stem: str
    options: tuple[str, ...]
    kind: str
    gold: str | None = None

    @property
    def text(self) -> str:
        return "\n".join([self.stem, *self.options])


@dataclass(frozen=True)
class RuleDraw:
    ids: list[str]
    kwargs: list[dict]
    sentences: list[str]  # how to state the answer, then the rule sentences (in the rules' order)
    tail: bool  # the primary rule is from the tail


Sampler = Callable[[random.Random, Context, Item, dict], dict]


@dataclass(frozen=True)
class RuleEntry:
    """One drawable rule in one slot: its rule id, the weight per kind (0: not on that kind), its kwargs sampler
    (rng, word context, item, the rules already drawn: {id: kwargs}) and when it fits the item."""

    rule_id: str
    weights: dict[str, float]
    sample: Sampler
    fits: Callable[[Item], bool] = lambda item: True
    templates: tuple[str, ...] = ()  # own: rules; an IFEval rule uses build_if_dataset's
    tags: frozenset[str] = field(default_factory=frozenset)  # own: rules, for PAIR_LIMITS


def _none(r, c, item, drawn) -> dict:
    return {}


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.casefold().replace("*", "")).strip(" .,;:!?\"'()[]")


def _numbers_of(text: str) -> set[Fraction]:
    out = set()
    for token in re.findall(r"-?\d+(?:\.\d+)?", re.sub(r"(?<=\d),(?=\d{3})", "", text)):
        try:
            out.add(Fraction(token))
        except ValueError:
            pass
    return out


def _gold_fraction(item: Item) -> Fraction | None:
    if item.gold is None:
        return None
    value = str(item.gold).replace(",", "").strip()
    found = re.fullmatch(r"(-?)\\frac\{(\d+)\}\{(\d+)\}", value)
    try:
        if found:
            return (-1 if found.group(1) else 1) * Fraction(int(found.group(2)), int(found.group(3)))
        return Fraction(value)
    except (ValueError, ZeroDivisionError):
        return None


def _gold_places(item: Item) -> int | None:
    """Decimal places of a decimal gold (0 for an integer); None for a fraction gold or none."""
    if item.gold is None or "/" in str(item.gold) or "frac" in str(item.gold) or _gold_fraction(item) is None:
        return None
    return len(str(item.gold).replace(",", "").partition(".")[2])


def _quotes_option(option: str, text: str) -> bool:
    """The option's normalised text stands in the normalised text as whole words (answer_rules' own:option_text check)."""
    return re.search(r"(?<!\w)" + re.escape(option) + r"(?!\w)", text) is not None


def _options_fit_text(item: Item) -> bool:
    """Every option 3-80 characters and, normalised, at least OPTION_TEXT_MIN_CHARS characters or two words, all
    different, and none stands as whole words inside another (a reply quoting the right one must not quote a wrong one)."""
    normed = [_norm(o) for o in item.options]
    if not normed or not all(3 <= len(o) <= 80 for o in item.options) or len(set(normed)) != len(normed):
        return False
    if not all(len(o) >= OPTION_TEXT_MIN_CHARS or len(o.split()) >= 2 for o in normed):
        return False
    return not any(a != b and _quotes_option(a, b) for a in normed for b in normed)


def _budget(r, c, item, drawn) -> dict:
    """number_words "at most": 40-150, at least 150 beside own:option_table, at least 100 beside own:option_text,
    own:check_line and own:given_numbers."""
    low = 40
    if "own:option_table" in drawn:
        low = 150
    elif drawn.keys() & {"own:option_text", "own:check_line", "own:given_numbers"}:
        low = 100
    return {"relation": "at most", "num_words": r.randint(low, 150)}


def _precision(r, c, item, drawn) -> dict:
    return {"places": r.randint(_gold_places(item), 3)}


def _tail_words(r, c, item, drawn) -> dict:
    return {"relation": "at least", "num_words": r.randint(50, 120)}


_F = frozenset
L_, N_ = LETTER, NUMBER


def _w(letter: float, number: float) -> dict[str, float]:
    return {LETTER: letter, NUMBER: number}


OWN_TEMPLATES: dict[str, tuple[str, ...]] = {
    "own:json_schema": (),  # the JSON answer sentence states it
    "own:final_line": (),  # the ANSWER: line sentence states it
    "own:option_table": (
        'Include a markdown table with the columns "Option", "Verdict" and "Reason": one row per option in order (A, B, '
        '...), each Verdict "Correct" or "Incorrect", exactly one "Correct", and a reason of at least three words.',
        "Before stating your answer, judge every option in a markdown table with the header | Option | Verdict | Reason |, "
        'one row per option in order, the Verdict "Correct" on your choice only and "Incorrect" on the others, each reason '
        "at least three words long.",
    ),
    "own:bullet_summary": (
        "Summarise your reasoning in exactly {k} markdown bullet points (lines starting with - or *), each 3 to 25 words "
        "long, then state your answer on its own line after the bullets.",
        "Give exactly {k} bullet points (- or *) of 3 to 25 words each, and put the answer sentence on a line of its own "
        "below them.",
    ),
    "own:md_headings": (
        'Use exactly two markdown headings, "## {first}" and then "## {second}", with text under each, and put the '
        "answer sentence under the first.",
        'Structure your reply under the headings "## {first}" and "## {second}" (in that order, no other headings); the '
        "answer sentence goes under {first}.",
    ),
    "own:option_text": (
        "Quote the text of the option you choose exactly, and do not quote any other option in full.",
        "Repeat the exact wording of your chosen option somewhere in your reply, and do not write out any other option in full.",
    ),
    "own:precision": (
        "Write the final number with exactly {places} decimal places.",
        "State the final result rounded to {places} decimal places, written with exactly that many digits after the point.",
    ),
    "own:check_line": (
        'Add a line starting with "Check:" holding one calculation that ends in "= N", where N is your final number.',
        'Include a line "Check: <calculation> = N" that verifies your result with one arithmetic expression (digits, + - '
        "* / and brackets only).",
    ),
    "own:numbered_steps": (
        'Explain in exactly {n} numbered steps ("1." to "{n}."), each at least three words long, then give the answer '
        "after the last step.",
        "Lay out your reasoning as exactly {n} numbered steps, 1. to {n}., of at least three words each, and state the "
        "answer after them.",
    ),
    "own:working_table": (
        'Show your working in a markdown table with the columns "Step", "Calculation" and "Result" (2 to 6 rows); each '
        "Result is a number and the last one is your final result.",
        "Include a table | Step | Calculation | Result | of 2 to 6 rows whose Result cells are numbers, the last row's "
        "Result being your final answer.",
    ),
    "own:given_numbers": (
        'Add a line starting with "Given:" that lists at least {k} numbers stated in the question.',
        'Begin a line with "Given:" and list on it at least {k} of the numbers the question gives.',
    ),
    "own:bold_answer": (
        "Write the whole answer sentence in bold (**...**) and use bold nowhere else.",
        "Put the sentence that states your answer in bold, like **this**, and do not bold anything else.",
    ),
    "own:answer_first": (
        "Put the answer sentence on the first line of your reply, then explain on the lines below.",
        "Start your reply with the answer sentence on its own first line, and give your explanation after it.",
    ),
    "own:as_fraction": (
        "Also give the final number as a fraction a/b in lowest terms, outside the answer sentence.",
        "Besides the answer sentence, write the result as a fraction in lowest terms (for example 3/4).",
    ),
    "own:answer_in_words": (
        'Also write the final number in English words, e.g. "forty-two".',
        "Spell out the final number in words as well (for example one hundred twenty-three).",
    ),
    "own:stem_quote": (
        "Quote, in double quotes, at least {n} consecutive words of the question.",
        'Include a quotation of at least {n} consecutive words from the question, in "double quotes".',
    ),
    "own:sentence_budget": (
        "Apart from the answer sentence, use at most {n} sentences.",
        "Keep everything except the answer sentence to {n} sentences or fewer.",
    ),
    "own:confidence_line": (
        'Add a line "Confidence: N%" after the answer sentence, with N from 0 to 100.',
        'After your answer, give your confidence on its own line as "Confidence: N%" (N between 0 and 100).',
    ),
    "own:no_hedging": (
        "Do not hedge: avoid words such as maybe, perhaps, possibly, probably and might.",
        "Answer without hedging words (no maybe, perhaps, possibly, probably, might, I think).",
    ),
    "own:plain_text": (
        "Use plain text only: no markdown bold, code, tables, headings or lists.",
        "Write in plain prose without markdown formatting (no **, no backticks, no tables, no # headings, no lists).",
    ),
}
# Replaces the {first}/{second}/{k}/{n}/{places} names of the templates above.

_FINAL_LINE_TEMPLATES = {LETTER: (LETTER_FINAL_LINE_SENTENCE,), NUMBER: (NUMBER_FINAL_LINE_SENTENCE,)}


def _e(rule_id, weights, sample=_none, fits=lambda item: True, tags=()) -> RuleEntry:
    return RuleEntry(rule_id, weights, sample, fits, OWN_TEMPLATES.get(rule_id, ()), _F(tags))


CORE: tuple[RuleEntry, ...] = (
    _e("own:json_schema", _w(15, 14), tags={"json"}),
    _e("own:option_table", _w(15, 0), tags={"table", "markup"}),
    _e("own:bullet_summary", _w(12, 10), lambda r, c, i, d: {"k": r.randint(2, 4)}, tags={"bullets", "markup"}),
    _e("own:md_headings", _w(12, 10), lambda r, c, i, d: {"names": list(r.choice(HEADING_PAIRS))}, tags={"markup"}),
    _e("own:final_line", _w(10, 10), tags={"last_line"}),
    _e("own:option_text", _w(8, 0), fits=_options_fit_text),
    _e("own:precision", _w(0, 10), _precision, fits=lambda i: _gold_places(i) is not None and _gold_places(i) <= 3),
    _e("own:check_line", _w(0, 8)),
    _e("own:numbered_steps", _w(6, 8), lambda r, c, i, d: {"n": r.randint(2, 5)}, tags={"markup", "steps"}),
    _e("own:working_table", _w(0, 6), tags={"table", "markup"}),
    _e(
        "own:given_numbers",
        _w(0, 5),
        lambda r, c, i, d: {"k": r.randint(2, min(3, len(_numbers_of(i.stem))))},
        fits=lambda i: len(_numbers_of(i.stem)) >= 2,
    ),  # fmt: skip
    _e("own:bold_answer", _w(6, 3), tags={"bold", "markup"}),
    _e("own:answer_first", _w(6, 3), tags={"first_line"}),
    _e(
        "own:as_fraction",
        _w(0, 3),
        fits=lambda i: (g := _gold_fraction(i)) is not None and g.denominator != 1 and g.denominator <= 100,
    ),  # fmt: skip
)
assert all(abs(sum(e.weights[k] for e in CORE) - 100 * (1 - TAIL_SHARE)) < 1e-9 for k in ANSWER_KINDS)


def _no_comma_fits(item: Item) -> bool:
    return "," not in item.text


TAIL: tuple[RuleEntry, ...] = (
    _e("keywords:existence", _w(1, 1), lambda r, c, i, d: {"keywords": c.words(r.randint(1, 3))}),
    _e(
        "keywords:frequency",
        _w(1, 1),
        lambda r, c, i, d: {"keyword": c.word(), "relation": "at least", "frequency": r.randint(2, 3)},
    ),
    _e("keywords:word_once", _w(1, 1), lambda r, c, i, d: {"keyword": c.word()}),
    _e("keywords:palindrome", _w(1, 1)),
    _e("count:count_increment_word", _w(1, 1), lambda r, c, i, d: {"keyword1": c.word(), "keyword2": c.word()}),
    _e("first_word:first_word_answer", _w(1, 1), lambda r, c, i, d: {"first_word": c.word()}),
    _e("last_word:last_word_answer", _w(1, 1), lambda r, c, i, d: {"last_word": c.word()}),
    _e("punctuation:no_comma", _w(1, 1), fits=_no_comma_fits),
    _e(
        "change_case:capital_word_frequency",
        _w(1, 1),
        lambda r, c, i, d: {"capital_relation": "at least", "capital_frequency": r.randint(2, 5)},
    ),  # fmt: skip
    _e("detectable_content:postscript", _w(1, 1), lambda r, c, i, d: {"postscript_marker": r.choice(_POSTSCRIPTS)}),
    _e("length_constraints:number_paragraphs", _w(1, 1), lambda r, c, i, d: {"num_paragraphs": r.randint(2, 4)}),
    _e("paragraphs:paragraphs", _w(1, 1)),
    _e("detectable_format:title", _w(1, 1)),
    _e(
        "detectable_format:multiple_sections",
        _w(1, 1),
        lambda r, c, i, d: {"section_spliter": r.choice(_SPLITTERS), "num_sections": r.randint(2, 4)},
    ),  # fmt: skip
    _e("startend:quotation", _w(1, 1)),
    _e("length_constraints:number_words", _w(1, 1), _tail_words),
    _e(
        "length_constraints:number_sentences",
        _w(1, 1),
        lambda r, c, i, d: {"relation": "at least", "num_sentences": r.randint(3, 6)},
    ),  # fmt: skip
    _e(
        "own:answer_in_words",
        _w(0, 1),
        fits=lambda i: (g := _gold_fraction(i)) is not None and g.denominator == 1 and ANSWER_IN_WORDS_MIN <= g < 10**9,
    ),  # fmt: skip
)


def _group(weight: float, entries: list[tuple]) -> list[RuleEntry]:
    """A second-slot group: its weight split evenly among the members on each kind (number-only members too)."""
    out = []
    for kind in ANSWER_KINDS:
        members = [e for e in entries if kind in e[1]]
        for rule_id, kinds, sample in members:
            out.append((rule_id, kind, weight / len(members), sample))
    merged: dict[str, dict] = {}
    for rule_id, kind, weight_each, sample in out:
        entry = merged.setdefault(rule_id, {"weights": {LETTER: 0.0, NUMBER: 0.0}, "sample": sample})
        entry["weights"][kind] = weight_each
    return [_e(rule_id, v["weights"], v["sample"], tags=()) for rule_id, v in merged.items()]


SECOND: tuple[RuleEntry, ...] = (
    _e("length_constraints:number_words", _w(30, 30), _budget),
    _e(
        "own:stem_quote",
        _w(20, 20),
        lambda r, c, i, d: {"n": r.randint(3, 6)},
        fits=lambda i: len(re.findall(r"\w+", i.stem)) >= 8,
    ),  # fmt: skip
    _e("own:sentence_budget", _w(15, 15), lambda r, c, i, d: {"n": r.randint(2, 4)}),
    _e("own:confidence_line", _w(15, 15)),
    *_group(
        10,
        [
            ("own:no_hedging", ANSWER_KINDS, _none),
            ("own:plain_text", ANSWER_KINDS, _none),
            ("punctuation:punctuation_exclamation", ANSWER_KINDS, _none),
            ("keywords:forbidden_words", ANSWER_KINDS, lambda r, c, i, d: {"forbidden_words": c.words(r.randint(1, 4))}),
        ],
    ),
    *_group(
        10,
        [
            (
                "detectable_format:number_highlighted_sections",
                ANSWER_KINDS,
                lambda r, c, i, d: {"num_highlights": r.randint(1, 3)},
            ),
            ("startend:end_checker", ANSWER_KINDS, lambda r, c, i, d: {"end_phrase": r.choice(_END_PHRASES)}),
            ("change_case:english_capital", ANSWER_KINDS, _none),
            ("change_case:english_lowercase", (NUMBER,), _none),
        ],
    ),
)
assert all(abs(sum(e.weights[k] for e in SECOND) - 100) < 1e-9 for k in ANSWER_KINDS)

# Rules out of the answer-item draw (a reason each); every other IFEval id is also out (not in CORE, SECOND or TAIL).
EXCLUDED: dict[str, str] = {
    "detectable_format:json_format": "own:json_schema replaces it (the plain rule accepted any object)",
    "detectable_format:number_bullet_lists": "own:bullet_summary replaces it",
    "keywords:exclude_word_harder": "the same as keywords:forbidden_words",
    "detectable_format:square_brackets": "rewrites every word: the answer sentence no longer matches",
    "detectable_format:bigram_wrapping": "rewrites every word: the answer sentence no longer matches",
    "detectable_format:sentence_hyphens": "rewrites every sentence: the answer sentence no longer matches",
    "combination:two_responses": "two answers",
    "combination:repeat_prompt": "a copy of the request, not an answer",
    "keywords:no_adjacent_consecutive": '"is (J)" breaks it',
    "count:count_unique": "cannot be met while working a problem",
    "count:lowercase_counting": "cannot be met while working a problem",
    "first_word:first_word_sent": "cannot be met while working a problem",
    "last_word:last_word_sent": "cannot be met while working a problem",
    "keywords:start_end": "cannot be met while working a problem",
    "keywords:letter_frequency": "collides with subject words and option J",
    "letters:letter_counting2": "collides with subject words and option J",
    "letters:letter_counting": "says nothing (at least) or collides with the working (less than)",
    "paragraphs:paragraphs2": "an answer line after a blank line adds a paragraph",
    "length_constraints:nth_paragraph_first_word": "an answer line after a blank line adds a paragraph",
    "punctuation:punctuation_dot": "decimals",
    "detectable_content:number_placeholders": "padding",
    "copy:repeat_phrase": "padding",
    "keywords:keyword_specific_position": "fragile sentence indexing",
    "keywords:word_count_different_numbers": "a second phrasing of keywords:frequency",
}
OWN_RULE_IDS: tuple[str, ...] = tuple(sorted({e.rule_id for e in (*CORE, *SECOND, *TAIL) if e.rule_id.startswith(OWN_PREFIX)}))
assert all(i in CONSTRAINTS for e in (*CORE, *SECOND, *TAIL) if not (i := e.rule_id).startswith(OWN_PREFIX))
assert not EXCLUDED.keys() & {e.rule_id for e in (*CORE, *SECOND, *TAIL)}

# Pairs (primary, second) never drawn together, beyond build_if_dataset.compatible on two IFEval rules.
_MARKUP_FREE = {"own:plain_text"}
PAIR_LIMITS: tuple[tuple[str, str, str], ...] = (
    ("own:final_line", "startend:end_checker", "the ANSWER: line must be the last line"),
    ("own:answer_first", "startend:end_checker", "bot default of the design: never with an end phrase"),
    ("own:stem_quote", "startend:quotation", "nested quotes"),
    ("own:confidence_line", "startend:quotation", "the closing quote ends the confidence line"),
    ("own:bold_answer", "detectable_format:number_highlighted_sections", "a bold span is also a highlight"),
    ("own:numbered_steps", "own:sentence_budget", 'each "1. " would count as a sentence end'),
    ("own:sentence_budget", "length_constraints:number_sentences", "two sentence counts"),
    ("own:bold_answer", "length_constraints:number_paragraphs", "the *** divider"),
    ("own:bold_answer", "paragraphs:paragraphs", "the *** divider"),
    ("length_constraints:number_paragraphs", "own:plain_text", "the *** divider is a markdown rule"),
    ("paragraphs:paragraphs", "own:plain_text", "the *** divider is a markdown rule"),
)


def pair_allowed(primary: str, second: str) -> bool:
    """Whether a second rule may be drawn with a primary rule: own:json_schema takes only the word budget; own:plain_text
    never with a markup rule; PAIR_LIMITS; build_if_dataset.compatible on two IFEval rules."""
    if primary == second:
        return False
    if primary == "own:json_schema":
        return second == "length_constraints:number_words"
    if second in _MARKUP_FREE and primary in {e.rule_id for e in CORE if "markup" in e.tags}:
        return False
    for a, b, _ in PAIR_LIMITS:
        if {a, b} == {primary, second}:
            return False
    if not primary.startswith(OWN_PREFIX) and not second.startswith(OWN_PREFIX):
        return compatible([primary], second)
    return True


def _pick(rng: random.Random, entries: list[RuleEntry], kind: str) -> RuleEntry | None:
    entries = [e for e in entries if e.weights[kind] > 0]
    if not entries:
        return None
    return rng.choices(entries, weights=[e.weights[kind] for e in entries])[0]


def _sentence(entry: RuleEntry, kwargs: dict, rng: random.Random, ids: tuple[str, ...] = ()) -> str:
    templates = entry.templates or CONSTRAINTS[entry.rule_id].templates
    if entry.rule_id == "own:confidence_line" and "own:final_line" in ids:
        templates = (CONFIDENCE_BEFORE_FINAL_LINE_SENTENCE,)
    if entry.rule_id == "own:md_headings":
        values = {"first": kwargs["names"][0], "second": kwargs["names"][1]}
    else:
        values = {k: _fmt(v) for k, v in kwargs.items()}
    return rng.choice(templates).format(**values)


def answer_sentence(kind: str, ids: list[str]) -> str:
    """How the item asks for its answer: the JSON schema sentence, the ANSWER: line sentence or the answer sentence."""
    if kind not in ANSWER_KINDS:
        raise ValueError(f"unknown answer kind {kind!r}")
    if "own:json_schema" in ids:
        return LETTER_JSON_SENTENCE if kind == LETTER else NUMBER_JSON_SENTENCE
    if "own:final_line" in ids:
        return LETTER_FINAL_LINE_SENTENCE if kind == LETTER else NUMBER_FINAL_LINE_SENTENCE
    return LETTER_SENTENCE if kind == LETTER else NUMBER_SENTENCE


def draw_rules(stem: str, options: list[str] | None, rng: random.Random, kind: str, gold: str | None = None) -> RuleDraw:
    """One answer item's rules: a primary rule (TAIL_SHARE of the time from TAIL, evenly; else CORE by weight), then with
    probability SECOND_SHARE a second rule from SECOND (by weight) that pair_allowed takes; rules that do not fit the
    item give their weight back. gold is read only on number items (the fits of own:precision, own:as_fraction and
    own:answer_in_words); a letter item's draw never reads it."""
    if kind not in ANSWER_KINDS:
        raise ValueError(f"unknown answer kind {kind!r}")
    item = Item(stem=str(stem), options=tuple(str(o) for o in (options or ())), kind=kind, gold=gold if kind == NUMBER else None)
    if kind == LETTER and not item.options:
        raise ValueError("a letter item needs its options")
    context = Context(rng, item.text)
    tail = rng.random() < TAIL_SHARE
    pool = [e for e in (TAIL if tail else CORE) if e.weights[kind] > 0 and e.fits(item)]
    primary = rng.choice(pool) if tail else _pick(rng, pool, kind)
    chosen = [primary]
    if rng.random() < SECOND_SHARE:
        seconds = [e for e in SECOND if e.fits(item) and pair_allowed(primary.rule_id, e.rule_id)]
        second = _pick(rng, seconds, kind)
        if second is not None:
            chosen.append(second)
    drawn: dict[str, dict] = {}
    for entry in chosen:
        drawn[entry.rule_id] = entry.sample(rng, context, item, dict(drawn))
    ids = [e.rule_id for e in chosen]
    kwargs_list = [drawn[i] for i in ids]
    sentences = [answer_sentence(kind, ids)]
    skip = ("own:json_schema", "own:final_line")
    sentences += [_sentence(e, drawn[e.rule_id], rng, tuple(ids)) for e in chosen if e.rule_id not in skip]
    return RuleDraw(ids=ids, kwargs=kwargs_list, sentences=sentences, tail=tail)


def row_extra(kind: str, stem: str, options: list[str] | None, draw: RuleDraw, answer_only: float) -> dict:
    """The extra fields of a ruled answer row (the caller adds id / task_id, answer, n_options, source)."""
    extra = {
        "instruction_ids": list(draw.ids),
        "kwargs": [dict(k) for k in draw.kwargs],
        "content": dict(ANSWER_ROW_CONTENT),
        "answer_kind": kind,
        "answer_only": answer_only,
        "stem": stem,
        "tail": draw.tail,
    }
    if kind == LETTER:
        extra["options"] = [str(o) for o in options or ()]
    return extra


def check_rules(ids: list[str], kind: str) -> None:
    """RuleNotAllowedError unless the rule list is one draw_rules could give an item of this kind: a primary from CORE or
    TAIL for the kind, optionally a second from SECOND that pair_allowed takes (fits is not re-checked)."""
    if kind not in ANSWER_KINDS:
        raise RuleNotAllowedError(f"unknown answer kind {kind!r}")
    for rule_id in ids:
        if rule_id in EXCLUDED:
            raise RuleNotAllowedError(f"{rule_id} is not drawn on answer items: {EXCLUDED[rule_id]}")
    primaries = {e.rule_id for e in (*CORE, *TAIL) if e.weights[kind] > 0}
    seconds = {e.rule_id for e in SECOND if e.weights[kind] > 0}
    if not 1 <= len(ids) <= 2 or ids[0] not in primaries:
        raise RuleNotAllowedError(f"{ids}: a primary rule for a {kind} item, then at most one second rule")
    if len(ids) == 2 and (ids[1] not in seconds or not pair_allowed(ids[0], ids[1])):
        raise RuleNotAllowedError(f"{ids[1]} is not a second rule a {kind} item may draw with {ids[0]}")

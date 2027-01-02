"""Format rules inside the maths and code stages (round 2 and the final; the design's section 12, step 13).

A seeded share of every maths and code split (stages.StageSpec.ruled_share: 100 of 500) carries rule sentences after the
question (validator/side_tournament/stage_rules.py attaches them when a split's test records are cut; the pool files are
not changed). validator/tasks/rewards/stage_rules.py grades them: math_rules_reward around the maths stage's own grader
(math_boxed_answer_reward), code_rules_reward around the code stage's (code_tests_reward). Per sample of a ruled row: the
stage grader's 1 with every rule held 1, the stage grader's 1 with a rule broken STAGE_ANSWER_ONLY (0.5), the stage
grader's 0 0 whatever the rules. Plain rows are graded by the stage grader alone, exactly as without this module. Every
rule, its phrasings, its weight and its exact check are public (docs/miner_cascade.md, "Rules in round 2 and the final").

The draw mirrors round 1's (answer_item_rules.draw_rules): one primary rule per item (the tail share of the time from the
stage's TAIL, evenly; else the stage's CORE by weight), then with probability SECOND_SHARE a second rule from the stage's
SECOND (by weight; a group weight split evenly among its members) that pair_allowed takes. A rule whose fits(item) fails
gives its weight back. Keywords are never words of the question.

Maths keeps its answer where the stage asks for it: the last \\boxed{} (the system prompt says "exactly one \\boxed{}
block and nothing after it"), so only rules that put their structure before the box are drawn, and none that would
rewrite LaTeX (case, punctuation). Rules needing a number (own:check_line, own:precision, own:working_table) are drawn only
on a question whose gold is a plain number. Code keeps its program where the grader reads it: every ruled code item asks
for exactly one ```python block (own:single_code_block, always first), prose rules read the text outside that block only,
code rules read the program only (never by running, importing or parsing it), and no rule asks for other output.

Stdlib only.
"""

import random
import re
from dataclasses import dataclass

from ops.tools.side_tournament import answer_item_rules as air
from ops.tools.side_tournament.build_if_dataset import _POSTSCRIPTS
from ops.tools.side_tournament.build_if_dataset import CONSTRAINTS
from ops.tools.side_tournament.build_if_dataset import Context
from ops.tools.side_tournament.build_if_dataset import _fmt


MATHS = "maths"
CODE = "code"
RULED_STAGES = (MATHS, CODE)

# Decided 2027-01-02 (section 12; WanderingWeights "keep it at 100"): a right answer (all tests passed) with a rule broken
# scores this. Written into each ruled row's extra (answer_only), so changing it is a data change.
STAGE_ANSWER_ONLY = 0.5
SECOND_SHARE = air.SECOND_SHARE  # half of the items also get a second rule
TAIL_SHARE = {MATHS: 0.10, CODE: 0.05}  # share of primary slots drawn from the stage's tail

HEADING_PAIRS = {MATHS: (("Working", "Result"),), CODE: (("Approach", "Code"), ("Code", "Explanation"))}
CODE_HEADING = "Code"  # the code block goes under this heading (own:md_headings on code)
FUNCTION_NAMES = ("solve", "main", "run")  # own:named_function
# own:stdlib_only: the modules a ruled program may import. json is in the list because the function-call rows' prompt asks
# for print(json.dumps(result)); typing and __future__ because their starter code may be typed (List[int]).
STDLIB_MODULES = (
    "sys", "math", "collections", "heapq", "itertools", "bisect", "functools", "re", "string", "json", "typing", "__future__"
)  # fmt: skip
MAX_LINES_RANGE = (60, 120)  # own:max_lines: the program's non-blank lines at most N (at least 40; see the docs)
CODE_FIRST_WORDS = (20, 120)  # own:code_position "first": the prose words after the block

# How every ruled code item asks for its program (the sentence before its rules).
CODE_BLOCK_SENTENCE = (
    "Reply with exactly one fenced code block, opened with ```python, holding the whole program; put any explanation "
    "outside it. The rules below about your text apply to the words outside the code block."
)

MATHS_TEMPLATES: dict[str, tuple[str, ...]] = {
    "own:bullet_summary": (
        "Before the final \\boxed{{}} answer, summarise your solution in exactly {k} markdown bullet points (lines "
        "starting with - or *), each 3 to 25 words long, and put the \\boxed{{}} answer on a line of its own after them.",
        "Give exactly {k} bullet points (- or *) of 3 to 25 words each that sum up your working, then the \\boxed{{}} "
        "answer on a later line that is not a bullet.",
    ),
    "own:md_headings": (
        'Use exactly two markdown headings, "## {first}" and then "## {second}", with text under each, and put the '
        "\\boxed{{}} answer under {second}.",
        'Structure your solution under the headings "## {first}" and "## {second}" (in that order, no other headings); '
        "the \\boxed{{}} answer goes under {second}.",
    ),
    "own:numbered_steps": (
        'Solve it in exactly {n} numbered steps ("1." to "{n}."), each at least three words long, then give the '
        "\\boxed{{}} answer after the last step.",
        "Lay out your solution as exactly {n} numbered steps, 1. to {n}., of at least three words each, and put the "
        "\\boxed{{}} answer after them.",
    ),
    "own:given_numbers": (
        'Add a line starting with "Given:" that lists at least {k} numbers stated in the problem.',
        'Begin a line with "Given:" and list on it at least {k} of the numbers the problem gives.',
    ),
    "own:stem_quote": (
        "Quote, in double quotes, at least {n} consecutive words of the problem.",
        'Include a quotation of at least {n} consecutive words from the problem, in "double quotes".',
    ),
    "own:check_line": (
        'Before the \\boxed{{}} answer, add a line starting with "Check:" holding one calculation that ends in "= N", '
        "where N is your final number.",
        'Above the \\boxed{{}} answer, include a line "Check: <calculation> = N" that verifies your result with one '
        "arithmetic expression (digits, + - * / and brackets only).",
    ),
    "own:precision": (
        "Write the number inside \\boxed{{}} with exactly {places} decimal places.",
        "Give the boxed result rounded to {places} decimal places, written with exactly that many digits after the point.",
    ),
    "own:working_table": (
        'Before the \\boxed{{}} answer, show your working in a markdown table with the columns "Step", "Calculation" and '
        '"Result" (2 to 6 rows); each Result is a number and the last one is your final result.',
        "Above the boxed answer, include a table | Step | Calculation | Result | of 2 to 6 rows whose Result cells are "
        "numbers, the last row's Result being your final answer.",
    ),
    "own:confidence_line": (
        'Before the \\boxed{{}} answer, give your confidence on its own line as "Confidence: N%" (N from 0 to 100).',
        'Add a line "Confidence: N%" (N between 0 and 100) above the line with the \\boxed{{}} answer.',
    ),
    "own:no_hedging": air.OWN_TEMPLATES["own:no_hedging"],
}

CODE_TEMPLATES: dict[str, tuple[str, ...]] = {
    "own:code_position": (),  # by its kwarg: CODE_POSITION_SENTENCES
    "own:md_headings": (
        'Use exactly two markdown headings, "## {first}" and then "## {second}", outside the code block; put the code '
        'block under "## Code" and at least one word of text under the other heading.',
        'Structure your reply under the headings "## {first}" and "## {second}" (in that order, no other headings); the '
        "code block goes under Code, and the other heading has text under it.",
    ),
    "own:approach_bullets": (
        "Before the code block, describe your approach in exactly {k} bullet points (lines starting with - or *), each "
        "3 to 25 words long.",
        "Above the code, give exactly {k} bullet points (- or *) of 3 to 25 words each that explain your approach.",
    ),
    "own:complexity_line": (
        'Outside the code block, add a line "Time complexity: O(...)" that states the time complexity of your program.',
        'State the time complexity on its own line outside the code, written as "Time complexity: O(...)".',
    ),
    "own:named_function": (
        "In the program, write the solution as a top-level function def {name}(...) (no indentation before def) and "
        "call {name}( on a later line.",
        "Put the solution in a function named {name}, defined at the top level of the program, and call it on a later "
        "line of the program.",
    ),
    "own:docstring": (
        "Give the first top-level function of the program a docstring of at least five words: a triple-quoted string on "
        "the line right after its def line.",
        "The first function defined at the top level of the program must open with a triple-quoted docstring of at "
        "least five words, on the line after the def.",
    ),
    "own:stdlib_only": (
        "Import only from these standard library modules: " + ", ".join(STDLIB_MODULES) + " (no other import, no "
        "__import__, no importlib).",
    ),
    "own:max_lines": (
        "Keep the program to at most {n} non-blank lines.",
        "The program may have no more than {n} lines that are not blank.",
    ),
    "own:explanation_budget": (
        "Keep the text outside the code block to at most {n} words.",
        "Use no more than {n} words outside the code block.",
    ),
    "own:stem_quote": (
        "Outside the code block, quote in double quotes at least {n} consecutive words of the problem statement.",
        'In your text outside the code, include a quotation of at least {n} consecutive words from the problem, in "double '
        'quotes".',
    ),
}
CODE_POSITION_SENTENCES = {
    "last": ("Put the code block at the very end of your reply: no text after it.",),
    "first": (
        f"Start your reply with the code block (no text before it), then explain the solution in {CODE_FIRST_WORDS[0]} to "
        f"{CODE_FIRST_WORDS[1]} words after it.",
    ),
}

# The own: rules of each stage, and their kwargs (the reward's _list_own must give the same; a test checks).
OWN_KWARGS = {
    MATHS: {
        "own:bullet_summary": {"k": "int"},
        "own:md_headings": {"names": "list"},
        "own:numbered_steps": {"n": "int"},
        "own:given_numbers": {"k": "int"},
        "own:stem_quote": {"n": "int"},
        "own:check_line": {},
        "own:precision": {"places": "int"},
        "own:working_table": {},
        "own:confidence_line": {},
        "own:no_hedging": {},
    },
    CODE: {
        "own:single_code_block": {},
        "own:code_position": {"where": "str"},
        "own:md_headings": {"names": "list"},
        "own:approach_bullets": {"k": "int"},
        "own:complexity_line": {},
        "own:named_function": {"name": "str"},
        "own:docstring": {},
        "own:stdlib_only": {},
        "own:max_lines": {"n": "int"},
        "own:explanation_budget": {"n": "int"},
        "own:stem_quote": {"n": "int"},
    },
}


@dataclass(frozen=True)
class StageItem:
    """What a stage rule may look at: the question text (stem) and, maths only, the gold (read by the fits of the number
    rules)."""

    stem: str
    gold: str | None = None

    @property
    def text(self) -> str:
        return self.stem


def plain_number(gold: str | None) -> bool:
    """The gold is a plain number: an optional minus, digits, optionally a point and digits (no LaTeX, no fraction)."""
    return gold is not None and re.fullmatch(r"-?\d+(?:\.\d+)?", str(gold).strip()) is not None


def gold_places(gold: str | None) -> int | None:
    """Decimal places of a plain-number gold; None for any other gold."""
    return len(str(gold).strip().partition(".")[2]) if plain_number(gold) else None


def _numbers(item: StageItem) -> int:
    return len(air._numbers_of(item.stem))


def _long_stem(item: StageItem) -> bool:
    return len(re.findall(r"\w+", item.stem)) >= 8


def _none(r, c, item, drawn) -> dict:
    return {}


def _e(rule_id, weight, sample=_none, fits=lambda item: True, templates=()) -> air.RuleEntry:
    # one weight for the stage's one kind, kept in RuleEntry's per-kind dict under NUMBER
    return air.RuleEntry(rule_id, {air.LETTER: 0.0, air.NUMBER: float(weight)}, sample, fits, tuple(templates))


def _m(rule_id, weight, sample=_none, fits=lambda item: True) -> air.RuleEntry:
    return _e(rule_id, weight, sample, fits, MATHS_TEMPLATES.get(rule_id, ()))


def _c(rule_id, weight, sample=_none, fits=lambda item: True) -> air.RuleEntry:
    return _e(rule_id, weight, sample, fits, CODE_TEMPLATES.get(rule_id, ()))


_NUMERIC = plain_number

MATHS_CORE: tuple[air.RuleEntry, ...] = (
    _m("own:bullet_summary", 15, lambda r, c, i, d: {"k": r.randint(2, 4)}),
    _m("own:md_headings", 15, lambda r, c, i, d: {"names": list(r.choice(HEADING_PAIRS[MATHS]))}),
    _m("own:numbered_steps", 15, lambda r, c, i, d: {"n": r.randint(2, 5)}),
    _m("own:given_numbers", 10, lambda r, c, i, d: {"k": r.randint(2, min(3, _numbers(i)))}, lambda i: _numbers(i) >= 2),
    _m("own:stem_quote", 10, lambda r, c, i, d: {"n": r.randint(3, 6)}, _long_stem),
    _m("own:check_line", 10, fits=lambda i: _NUMERIC(i.gold)),
    _m(
        "own:precision",
        10,
        lambda r, c, i, d: {"places": r.randint(gold_places(i.gold), 3)},
        lambda i: _NUMERIC(i.gold) and gold_places(i.gold) <= 3,
    ),  # fmt: skip
    _m("own:working_table", 5, fits=lambda i: _NUMERIC(i.gold)),
)
MATHS_TAIL: tuple[air.RuleEntry, ...] = (
    _m("keywords:existence", 1, lambda r, c, i, d: {"keywords": c.words(r.randint(1, 3))}),
    _m("keywords:frequency", 1, lambda r, c, i, d: {"keyword": c.word(), "relation": "at least", "frequency": r.randint(2, 3)}),
    _m("keywords:palindrome", 1),
    _m("first_word:first_word_answer", 1, lambda r, c, i, d: {"first_word": c.word()}),
    _m("detectable_format:title", 1),
)
MATHS_SECOND: tuple[air.RuleEntry, ...] = (
    _m("length_constraints:number_words", 50, lambda r, c, i, d: {"relation": "at most", "num_words": r.randint(150, 400)}),
    _m("own:confidence_line", 20),
    _m("own:no_hedging", 10),
    _m("punctuation:punctuation_exclamation", 10),
    _m("detectable_format:number_highlighted_sections", 10, lambda r, c, i, d: {"num_highlights": r.randint(1, 3)}),
)

CODE_CORE: tuple[air.RuleEntry, ...] = (
    _c("own:code_position", 15, lambda r, c, i, d: {"where": r.choice(("last", "first"))}),
    _c("own:md_headings", 15, lambda r, c, i, d: {"names": list(r.choice(HEADING_PAIRS[CODE]))}),
    _c("own:approach_bullets", 15, lambda r, c, i, d: {"k": r.randint(2, 4)}),
    _c("own:complexity_line", 13),
    _c("own:named_function", 12, lambda r, c, i, d: {"name": r.choice(FUNCTION_NAMES)}),
    _c("own:docstring", 10),
    _c("own:stdlib_only", 10),
    _c("own:max_lines", 5, lambda r, c, i, d: {"n": r.randint(*MAX_LINES_RANGE)}),
)
CODE_TAIL: tuple[air.RuleEntry, ...] = (
    _c("keywords:existence", 1, lambda r, c, i, d: {"keywords": c.words(r.randint(1, 3))}),
    _c("detectable_content:postscript", 1, lambda r, c, i, d: {"postscript_marker": r.choice(_POSTSCRIPTS)}),
)
CODE_SECOND: tuple[air.RuleEntry, ...] = (
    _c("own:explanation_budget", 60, lambda r, c, i, d: {"n": r.randint(30, 120)}),
    _c("own:complexity_line", 20),
    _c("own:stem_quote", 20, lambda r, c, i, d: {"n": r.randint(3, 6)}, _long_stem),
)

TABLES = {
    MATHS: (MATHS_CORE, MATHS_TAIL, MATHS_SECOND),
    CODE: (CODE_CORE, CODE_TAIL, CODE_SECOND),
}
for _stage, (_core, _tail, _second) in TABLES.items():
    assert abs(sum(e.weights[air.NUMBER] for e in _core) - 100 * (1 - TAIL_SHARE[_stage])) < 1e-9, _stage
    assert abs(sum(e.weights[air.NUMBER] for e in _second) - 100) < 1e-9, _stage
    for _entry in (*_core, *_tail, *_second):
        assert _entry.rule_id in OWN_KWARGS[_stage] or _entry.rule_id in CONSTRAINTS, _entry.rule_id

# Pairs (primary, second) never drawn together in a stage, beyond answer_item_rules.pair_allowed.
STAGE_PAIR_LIMITS: dict[str, tuple[tuple[str, str, str], ...]] = {
    MATHS: (),
    CODE: (("detectable_content:postscript", "own:explanation_budget", "bot default: a postscript is prose after the code"),),
}


def pair_allowed(stage: str, primary: str, second: str) -> bool:
    """Whether a second rule may be drawn with a primary rule in the stage: answer_item_rules.pair_allowed (the same rule
    twice never; two IFEval rules by build_if_dataset.compatible), then STAGE_PAIR_LIMITS."""
    if not air.pair_allowed(primary, second):
        return False
    return not any({a, b} == {primary, second} for a, b, _ in STAGE_PAIR_LIMITS[stage])


def _sentence(stage: str, entry: air.RuleEntry, kwargs: dict, rng: random.Random) -> str:
    if stage == CODE and entry.rule_id == "own:code_position":
        return rng.choice(CODE_POSITION_SENTENCES[kwargs["where"]])
    templates = entry.templates or CONSTRAINTS[entry.rule_id].templates
    if entry.rule_id == "own:md_headings":
        values = {"first": kwargs["names"][0], "second": kwargs["names"][1]}
    else:
        values = {k: _fmt(v) for k, v in kwargs.items()}
    return rng.choice(templates).format(**values)


def _pick(rng: random.Random, entries: list[air.RuleEntry]) -> air.RuleEntry | None:
    entries = [e for e in entries if e.weights[air.NUMBER] > 0]
    if not entries:
        return None
    return rng.choices(entries, weights=[e.weights[air.NUMBER] for e in entries])[0]


def tail_drawn(stage: str, rng: random.Random) -> bool:
    """Whether draw_stage_rules with this rng (fresh) draws its primary rule from the tail: its first draw."""
    return rng.random() < TAIL_SHARE[stage]


def draw_stage_rules(stage: str, stem: str, rng: random.Random, gold: str | None = None) -> air.RuleDraw:
    """One maths or code item's rules (the module's draw). gold is read on maths items only (the number rules' fits). The
    sentences: code first CODE_BLOCK_SENTENCE, then the rules' sentences in their order; the draw's ids start with
    own:single_code_block on code."""
    if stage not in RULED_STAGES:
        raise ValueError(f"no stage rules for {stage!r}")
    core, tail_entries, second_entries = TABLES[stage]
    item = StageItem(stem=str(stem), gold=str(gold) if gold is not None and stage == MATHS else None)
    tail = tail_drawn(stage, rng)  # first: whether an item's primary is a tail rule depends on its rng alone
    context = Context(rng, item.text)
    pool = [e for e in (tail_entries if tail else core) if e.fits(item)]
    primary = rng.choice(pool) if tail else _pick(rng, pool)
    chosen = [primary]
    if rng.random() < SECOND_SHARE:
        seconds = [e for e in second_entries if e.fits(item) and pair_allowed(stage, primary.rule_id, e.rule_id)]
        second = _pick(rng, seconds)
        if second is not None:
            chosen.append(second)
    drawn: dict[str, dict] = {}
    for entry in chosen:
        drawn[entry.rule_id] = entry.sample(rng, context, item, dict(drawn))
    ids = [e.rule_id for e in chosen]
    sentences = [_sentence(stage, e, drawn[e.rule_id], rng) for e in chosen]
    kwargs_list = [drawn[i] for i in ids]
    if stage == CODE:
        ids, kwargs_list, sentences = ["own:single_code_block", *ids], [{}, *kwargs_list], [CODE_BLOCK_SENTENCE, *sentences]
    return air.RuleDraw(ids=ids, kwargs=kwargs_list, sentences=sentences, tail=tail)


def check_stage_rules(stage: str, ids: list[str]) -> None:
    """RuleNotAllowedError unless the rule list is one draw_stage_rules could give an item of the stage."""
    if stage not in RULED_STAGES:
        raise air.RuleNotAllowedError(f"no stage rules for {stage!r}")
    core, tail_entries, second_entries = TABLES[stage]
    ids = list(ids)
    if stage == CODE:
        if not ids or ids[0] != "own:single_code_block":
            raise air.RuleNotAllowedError(f"{ids}: a ruled code item starts with own:single_code_block")
        ids = ids[1:]
    primaries = {e.rule_id for e in (*core, *tail_entries)}
    seconds = {e.rule_id for e in second_entries}
    if not 1 <= len(ids) <= 2 or ids[0] not in primaries:
        raise air.RuleNotAllowedError(f"{ids}: a primary rule of the {stage} stage, then at most one second rule")
    if len(ids) == 2 and (ids[1] not in seconds or not pair_allowed(stage, ids[0], ids[1])):
        raise air.RuleNotAllowedError(f"{ids[1]} is not a second rule a {stage} item may draw with {ids[0]}")


def ruled_prompt(prompt: str, draw: air.RuleDraw) -> str:
    """The question as a ruled item asks it: the unchanged prompt, a blank line, the rule sentences."""
    return str(prompt).rstrip() + "\n\n" + " ".join(draw.sentences)


def row_extra(stem: str, draw: air.RuleDraw, answer_only: float = STAGE_ANSWER_ONLY) -> dict:
    """The extra fields a ruled row gains (its own extra keeps every field it had: task_id, answer or tests)."""
    return {
        "instruction_ids": list(draw.ids),
        "kwargs": [dict(k) for k in draw.kwargs],
        "answer_only": answer_only,
        "stem": str(stem),
        "tail": draw.tail,
        "ruled": True,
    }

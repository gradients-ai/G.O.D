"""Rebuild the IF pool's maths-prompt rows as checkable IF questions (round 1 of the Cascade tournament): a maths base
prompt with 1 or 2 format rules and a number answer, graded by validator/tasks/rewards/answer_rules.py (answer right and
every rule held 1, answer right only CHECKABLE_IF_ANSWER_ONLY, otherwise 0).

Candidates: IF pool rows of source if_multi whose source_id (the `key` of allenai/IF_multi_constraints_upto5) starts with
one of CHECKABLE_PREFIXES. That key is the id of the Tulu-3 SFT mixture row the IF-RLVR prompt was made from
(allenai/tulu-3-sft-mixture, columns id, messages, source; read at a pinned revision, only the rows of the two subsets):

  1. Join on the id, then confirm on the text: build_if_dataset.base_id(the source's user turn) must equal the row's
     base_id (the IF-RLVR prompt is the source problem plus constraint sentences, which the IF build cut out again). An id
     that resolves to another text is not checkable. An id that does not resolve is joined on base_id alone: exactly one
     source row with that base_id, else not checkable (unresolved or ambiguous).
  2. Gold = the last balanced \\boxed{...} of the source's assistant turn (math_answer.py's rule). It must be one number:
     an integer, a decimal of at most 4 places, a/b or \\frac{a}{b} (a sign, "$" and thousands commas allowed); it is
     stored normalised (e.g. "1200", "-0.75", "3/4"). Anything else (an expression, an interval, several values, a unit)
     is not checkable.
  3. Second reference, the GSM8K-style subset only: the expected_answer of nvidia/OpenMathInstruct-2, as the Tulu subset
     ai2-adapt-dev/tulu_v3.9_open_math_2_gsm8k_50k carries it (its problem, expected_answer columns; the subset is the
     OpenMathInstruct-2 rows the mixture took, so OpenMathInstruct-2 itself, 14M rows, is not streamed), by the problem's
     base_id. Both present and not equal as numbers: not checkable. No reference found: counted, still checkable.
  4. Gold filters (GOLD_FILTER_REASONS, each counted per source): the question (the base prompt) must ask for exactly
     one number from its own text, else stem_reason names why (multi_part, figure, multiple_choice, asks_non_number,
     several_answers, plus_minus); and the source's worked solution must reach the gold, else solution_reason names
     why (plus_minus, several_answers, rounded, repeating_decimal, inexact_step, solution_doubts, worked_disagrees,
     no_worked_answer). The worked value is the last code output (NuminaMath-TIR) or the last "= number" before the
     box (GSM8K-style), compared with the gold by math-verify (math_answer.py's comparer: 62.5 is not 62). A filtered
     row is not checkable.
  5. Second answer source, the NuminaMath-TIR subset only (--numina-cot): AI-MO/NuminaMath-CoT at NUMINA_COT_REVISION
     (parquet files checked against NUMINA_COT_FILES), joined on the problem's base_id. Every CoT solution of that
     problem must box the gold (parse_gold, else math-verify), else cot_disagrees; no CoT problem with that text is
     cot_unmatched. Both are gold filters. The TIR solutions were kept where they matched the CoT answer, so the two
     agree on most rows: this catches the TIR rows that did not, not a CoT solution wrong in the same way.

A checkable row is built again from its base prompt (same base_id, source and source_id, new id): rules from
answer_item_rules.draw_rules(base prompt, None, Random(f"{PUBLIC_SEED}:checkable:{base_id}"), NUMBER, gold) (a primary
rule, on half the rows a second; the gold's form only gates own:precision, own:as_fraction and own:answer_in_words);
prompt = base prompt, a blank line, then the draw's sentences (how to state the answer first); extra {id, base_id,
answer_item_rules.row_extra (instruction_ids, kwargs, content, answer_kind "number", answer_only, stem = the base
prompt, tail), answer, checkable true}, validated with answer_rules.validate_answer_rows. The base
prompt text is the IF build's base_prompts.jsonl entry (--base-prompts, keyed by base_id: the exact text the IF build
paired), else the source's user turn (same base_id, so the same normalised words; counted). Every other row, the
candidates that are not checkable included, is copied byte for byte.

Overlap with the maths pool (round 2's test): every candidate row (checkable or not: both are maths problems) whose base
prompt equals a maths pool question (base_id: the normalised words) or shares a run of OVERLAP_WORDS words with one
(a prompt under OVERLAP_WORDS words: equality only) is dropped from the output file altogether, so neither problem sits
in the other stage's training file. overlap_index / overlapping are the same check for the draw-time guard.

    python -m ops.tools.side_tournament.build_checkable_if --pool /data/if/2027-01-02/pool.jsonl \\
        --base-prompts /data/if/2027-01-01/base_prompts.jsonl --tulu /data/tulu3/ --gsm8k-ref /data/gsm8k50k/train.parquet \\
        --numina-cot /data/numinamath_cot/data/ --numina-cot-revision 9d8d210c9f6a36c8f3cd84045668c9b7800ef517 \\
        --maths-pool /data/maths/2027-01-02/pool.jsonl --maths-manifest /data/maths/2027-01-02/manifest.json \\
        --out /data/if/2027-01-03 --version 2027-01-03

--tulu is a directory of the mixture's parquet files (or a jsonl file of {id, messages, source} rows); --tulu-revision
and --gsm8k-ref-revision record the pinned revisions in the manifest. --maths-pool may be given more than once (a maths
set of train.jsonl + test.jsonl). Writes only under --out: pool.jsonl and manifest.json (json.dumps(indent=2) plus a
newline; the tool prints its sha256, the value to pin in stages.py after a hand check of 100 golds per source and the
upload). Files are read line by line and parquet batch by batch. Stdlib plus pyarrow for the parquet sources.
"""

import argparse
import ast
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter
from collections.abc import Iterable
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from datetime import timezone
from fractions import Fraction
from pathlib import Path

from ops.tools.side_tournament import answer_item_rules as air
from ops.tools.side_tournament.build_code_dataset import ngram_hashes
from ops.tools.side_tournament.build_code_dataset import words
from ops.tools.side_tournament.build_if_dataset import PUBLIC_SEED
from ops.tools.side_tournament.build_if_dataset import base_id
from validator.tasks.rewards.answer_rules import validate_answer_rows


SCHEMA_VERSION = 1
POOL_FILE = "pool.jsonl"
MANIFEST_FILE = "manifest.json"
TULU_DATASET = "allenai/tulu-3-sft-mixture"
GSM8K_REF_DATASET = "ai2-adapt-dev/tulu_v3.9_open_math_2_gsm8k_50k"  # nvidia/OpenMathInstruct-2's expected_answer
# NuminaMath-TIR's problems with their chain-of-thought solutions: the second answer source of the TIR rows. Read at
# this revision; main() refuses parquet files whose sha256 is not the pinned one.
NUMINA_COT_DATASET = "AI-MO/NuminaMath-CoT"
NUMINA_COT_REVISION = "9d8d210c9f6a36c8f3cd84045668c9b7800ef517"
NUMINA_COT_FILES = {
    "test-00000-of-00001.parquet": "62f94a9529fadf5fa08711ac932205eb4ee9fe57320052c8bb6a61ba0759d731",
    "train-00000-of-00005.parquet": "25c0fa2ca96dd8078470ad1bbc439d0d211fd8b7d22e04abf7f61e9be9bf9ec3",
    "train-00001-of-00005.parquet": "2d4ba17018b6563728e0a92b38ee965479476cc41975923c224391e90b436236",
    "train-00002-of-00005.parquet": "c607c18379548f4fda05981f871518adf2506adc870825f5ccbf91a1fbb38183",
    "train-00003-of-00005.parquet": "e07293604d1ae0d16dc2708c9c51205760a0253c999e1a5a2ffd971474b3c06d",
    "train-00004-of-00005.parquet": "e3929523d643d93c705444c349b3cc6467cfd27ce8fe502211279889d9b753b9",
}
NUMINA = "numinamath_tir"
GSM8K = "gsm8k"
# source_id prefix -> the short source name in the counts
CHECKABLE_PREFIXES = {
    "ai2-adapt-dev/numinamath_tir_math_decontaminated_": NUMINA,
    "ai2-adapt-dev/tulu_v3.9_open_math_2_gsm8k_50k_": GSM8K,
}
OVERLAP_WORDS = 14  # a shared run of 14 words (the contamination index's rule: two chained 13-grams)
MAX_DECIMALS = 4
READ_BYTES = 1 << 20


class CheckableBuildError(ValueError):
    pass


# ---- gold answers


def last_boxed(text: str) -> str | None:
    """The content of the last balanced \\boxed{...} (math_answer.py's rule), None without one."""
    opening = "\\boxed{"
    start = text.rfind(opening)
    while start != -1:
        depth, index = 1, start + len(opening)
        while index < len(text):
            char = text[index]
            if char == "\\" and index + 1 < len(text):
                index += 2
                continue
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return text[start + len(opening) : index]
            index += 1
        start = text.rfind(opening, 0, start)
    return None


_INT = r"\d{1,3}(?:,\d{3})+|\d+"
_FRAC = re.compile(r"(-?)\\d?frac\{(\d+)\}\{(\d+)\}")
_SLASH = re.compile(r"(-?)(\d+)/(\d+)")
_DECIMAL = re.compile(rf"(-?)({_INT})(?:\.(\d+))?")


def parse_gold(value: str) -> str | None:
    """The gold as one normalised number ("1200", "-0.75", "3/4"), None when it is not one number."""
    text = value.strip()
    text = re.sub(r"^\$+|\$+$", "", text).strip()
    text = text.replace("\\$", "").replace("\\!", "").replace("\\,", "").replace(" ", "").replace("−", "-")
    text = text.removeprefix("+")
    found = _FRAC.fullmatch(text)
    if found:
        top, bottom = int(found.group(2)), int(found.group(3))
        return None if bottom == 0 else f"{found.group(1)}{top}/{bottom}"
    found = _SLASH.fullmatch(text)
    if found:
        return None if int(found.group(3)) == 0 else f"{found.group(1)}{int(found.group(2))}/{int(found.group(3))}"
    found = _DECIMAL.fullmatch(text)
    if not found:
        return None
    sign, whole, places = found.group(1), found.group(2).replace(",", ""), found.group(3)
    if places is not None and len(places) > MAX_DECIMALS:
        return None
    number = str(int(whole)) + (f".{places}" if places else "")
    return ("-" if sign and Fraction(number) != 0 else "") + number


def same_number(a: str, b: str) -> bool:
    try:
        return Fraction(a) == Fraction(b)
    except (ValueError, ZeroDivisionError):
        return False


# ---- gold filters: a gold that parses as one number is kept only when the question asks for exactly that one number


_PAREN_MARK = r"(?<![\w^)\]}'])[(（]\s*MARK\s*[)）]"
_MULTI_PART = (
    ("1", "2"),
    ("I", "II"),
    ("i", "ii"),
    ("a", "b"),
)
_LINE_PARTS = re.compile(r"(?m)^\s*(?:\$?\(?\s*)?(?:1|a)\s*[.)]\s+\S[\s\S]*^\s*(?:\$?\(?\s*)?(?:2|b)\s*[.)]\s+\S")
_PART_WORD = re.compile(r"\b[Pp]art\s*\(?\s*(?:[1-9]|[A-Da-d]|I{1,3}|one|two|three)\b")
_PROOF = re.compile(r"\b(?:prove|show that|explain)\b", re.IGNORECASE)
_CIRCLED = re.compile(r"[①②③④⑤⑥⑦⑧⑨⑩]|[ⅠⅡⅢⅣ]")
_BLANK = re.compile(r"(?:\\?_){3,}|\(\s*\)|（\s*）")
_QUESTION = re.compile(r"\?(?=\s|$|[\"')\]$])|？")
_FIGURE = re.compile(
    r"\b(?:diagrams?|pictured|illustrated|fig\.|figure\s*\d|Venn|(?:as|is|are)\s+shown|shown\s+(?:below|above|here|in|on)"
    r"|(?:the|this|that|following|given|adjacent|accompanying|attached|below|above)\s+(?:figures?|pictures?(?!\s+frames?)"
    r"|illustrations?|drawings?|images?|charts?|graphs?(?!\s+of\b)|plots?)|(?:following|in the|from the|using the)\s+tables?"
    r"|(?:figures?|pictures?|images?|charts?|tables?|graphs?|grids?)\s+(?:below|above|shown|here))\b|\[asy\]",
    re.IGNORECASE,
)
_TABLE_GIVEN = re.compile(r"(?m)^\s*\|.*\|.*\|\s*$|\\begin\{(?:tabular|array)\}")
_CHOICE_LINE = re.compile(r"(?m)^\s*\(?\s*([A-E])\s*[.):：]\s*\S")
_CHOICE_INLINE = re.compile(r"(?<![\w^])\(\s*([A-E])\s*\)|\\textbf\{\s*\(\s*([A-E])\s*\)|\$\\mathrm\{\(?([A-E])\)?\}")
_NON_NUMBER_ASK = re.compile(
    r"^\s*(?:who|whom|whose|which\s+(?:one|person|team|store|option|company|is|of\s+the\s+(?:two|three|following)\b)"
    r"|is|are|was|were|does|do|did|can|could|will|would|should|has|have|prove|show|determine\s+whether|explain)\b",
    re.IGNORECASE,
)
_SQUARE_ROOT_ASK = re.compile(r"(?<!arithmetic )\bsquare roots?\b(?! of (?:the )?(?:arithmetic))", re.IGNORECASE)
_SEVERAL_ASK = re.compile(
    r"\b(?:find|determine|list|what are|give)\b[^.?]{0,40}\ball\b|\ball (?:the )?(?:possible|real|integer|positive|negative)?\s*"
    r"(?:values|solutions|roots|pairs|triples|numbers|integers)\b",
    re.IGNORECASE,
)
_SEVERAL_SUMMED = re.compile(
    r"\b(?:sum|product|number|count|how many|total|average|mean|largest|smallest|greatest|least|maximum|minimum)\b", re.I
)
_PLUS_MINUS = re.compile(r"\\pm\b|\\mp\b|±|∓|\+/-")
_ROUNDING = re.compile(
    r"\bround(?:s|ed|ing)?\b(?![- ]trips?)|\bapproximat\w*|\\approx|≈|\bnearest\b|\bwhole numbers?\b|\btruncat\w*"
    r"|\bfloor\b|\bceil\w*"
    r"|(?:can ?not|can't|cannot|couldn't|could not|don't|do not|doesn't|does not|isn't|is not|aren't|are not|won't|will not)"
    r"\s+(?:\w+\s+){0,3}(?:(?:a |an )?(?:fraction|half|part|partial|decimal|non-?integer|fractional)\b|\d*\.\d+ (?:of|an?)\b"
    r"|(?:split|divided|broken|halved)\b)"
    r"|\bfraction(?:al)? (?:of an? |part)|\binteger division\b|\bremainder\b|\bnot (?:a )?(?:whole|integer)\b"
    r"|\bassum\w* (?:that )?(?:\w+ )?(?:has|have|had|is|are|gets?|got)\s+\d",
    re.IGNORECASE,
)
_DOUBTS = re.compile(
    r"\b(?:mistake|mistaken|rephras\w*|re-?interpret\w*|misinterpret\w*|meaningless|typos?|contradict\w*|inconsisten\w*"
    r"|(?:doesn't|does not|didn't|did not|wouldn't|would not) make sense|unclear|ambiguous|ambiguity|impossible|not possible"
    r"|(?:can't|cannot|can not) (?:\w+ ){0,3}negative|negative (?:number|amount) of|assuming"
    # an assumption, not "let's assume she has x books"
    r"|(?:let's|let us|we(?:'ll| will)?) assume(?![^.]{0,60}(?<![\w$])\$?[b-hj-z]\$?(?![\w$])))\b",
    re.IGNORECASE,
)
_ASSIGNED_NUMBER = re.compile(r"=\s*\\?\$?\s*(-?\d[\d,]*(?:\.\d+)?)(?![\d.,]*\s*[*/x×^(+\-−÷])")
_OUTPUT_BLOCK = re.compile(r"```output\s*\n(.*?)```", re.DOTALL)
_CODE_BLOCK = re.compile(r"```.*?```", re.DOTALL)
GOLD_FILTER_REASONS = (
    "answer_in_stem",
    "multi_part",
    "figure",
    "multiple_choice",
    "asks_non_number",
    "several_answers",
    "plus_minus",
    "rounded",
    "repeating_decimal",
    "inexact_step",
    "solution_doubts",
    "worked_disagrees",
    "no_worked_answer",
    "cot_unmatched",
    "cot_disagrees",
)
NOT_CHECKABLE_REASONS = (
    "unresolved",
    "ambiguous",
    "text_mismatch",
    "no_base_prompt",
    "no_box",
    "not_a_number",
    "reference_disagrees",
    "duplicate_base",
    *GOLD_FILTER_REASONS,
)


def _last_question(stem: str) -> str:
    """The sentence the stem ends its ask with: the last one that ends in a question mark, else the last sentence."""
    sentences = [s.strip() for s in re.split(r"(?<=[.?!？。])\s+", stem.strip()) if s.strip()]
    asks = [s for s in sentences if s.endswith(("?", "？"))]
    return (asks or sentences or [""])[-1]


def stem_reason(stem: str) -> str | None:
    """Why the question is not one ask with one number answer a solver can reach from its text, None when it is.

    answer_in_stem: the text states its answer in a \\boxed{}; asks_non_number: it asks for a proof or an explanation,
    or its ask is who / which one / yes-no; multiple_choice: lettered options; multi_part: several parts ((1)/(2),
    (a)/(b), (I)/(II), circled numbers or Roman numeral signs, "Part 1", numbered lines, two or more answer blanks, two
    or more question marks); figure: a figure, diagram, picture, chart or table the text refers to and does not give (an
    inline markdown or LaTeX table counts as given for a table); several_answers: it asks for all the values or
    solutions (not their sum, count or extremum); plus_minus: it asks for a square root (two answers, the arithmetic
    square root excepted)."""
    text = stem
    if "\\boxed" in text:
        return "answer_in_stem"
    if _PROOF.search(text):
        return "asks_non_number"
    lines = {m.group(1) for m in _CHOICE_LINE.finditer(text)}
    inline = {next(g for g in m.groups() if g) for m in _CHOICE_INLINE.finditer(text)}
    if {"A", "B"} <= lines or {"A", "B"} <= inline:
        return "multiple_choice"
    for marks in _MULTI_PART:
        if all(re.search(_PAREN_MARK.replace("MARK", re.escape(mark)), text) for mark in marks):
            return "multi_part"
    if _PART_WORD.search(text) or len(_CIRCLED.findall(text)) >= 2 or _LINE_PARTS.search(text):
        return "multi_part"
    if len(_BLANK.findall(text)) >= 2 or len(_QUESTION.findall(text)) >= 2:
        return "multi_part"
    figure = _FIGURE.search(text)
    if figure and not (re.search(r"table", figure.group(0), re.I) and _TABLE_GIVEN.search(text)):
        return "figure"
    ask = _last_question(text)
    if _NON_NUMBER_ASK.search(ask):
        return "asks_non_number"
    several = _SEVERAL_ASK.search(ask)
    if several and not _SEVERAL_SUMMED.search(ask):
        return "several_answers"
    if _SQUARE_ROOT_ASK.search(ask):
        return "plus_minus"
    return None


def _prose(solution: str) -> str:
    """The solution without its code and output blocks."""
    return _CODE_BLOCK.sub(" ", solution)


def worked_answer(solution: str, name: str) -> str | None:
    """The final value the worked solution computes before it states the box: the last line of the last code output
    block (NuminaMath-TIR, whose solutions run Python), else the last "= number" of the text before the last
    \\boxed{ (the GSM8K-style solutions' arithmetic; a box written straight after "=" is that value itself); None when
    there is none."""
    cut = solution.rfind("\\boxed{")
    head = solution[:cut] if cut != -1 else solution
    if name == NUMINA:
        outputs = _OUTPUT_BLOCK.findall(head) or _OUTPUT_BLOCK.findall(solution)
        if outputs:
            lines = [line.strip() for line in outputs[-1].strip().splitlines() if line.strip()]
            return lines[-1] if lines else None
    if cut != -1 and re.search(r"=\s*\\?\$?\s*$", head):
        return last_boxed(solution)
    found = _ASSIGNED_NUMBER.findall(_prose(head))
    return found[-1].replace(",", "") if found else None


_WORKED_NUMBER = re.compile(r"(?<![\w./])-?\d+(?:/\d+|\.\d+(?:[eE][-+]?\d+)?|[eE][-+]?\d+)?(?![\w./])")


def _close(value: str, gold: str) -> bool:
    """A printed float equals the gold to float noise (1e-9 relative): 1.0000000000000002 is 1, 6.666666666666667 is 20/3
    and not 6.67."""
    try:
        got = float(Fraction(value)) if "/" in value else float(value)
        want = float(Fraction(gold))
    except (ValueError, ZeroDivisionError, OverflowError):
        return False
    return abs(got - want) <= 1e-9 * max(1.0, abs(want))


def worked_agrees(worked: str, gold: str) -> bool:
    """The worked value equals the gold: by validator/tasks/rewards/math_answer.py's comparer (math-verify, so 62.5 is
    not 62) or, for a printed float, to float noise. A worked line that prints several numbers (a tuple, a dict of
    solved symbols, a labelled line) agrees when one of them is the gold; one with none disagrees."""
    from math_verify import parse
    from math_verify import verify

    value = worked.strip().rstrip(".").strip("$").strip()
    value = re.sub(r"Fraction\((-?\d+),\s*(\d+)\)", r"\1/\2", value)
    if _close(value, gold) or _mv_equal(parse, verify, value, gold):
        return True
    return any(_close(n, gold) for n in _WORKED_NUMBER.findall(value))


def _mv_equal(parse, verify, value: str, gold: str) -> bool:
    try:
        got = parse("\\boxed{" + value + "}")
        want = parse("\\boxed{" + gold + "}")
        return bool(got and want and verify(want, got))
    except Exception:
        return False


def _boxed_all(text: str) -> list[str]:
    out, start = [], text.find("\\boxed{")
    while start != -1:
        depth, index = 1, start + len("\\boxed{")
        while index < len(text) and depth:
            if text[index] == "\\" and index + 1 < len(text):
                index += 2
                continue
            depth += {"{": 1, "}": -1}.get(text[index], 0)
            index += 1
        if depth == 0:
            out.append(text[start + len("\\boxed{") : index - 1])
        start = text.find("\\boxed{", index)
    return out


_STEP_LHS = re.compile(r"[\d.,$\s+\-*/×÷−()x]*$")
_STEP_RHS = re.compile(r"\s*\\?\$?\s*(-?\d[\d,]*(?:\.\d+)?)(?![\d.,]*\s*[*/×x÷^+\-−(%])")
# unit words between a number and the next operator or "=" (not "x", which is "times")
_UNIT_WORDS = re.compile(r"(?<=\d)(?:\s+(?!x\b)[A-Za-z][A-Za-z'/-]*){1,3}(?=\s*(?:[-+*/×÷]|=))")
STEP_TOLERANCE = Fraction(1, 10**6)  # relative: a float printed to 16 digits passes, 2/3 written 0.67 or 0.6666 does not


def _arithmetic(node: ast.AST) -> Fraction:
    if isinstance(node, ast.Expression):
        return _arithmetic(node.body)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return Fraction(str(node.value))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_arithmetic(node.operand)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        left, right = _arithmetic(node.left), _arithmetic(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        return left / right
    raise ValueError("not plain arithmetic")


def inexact_step(prose: str) -> str | None:
    """The first written step "a op b ... = c" of plain numbers (+ - * / x, $ and thousands commas allowed) whose c is
    not its left side exactly (to STEP_TOLERANCE), None when every such step holds: a GSM8K-style solution that writes
    230 / 3 = 76.67 or 24 / 7 = 3 went on with a rounded or wrong value. Up to three unit words after a number ("62
    miles / 3", "$1.1 billion * 4/3", "660 hours / 9 months =") are read past; steps with any other word or a symbol
    in them are skipped."""
    prose = _UNIT_WORDS.sub("", prose)
    for eq in re.finditer("=", prose):
        lhs = _STEP_LHS.search(prose[max(0, eq.start() - 160) : eq.start()]).group(0)
        lhs = re.split(r"[.,](?!\d)", lhs)[-1].lstrip()  # a sentence's full stop before the step is not part of it
        start = eq.start() - len(lhs)
        token = re.search(r"(\S*)(\s*)$", prose[:start])
        joined = token.group(1) and not token.group(2)  # "a_{10} + 1": the step is part of a longer term
        if (joined and token.group(1)[-1].isalnum()) or re.search(r"^\\|[_{}^%\\]$", token.group(1)):  # "\\cdot 20 + 7"
            continue
        rhs = _STEP_RHS.match(prose, eq.end())
        if not rhs:
            continue
        expression = lhs.replace("$", "").replace(",", "").replace("×", "*").replace("÷", "/").replace("−", "-")
        expression = re.sub(r"(?<=[\d)])\s*x\s*(?=\(?\d)", " * ", expression).strip()
        if "x" in expression or not re.search(r"\d\s*[-+*/]\s*\(?\s*\d", expression):
            continue
        try:
            value = _arithmetic(ast.parse(expression, mode="eval"))
        except (SyntaxError, ValueError, ZeroDivisionError):
            continue
        stated = Fraction(rhs.group(1).replace(",", ""))
        if abs(value - stated) > STEP_TOLERANCE * max(1, abs(value)):
            return prose[start : rhs.end()].strip()
    return None


def repeating_decimal(gold: str) -> bool:
    """A decimal gold of 2 or more places that is a third or a sixth cut short (5.33, 26.67, 2.833) and not that value
    exactly: the GSM8K-style solutions write 16/3 as 5.33 with no rounding word, and their answers are plain
    arithmetic, so such a gold is a rounded one (the same test would flag exact NuminaMath golds such as 0.33 = 33/100,
    so it is for GSM8K only)."""
    if "." not in gold or "/" in gold or len(gold.split(".")[1]) < 2:
        return False
    value = Fraction(gold)
    half = Fraction(1, 2 * 10 ** len(gold.split(".")[1]))
    return any(abs(Fraction(round(value * d), d) - value) < half and (value * d).denominator != 1 for d in (3, 6))


def solution_reason(solution: str, stem: str, gold: str, name: str) -> str | None:
    """Why the source's worked solution does not support its boxed gold, None when it does.

    plus_minus: the solution's prose writes a plus-minus before the gold's magnitude (the answer has two signs);
    several_answers: it boxes two or more different values; rounded: it rounds, approximates, truncates or drops a
    fraction on the way and the question does not ask for that (round / nearest / approximately / whole / estimate in
    the stem); repeating_decimal (GSM8K-style only): the gold is a third or a sixth cut short (repeating_decimal())
    and the question does not ask for rounding; inexact_step (GSM8K-style only, whose solutions are plain
    arithmetic): a written arithmetic step does not hold exactly (inexact_step()); solution_doubts (GSM8K-style only;
    the TIR solutions retry their code in these words): the solution calls the question a mistake, ambiguous or
    impossible, rephrases it or fills a gap by assuming; worked_disagrees: its final worked value (worked_answer) is
    not the gold (worked_agrees); no_worked_answer: it shows no worked value at all."""
    prose = _prose(solution)
    magnitude = gold.lstrip("-")
    if re.search("(?:" + _PLUS_MINUS.pattern + r")\s*\\?\(?\s*" + re.escape(magnitude) + r"(?![\d./])", prose):
        return "plus_minus"
    boxed = {parse_gold(v) or v.strip() for v in _boxed_all(solution)}
    if len(boxed) > 1:
        return "several_answers"
    if _ROUNDING.search(prose) and not re.search(r"\bround|\bnearest\b|\bapproximat|\bwhole\b|\bestimat", stem, re.I):
        return "rounded"
    if name == GSM8K and repeating_decimal(gold) and not re.search(r"\bround|\bnearest\b|\bapproximat|\bestimat", stem, re.I):
        return "repeating_decimal"
    if name == GSM8K and inexact_step(prose) is not None:
        return "inexact_step"
    if name == GSM8K and _DOUBTS.search(prose):
        return "solution_doubts"
    worked = worked_answer(solution, name)
    if worked is None:
        return "no_worked_answer"
    if not worked_agrees(worked, gold):
        return "worked_disagrees"
    return None


# ---- overlap with the maths pool


@dataclass
class OverlapIndex:
    """The maths pool's questions as base_ids and OVERLAP_WORDS-word n-gram hashes."""

    base_ids: set
    ngrams: set
    questions: int = 0


def overlap_index(texts: Iterable[str]) -> OverlapIndex:
    index = OverlapIndex(set(), set())
    for text in texts:
        index.questions += 1
        index.base_ids.add(base_id(text))
        index.ngrams |= ngram_hashes(text, OVERLAP_WORDS)
    return index


def overlapping(text: str, index: OverlapIndex) -> str | None:
    """ "equal" when the text's normalised words equal a maths question's, "shared_run" when it shares a run of
    OVERLAP_WORDS words with one (checked only from OVERLAP_WORDS words on), else None."""
    if base_id(text) in index.base_ids:
        return "equal"
    if len(words(text)) >= OVERLAP_WORDS and not ngram_hashes(text, OVERLAP_WORDS).isdisjoint(index.ngrams):
        return "shared_run"
    return None


def maths_texts(paths: Iterable[str]) -> Iterator[str]:
    """The question text (prompt) of every row of maths pool files, line by line."""
    for path in paths:
        with open(path, "rb") as f:
            for number, raw in enumerate(f, start=1):
                if not raw.strip():
                    continue
                row = json.loads(raw)
                if not isinstance(row, dict) or not isinstance(row.get("prompt"), str):
                    raise CheckableBuildError(f"{path} line {number}: no prompt")
                yield row["prompt"]


# ---- sources


def _iter_parquet(path: str, columns: list[str], batch: int = 512) -> Iterator[dict]:
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    names = [c for c in columns if c in pf.schema_arrow.names]
    for part in pf.iter_batches(batch_size=batch, columns=names):
        yield from part.to_pylist()


def _iter_rows(path: str, columns: list[str]) -> Iterator[dict]:
    """Rows of a parquet file, a directory of them (sorted) or a jsonl file."""
    if os.path.isdir(path):
        for name in sorted(os.listdir(path)):
            if name.endswith(".parquet"):
                yield from _iter_parquet(os.path.join(path, name), columns)
        return
    if path.endswith(".parquet"):
        yield from _iter_parquet(path, columns)
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def _turn(messages: object, role: str, last: bool = False) -> str | None:
    if not isinstance(messages, list):
        return None
    found = [m.get("content") for m in messages if isinstance(m, dict) and m.get("role") == role]
    found = [t for t in found if isinstance(t, str)]
    if not found:
        return None
    return found[-1] if last else found[0]


def source_of(source_id: str) -> str | None:
    for prefix, name in CHECKABLE_PREFIXES.items():
        if source_id.startswith(prefix):
            return name
    return None


@dataclass
class SourceRow:
    user: str
    gold_raw: str | None
    base: str
    solution: str = ""


def read_tulu(path: str, wanted_ids: set[str], wanted_bases: set[str]) -> tuple[dict[str, SourceRow], dict[str, list[str]]]:
    """(id -> source row, for the wanted ids; base_id -> ids of every subset row whose base_id is wanted)."""
    by_id: dict[str, SourceRow] = {}
    by_base: dict[str, list[str]] = {}
    for row in _iter_rows(path, ["id", "messages", "source"]):
        rid = str(row.get("id") or "")
        if source_of(rid) is None:
            continue
        user = _turn(row.get("messages"), "user")
        if user is None:
            continue
        bid = base_id(user)
        if bid in wanted_bases:
            by_base.setdefault(bid, []).append(rid)
        if rid in wanted_ids or bid in wanted_bases:
            assistant = _turn(row.get("messages"), "assistant", last=True) or ""
            by_id[rid] = SourceRow(user=user, gold_raw=last_boxed(assistant), base=bid, solution=assistant)
    return by_id, by_base


def read_cot(path: str, wanted_bases: set[str]) -> dict[str, list[str | None]]:
    """base_id of the problem -> the last \\boxed{} of each of its NuminaMath-CoT solutions (None for one without a box),
    for the wanted base_ids only."""
    out: dict[str, list[str | None]] = {}
    for row in _iter_rows(path, ["problem", "solution"]):
        problem = row.get("problem")
        if not isinstance(problem, str):
            continue
        bid = base_id(problem)
        if bid in wanted_bases:
            out.setdefault(bid, []).append(last_boxed(str(row.get("solution") or "")))
    return out


def cot_agrees(boxed: str | None, gold: str) -> bool:
    """A CoT solution's box is the gold: the same number after parse_gold, or equal by math-verify (math_answer.py's
    comparer). No float tolerance: a CoT box of 0.489 is not 43/88."""
    if boxed is None:
        return False
    parsed = parse_gold(boxed)
    if parsed is not None and same_number(parsed, gold):
        return True
    from math_verify import parse
    from math_verify import verify

    return _mv_equal(parse, verify, boxed.strip(), gold)


def cot_reason(boxes: list[str | None] | None, gold: str) -> str | None:
    """cot_unmatched: no NuminaMath-CoT problem has the row's normalised text (base_id); cot_disagrees: one of the
    matched CoT solutions boxes another answer (a text with two CoT answers is doubtful too); None when every one
    agrees."""
    if not boxes:
        return "cot_unmatched"
    return None if all(cot_agrees(box, gold) for box in boxes) else "cot_disagrees"


def read_reference(path: str, wanted_bases: set[str]) -> dict[str, list[str]]:
    """base_id of the problem -> its expected_answer values (OpenMathInstruct-2's, via the Tulu GSM8K subset)."""
    out: dict[str, list[str]] = {}
    for row in _iter_rows(path, ["problem", "expected_answer"]):
        problem = row.get("problem")
        if not isinstance(problem, str):
            continue
        bid = base_id(problem)
        if bid in wanted_bases:
            out.setdefault(bid, []).append(str(row.get("expected_answer") or ""))
    return out


# ---- rows


def checkable_row(base: dict, gold: str) -> dict:
    """The rebuilt row of a checkable base prompt ({base_id, source, source_id, prompt}) with its gold (normalised)."""
    prompt_text = base["prompt"]
    draw = air.draw_rules(prompt_text, None, random.Random(f"{PUBLIC_SEED}:checkable:{base['base_id']}"), air.NUMBER, gold)
    ids, kwargs_list = draw.ids, draw.kwargs
    prompt = prompt_text + "\n\n" + " ".join(draw.sentences)
    spec = json.dumps(
        {"base_id": base["base_id"], "ids": ids, "kwargs": kwargs_list, "prompt": prompt, "checkable": True}, sort_keys=True
    )
    qid = "if-" + hashlib.blake2b(spec.encode(), digest_size=8).hexdigest()
    extra = {
        "id": qid,
        "base_id": base["base_id"],
        **air.row_extra(air.NUMBER, prompt_text, None, draw, air.CHECKABLE_IF_ANSWER_ONLY),
        "answer": gold,
        "checkable": True,
    }
    return {
        "id": qid,
        "prompt": prompt,
        "base_id": base["base_id"],
        "source": base["source"],
        "source_id": base["source_id"],
        "instruction_ids": ids,
        "kwargs": kwargs_list,
        "extra": json.dumps(extra),
    }


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(READ_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def _pool_rows(path: str) -> Iterator[tuple[bytes, dict]]:
    with open(path, "rb") as f:
        for number, raw in enumerate(f, start=1):
            line = raw.rstrip(b"\r\n")
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise CheckableBuildError(f"{path} line {number}: not JSON ({e})") from e
            if not isinstance(row, dict):
                raise CheckableBuildError(f"{path} line {number}: not a JSON object")
            yield line, row


def _candidate(row: dict) -> str | None:
    return source_of(str(row.get("source_id") or "")) if row.get("source") == "if_multi" else None


def read_base_prompts(path: str | None, wanted: set[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path:
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("base_id") in wanted:
                out[row["base_id"]] = row["prompt"]
    return out


def build(
    pool_path: str,
    out: str,
    tulu_path: str,
    maths_paths: list[str],
    base_prompts_path: str | None = None,
    reference_path: str | None = None,
    version: str | None = None,
    source_info: dict | None = None,
    maths_manifest_sha256: str | None = None,
    built_at: str | None = None,
    cot_path: str | None = None,
) -> tuple[dict, str]:
    """Write out/pool.jsonl and out/manifest.json; (manifest, manifest sha256)."""
    # pass 1: the candidates
    rows_read = 0
    candidates: dict[str, int] = Counter()
    cand_ids: set[str] = set()
    cand_bases: set[str] = set()
    numina_bases: set[str] = set()
    for _, row in _pool_rows(pool_path):
        rows_read += 1
        name = _candidate(row)
        if name is not None:
            candidates[name] += 1
            cand_ids.add(str(row["source_id"]))
            cand_bases.add(str(row["base_id"]))
            if name == NUMINA:
                numina_bases.add(str(row["base_id"]))
    base_text = read_base_prompts(base_prompts_path, cand_bases)
    by_id, by_base = read_tulu(tulu_path, cand_ids, cand_bases)
    reference = read_reference(reference_path, cand_bases) if reference_path else None
    cot = read_cot(cot_path, numina_bases) if cot_path else None
    index = overlap_index(maths_texts(maths_paths))

    stats = {name: Counter() for name in CHECKABLE_PREFIXES.values()}
    examples: dict[str, list] = {}
    seen_bases: set[str] = set()
    written = checkable_written = 0
    overlap = Counter()
    primary_rules, second_rules, tails = Counter(), Counter(), 0
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    digest, size = hashlib.sha256(), 0
    written_extras: list[str] = []
    with open(out_dir / POOL_FILE, "wb") as sink:
        for line, row in _pool_rows(pool_path):
            name = _candidate(row)
            data = line
            if name is not None:
                s = stats[name]
                sid, bid = str(row["source_id"]), str(row["base_id"])
                reason, gold, base = _judge(sid, bid, name, by_id, by_base, reference, base_text, seen_bases, s, cot)
                text = base["prompt"] if base else base_text.get(bid) or (by_id[sid].user if sid in by_id else None)
                hit = overlapping(text, index) if text else None
                if hit is not None:
                    overlap[f"{'checkable' if reason is None else 'plain'}_{hit}"] += 1
                    s["overlap_dropped"] += 1
                    seen_bases.add(bid)
                    continue
                if reason is None:
                    s["checkable"] += 1
                    seen_bases.add(bid)
                    new = checkable_row(base, gold)
                    primary_rules[new["instruction_ids"][0]] += 1
                    if len(new["instruction_ids"]) > 1:
                        second_rules[new["instruction_ids"][1]] += 1
                    tails += bool(json.loads(new["extra"])["tail"])
                    written_extras.append(new["extra"])
                    data = json.dumps(new).encode()
                    checkable_written += 1
                    if len(examples.setdefault(name, [])) < 3:
                        examples[name].append({"source_id": sid, "gold": gold})
                else:
                    s[reason] += 1
            data += b"\n"
            sink.write(data)
            digest.update(data)
            size += len(data)
            written += 1
    validate_answer_rows(written_extras)

    in_sha = _sha256(pool_path)
    if (out_dir / POOL_FILE).stat().st_size != size:
        raise CheckableBuildError("pool.jsonl size does not match the bytes written")
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "stage": "if",
        "version": version,
        "built_at": built_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "description": (
            "The IF pool with its maths-prompt rows rebuilt as checkable IF questions (answer_rules reward) where the "
            "source's reference answer is one number, the question asks for that one number and the source's worked "
            "solution reaches it (NuminaMath-TIR: and NuminaMath-CoT boxes it too); every other row copied byte for "
            "byte; rows overlapping the maths pool dropped. "
            "ops/tools/side_tournament/build_checkable_if.py."
        ),
        "sources": source_info or {},
        "config": {
            "public_seed": PUBLIC_SEED,
            "overlap_words": OVERLAP_WORDS,
            "max_decimals": MAX_DECIMALS,
            "answer_only": air.CHECKABLE_IF_ANSWER_ONLY,
            "content": air.ANSWER_ROW_CONTENT,
            "gold_filters": {
                "reasons": list(GOLD_FILTER_REASONS),
                "comparer": "math-verify (validator/tasks/rewards/math_answer.py), printed floats to 1e-9 relative",
                "step_tolerance": str(STEP_TOLERANCE),
                "rule": "stem_reason, then solution_reason (build_checkable_if.py); a filtered row stays a plain IF row",
            },
            "numina_cot": (
                f"{NUMINA} only, after the other gold filters: the last box of every {NUMINA_COT_DATASET} solution of the "
                "same problem (base_id) must equal the gold (cot_agrees); no match is cot_unmatched, another answer "
                "cot_disagrees"
                if cot_path
                else "not applied (no --numina-cot)"
            ),
            "second_reference": (
                f"{GSM8K} only: expected_answer of nvidia/OpenMathInstruct-2 as {GSM8K_REF_DATASET} carries it"
                if reference_path
                else "not applied (no --gsm8k-ref)"
            ),
        },
        "counts": {
            "rows_read": rows_read,
            "candidates": dict(candidates),
            "per_source": {
                name: {
                    r: s.get(r, 0)
                    for r in (
                        "joined_by_id",
                        "joined_by_base_id",
                        "second_reference_agrees",
                        "no_second_reference",
                        "cot_matched",
                        "base_prompt_from_source",
                        "overlap_dropped",
                        "checkable",
                        *NOT_CHECKABLE_REASONS,
                    )
                }
                for name, s in stats.items()
            },
            "gold_filtered": {
                "total": sum(s[r] for s in stats.values() for r in GOLD_FILTER_REASONS),
                "per_reason": {r: sum(s[r] for s in stats.values()) for r in GOLD_FILTER_REASONS},
                "per_source": {name: sum(s[r] for r in GOLD_FILTER_REASONS) for name, s in stats.items()},
            },
            "overlap_dropped": sum(overlap.values()),
            "overlap": dict(sorted(overlap.items())),
            "rows_written": written,
            "checkable_rows_written": checkable_written,
        },
        "rules": {
            "primary": dict(primary_rules.most_common()),
            "second": dict(second_rules.most_common()),
            "tail_primary": tails,
            "with_second": sum(second_rules.values()),
        },
        "maths_pool": {
            "manifest_sha256": maths_manifest_sha256,
            "files": [os.path.basename(p) for p in maths_paths],
            "questions": index.questions,
        },
        "gold_hand_check": "to do before the pool is pinned: 100 golds per source checked by hand, wrong ones counted here",
        "examples": examples,
        "merged_from": {"pool_sha256": in_sha, "path": os.path.basename(pool_path)},
        "files": {POOL_FILE: {"sha256": digest.hexdigest(), "bytes": size, "rows": written}},
    }
    raw = (json.dumps(manifest, indent=2) + "\n").encode()
    (out_dir / MANIFEST_FILE).write_bytes(raw)
    return manifest, hashlib.sha256(raw).hexdigest()


def _judge(
    sid, bid, name, by_id, by_base, reference, base_text, seen_bases, s, cot=None
) -> tuple[str | None, str | None, dict | None]:
    """(reason it is not checkable or None, normalised gold, base prompt dict) of one candidate row; counts the join."""
    if bid in seen_bases:
        return "duplicate_base", None, None
    source = by_id.get(sid)
    if source is not None:
        if source.base != bid:
            return "text_mismatch", None, None
        s["joined_by_id"] += 1
    else:
        matches = by_base.get(bid, [])
        if not matches:
            return "unresolved", None, None
        if len(matches) > 1:
            return "ambiguous", None, None
        source = by_id[matches[0]]
        s["joined_by_base_id"] += 1
    if source.gold_raw is None:
        return "no_box", None, None
    gold = parse_gold(source.gold_raw)
    if gold is None:
        return "not_a_number", None, None
    if name == GSM8K and reference is not None:
        refs = reference.get(bid)
        if refs:
            parsed = [parse_gold(r) for r in refs]
            if any(p is None or not same_number(p, gold) for p in parsed):
                return "reference_disagrees", None, None
            s["second_reference_agrees"] += 1
        else:
            s["no_second_reference"] += 1
    text = base_text.get(bid)
    if text is None:
        text = source.user.strip()
        s["base_prompt_from_source"] += 1
        if base_id(text) != bid:
            return "no_base_prompt", None, None
    reason = stem_reason(text) or solution_reason(source.solution, text, gold, name)
    if reason is None and name == NUMINA and cot is not None:
        if cot.get(bid):
            s["cot_matched"] += 1
        reason = cot_reason(cot.get(bid), gold)
    if reason is not None:
        return reason, None, None
    return None, gold, {"base_id": bid, "source": "if_multi", "source_id": sid, "prompt": text}


def cot_files(path: str, revision: str | None) -> dict[str, str]:
    """name -> sha256 of the CoT source files (the parquet files of a directory, else the one file); at the pinned
    NUMINA_COT_REVISION they must be exactly NUMINA_COT_FILES."""
    names = sorted(n for n in os.listdir(path) if n.endswith(".parquet")) if os.path.isdir(path) else [path]
    files = {os.path.basename(n): _sha256(os.path.join(path, n) if os.path.isdir(path) else n) for n in names}
    if revision == NUMINA_COT_REVISION and files != NUMINA_COT_FILES:
        raise CheckableBuildError(f"{path}: the files are not {NUMINA_COT_DATASET}@{NUMINA_COT_REVISION} (NUMINA_COT_FILES)")
    return files


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pool", required=True, help="the IF pool.jsonl")
    parser.add_argument("--base-prompts", help="the IF build's base_prompts.jsonl (the paired base prompt texts)")
    parser.add_argument("--tulu", required=True, help="allenai/tulu-3-sft-mixture: a directory of its parquet files or a jsonl")
    parser.add_argument("--tulu-revision", help="the mixture's pinned revision (recorded)")
    parser.add_argument("--gsm8k-ref", help=f"{GSM8K_REF_DATASET}'s parquet (second reference of the GSM8K-style rows)")
    parser.add_argument("--gsm8k-ref-revision", help="its pinned revision (recorded)")
    parser.add_argument("--numina-cot", help=f"{NUMINA_COT_DATASET}: its parquet directory or a jsonl (second answer source)")
    parser.add_argument("--numina-cot-revision", help=f"its revision; {NUMINA_COT_REVISION} is checked against NUMINA_COT_FILES")
    parser.add_argument("--maths-pool", action="append", required=True, help="a maths pool file (jsonl with prompt); repeatable")
    parser.add_argument("--maths-manifest", help="the maths pool's manifest.json (its sha256 is recorded)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--version", required=True)
    args = parser.parse_args(argv)
    info = {
        "if_pool": {"path": args.pool},
        "tulu": {"dataset": TULU_DATASET, "revision": args.tulu_revision, "subsets": sorted(CHECKABLE_PREFIXES)},
        "base_prompts": {"path": args.base_prompts, "sha256": _sha256(args.base_prompts) if args.base_prompts else None},
    }
    if args.gsm8k_ref:
        info["second_reference"] = {"dataset": GSM8K_REF_DATASET, "revision": args.gsm8k_ref_revision}
    if args.numina_cot:
        info["numina_cot"] = {
            "dataset": NUMINA_COT_DATASET,
            "revision": args.numina_cot_revision,
            "files": cot_files(args.numina_cot, args.numina_cot_revision),
        }
    maths_sha = _sha256(args.maths_manifest) if args.maths_manifest else None
    manifest, sha = build(
        args.pool,
        args.out,
        args.tulu,
        args.maths_pool,
        args.base_prompts,
        args.gsm8k_ref,
        args.version,
        info,
        maths_sha,
        cot_path=args.numina_cot,
    )
    print(json.dumps({"counts": manifest["counts"], "files": manifest["files"], "manifest_sha256": sha}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

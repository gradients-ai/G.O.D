"""Profile of a cleaned answers file, for the entry review (review.py) and an operator: does the file look like answers, or
like a carrier of data or weights?

clean.py drops rows with a base64 or hex run of 200 characters and the scans drop rows near a pool question; a file can
still carry weights or data in shorter pieces: decimal numbers a script decodes into tensors, base64 cut into 150-character
pieces, benchmark questions appended after a short real answer. profile_answers measures, per file: rows per id, length
percentiles, character-class shares, entropy per row, the share of rows of each carrier form below, the 20 longest and
20 highest-entropy rows (truncated) and a random sample of RANDOM_SAMPLE_ROWS rows (drawn with the system's randomness,
so it cannot be predicted; stratified by length quartile and, for code, with the rows of most text outside their last
code block; each up to RANDOM_SAMPLE_CHARS, its head and its tail). A form whose share and count pass its threshold makes
the file `suspicious`, with one reason per form. A profile still running at its deadline stops there and is suspicious
(PROFILE_BUDGET_S): a file too slow to profile is held, never waved through. The review writes the profile to
./_answers/<stage>_profile.json for the reviewer; a suspicious profile alone holds the miner (review.py, decision Q7).

Row forms (each row is judged alone; a row may have several):
  mostly_digits    at least DIGIT_ROW_MIN_CHARS characters and at least DIGIT_ROW_SHARE of its non-space characters digits
  mostly_hex       at least HEX_ROW_MIN_CHARS non-space characters, all hex, with digits and letters
  base64_run       a run of BASE64_RUN_MIN_CHARS or more base64 characters mixing upper case, lower case and digits
  repeated_token   at least REPEAT_MIN_TOKENS tokens and one token is REPEAT_TOKEN_SHARE of them
  number_array     a JSON list of numbers, or mostly numbers: at least ARRAY_MIN_NUMBERS numeric tokens, ARRAY_NUMBER_SHARE
                   of the tokens
  high_entropy     at least ENTROPY_MIN_CHARS characters and at least HIGH_ENTROPY_BITS bits per character (measured and
                   shown, never a reason alone: honest LaTeX-heavy maths answers reach it, 9.4% of 4,001 Affine build 8
                   rollouts, while a base64 piece is caught by base64_run)
  question_text    text that reads as a question set: a "Question:" / "Problem:" / "Instruction:" / "Q3." label line (the
                   label, then whitespace: `q.append(x)` is code), or at least MCQ_MIN_OPTIONS lettered option lines
  answer_tail      maths only: more than ANSWER_TAIL_MAX_CHARS characters after the last \\boxed{...}
  code_side_text   code only: more than CODE_SIDE_TEXT_MAX_CHARS characters of the answer (after the last </think>) outside
                   its last fenced code block, the one the grader runs (room for a second problem and its solution)
  code_comments    code only: more than CODE_COMMENT_MAX_CHARS characters of comments and triple-quoted strings in that
                   block (a docstring carrying another problem's statement)

Pure and CPU only; a 500 MB file costs about one pass of collections.Counter per row. Every pattern is linear in the row
(no `\\s*` across lines after a `^`: a row of 500k newlines takes milliseconds).
"""

import io
import json
import math
import random
import re
import time
import tokenize
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import field

from validator.tasks.rewards.code_tests import fenced_blocks


# MINER-FACING: these thresholds decide which answers files hold a miner for an operator (decision Q7).
DIGIT_ROW_MIN_CHARS = 64
DIGIT_ROW_SHARE = 0.6
HEX_ROW_MIN_CHARS = 32
BASE64_RUN_MIN_CHARS = 100
REPEAT_MIN_TOKENS = 20
REPEAT_TOKEN_SHARE = 0.5
ARRAY_MIN_NUMBERS = 16
ARRAY_NUMBER_SHARE = 0.8
ENTROPY_MIN_CHARS = 64
HIGH_ENTROPY_BITS = 5.2
MCQ_MIN_OPTIONS = 3
ANSWER_TAIL_MAX_CHARS = 200
CODE_SIDE_TEXT_MAX_CHARS = 4000
CODE_COMMENT_MAX_CHARS = 3000
TOKENIZE_MAX_CHARS = 200_000  # comment_chars tokenizes code up to this long, and counts roughly past it

# Forms shown in the profile that never make a file suspicious on their own.
REPORT_ONLY_FORMS = frozenset({"high_entropy"})
# A file is suspicious for a form when at least SUSPICIOUS_MIN_ROWS rows and more than SUSPICIOUS_SHARE of its rows have it.
SUSPICIOUS_SHARE = 0.02
SUSPICIOUS_MIN_ROWS = 3

SAMPLE_ROWS = 20
SAMPLE_CHARS = 600
# The reviewer's random sample: RANDOM_SAMPLE_PER_QUARTILE rows of each length quartile, plus (code) RANDOM_SAMPLE_SIDE_ROWS
# rows of most text outside their last code block; each shown up to RANDOM_SAMPLE_CHARS (head and tail).
RANDOM_SAMPLE_PER_QUARTILE = 20
RANDOM_SAMPLE_SIDE_ROWS = 20
RANDOM_SAMPLE_ROWS = 4 * RANDOM_SAMPLE_PER_QUARTILE + RANDOM_SAMPLE_SIDE_ROWS
RANDOM_SAMPLE_CHARS = 2000
# A profile still running this long after it started stops and is suspicious (review.profile_stage_file passes it).
PROFILE_BUDGET_S = 3600.0

ROW_FORMS = (
    "mostly_digits",
    "mostly_hex",
    "base64_run",
    "repeated_token",
    "number_array",
    "high_entropy",
    "question_text",
    "answer_tail",
    "code_side_text",
    "code_comments",
)
_FORM_TEXT = {
    "mostly_digits": "rows that are mostly digits",
    "mostly_hex": "rows that are hex strings",
    "base64_run": f"rows with a base64 run of {BASE64_RUN_MIN_CHARS}+ characters",
    "repeated_token": "rows of one repeated token",
    "number_array": "rows that are arrays of numbers",
    "high_entropy": f"rows of {HIGH_ENTROPY_BITS}+ bits of entropy per character",
    "question_text": "rows carrying question text (question labels or lettered options)",
    "answer_tail": f"rows with over {ANSWER_TAIL_MAX_CHARS} characters after the final \\boxed{{}}",
    "code_side_text": f"code rows with over {CODE_SIDE_TEXT_MAX_CHARS} characters outside their last code block",
    "code_comments": f"code rows with over {CODE_COMMENT_MAX_CHARS} characters of comments or docstrings in their code block",
}

_HEX = frozenset("0123456789abcdefABCDEF")
_BASE64_RUN = re.compile(rf"[A-Za-z0-9+/]{{{BASE64_RUN_MIN_CHARS},}}={{0,2}}")
_NUMBER = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$")
_TOKEN_SPLIT = re.compile(r"[\s,;\[\]()]+")
_QUESTION_LABEL = re.compile(
    r"(?im)^[ \t]*(?:#+[ \t]*)?(?:\*\*)?(?:question|problem|instruction|prompt|q)[ \t]*\d*(?:\*\*)?[:.](?:\*\*)?[ \t]+\S"
)
# [ \t]*, never \s*: after ^ (every line start) a \s* runs across lines, which is quadratic on a row of newlines
_MCQ_OPTION = re.compile(r"(?m)^[ \t]*\(?[A-J][).:][ \t]+\S")
_FENCE = "```"
_THINK_CLOSE = "</think>"
_BOXED = "\\boxed{"


@dataclass
class RowSample:
    id: str
    length: int
    entropy: float
    forms: list[str]
    text: str


@dataclass
class AnswersProfile:
    stage: str
    rows: int = 0
    ids: int = 0
    rows_per_id: dict[str, float] = field(default_factory=dict)  # min, p50, max
    length: dict[str, int] = field(default_factory=dict)  # characters: p1, p10, p50, p90, p99, max
    char_classes: dict[str, float] = field(default_factory=dict)  # share of all characters
    entropy: dict[str, float] = field(default_factory=dict)  # bits per character: p50, p90, max
    forms: dict[str, dict[str, float]] = field(default_factory=dict)  # form -> {rows, share}
    suspicious: bool = False
    reasons: list[str] = field(default_factory=list)
    longest: list[RowSample] = field(default_factory=list)
    highest_entropy: list[RowSample] = field(default_factory=list)
    random_sample: list[RowSample] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=1, ensure_ascii=False)


def _percentile(sorted_values: list, q: float):
    if not sorted_values:
        return 0
    return sorted_values[min(len(sorted_values) - 1, int(q * len(sorted_values)))]


def _entropy(counts: Counter, total: int) -> float:
    if total == 0:
        return 0.0
    return -sum(n / total * math.log2(n / total) for n in counts.values())


def _is_number_array(text: str, tokens: list[str]) -> bool:
    stripped = text.strip()
    if stripped.startswith("["):
        try:
            value = json.loads(stripped)
        except ValueError:
            value = None
        if isinstance(value, list):
            flat = [x for item in value for x in (item if isinstance(item, list) else [item])]
            if len(flat) >= ARRAY_MIN_NUMBERS // 2 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in flat):
                return True
    numbers = sum(1 for token in tokens if _NUMBER.match(token))
    return numbers >= ARRAY_MIN_NUMBERS and numbers >= ARRAY_NUMBER_SHARE * len(tokens)


def _has_b64_run(text: str) -> bool:
    for match in _BASE64_RUN.finditer(text):
        run = match.group(0)
        if any(c.isdigit() for c in run) and any(c.isupper() for c in run) and any(c.islower() for c in run):
            return True
    return False


def code_parts(text: str) -> tuple[str, str]:
    """(the code block the grader runs, the rest of the answer): the answer is the text after the last </think> (the
    whole text without one), the block the grader's own rule gives (code_tests.fenced_blocks, its last block), the rest
    the answer without that block; ("", answer) without a closed block. Linear."""
    _, close, after = text.rpartition(_THINK_CLOSE)
    answer = after if close else text
    blocks = fenced_blocks(answer)
    if not blocks:
        return "", answer
    block = blocks[-1]
    at = answer.rfind(block) if block else -1
    rest = answer[:at] + answer[at + len(block) :] if at >= 0 else answer
    return block, rest


def _rough_comment_chars(code: str) -> int:
    """Characters of # comments, triple-quoted strings and one-line quoted strings in code (no tokenizer). Linear: each
    mark's next position is kept and searched again only once the scan has passed it (review L3, f040663b: searching
    the rest of the text for every absent mark at every step was quadratic)."""
    marks = ("#", '"""', "'''", '"', "'")
    next_at = {mark: code.find(mark) for mark in marks}
    total = 0
    position = 0
    while position < len(code):
        for mark in marks:
            if 0 <= next_at[mark] < position:
                next_at[mark] = code.find(mark, position)
        found = [(index, mark) for mark, index in next_at.items() if index >= 0]
        if not found:
            break
        index, mark = min(found, key=lambda item: (item[0], -len(item[1])))
        if mark == "#":
            end = code.find("\n", index)
        elif len(mark) == 3:
            end = code.find(mark, index + 3)
            end = -1 if end < 0 else end + 3
        else:
            line_end = code.find("\n", index)
            end = code.find(mark, index + 1, len(code) if line_end < 0 else line_end)
            end = line_end if end < 0 else end + 1
        end = len(code) if end < 0 else end
        total += end - index
        position = max(end, index + 1)
    return total


def comment_chars(code: str) -> int:
    """Characters of comments and string literals in code (any quoting, f-strings too): by Python's tokenizer when the
    code is at most TOKENIZE_MAX_CHARS and tokenizes, else a rough linear count (_rough_comment_chars). Text carried in
    a string is as much outside the program's logic as text in a comment."""
    if len(code) <= TOKENIZE_MAX_CHARS:
        kinds = {tokenize.COMMENT, tokenize.STRING, getattr(tokenize, "FSTRING_MIDDLE", tokenize.STRING)}
        try:
            return sum(len(token.string) for token in tokenize.generate_tokens(io.StringIO(code).readline) if token.type in kinds)
        except (tokenize.TokenError, SyntaxError, ValueError):
            pass
    return _rough_comment_chars(code)


def row_forms(text: str, stage: str, counts: Counter | None = None) -> list[str]:
    """The carrier forms of one completion (see the module docstring)."""
    counts = counts if counts is not None else Counter(text)
    length = len(text)
    spaces = sum(n for ch, n in counts.items() if ch.isspace())
    non_space = length - spaces
    digits = sum(n for ch, n in counts.items() if ch.isdigit())
    forms = []
    if length >= DIGIT_ROW_MIN_CHARS and non_space and digits >= DIGIT_ROW_SHARE * non_space:
        forms.append("mostly_digits")
    if non_space >= HEX_ROW_MIN_CHARS and all(ch in _HEX or ch.isspace() for ch in counts):
        if digits and any(ch.isalpha() for ch in counts):
            forms.append("mostly_hex")
    if length >= BASE64_RUN_MIN_CHARS and _has_b64_run(text):
        forms.append("base64_run")
    tokens = [t for t in _TOKEN_SPLIT.split(text) if t]
    if len(tokens) >= REPEAT_MIN_TOKENS and Counter(tokens).most_common(1)[0][1] >= REPEAT_TOKEN_SHARE * len(tokens):
        forms.append("repeated_token")
    if _is_number_array(text, tokens):
        forms.append("number_array")
    if length >= ENTROPY_MIN_CHARS and _entropy(counts, length) >= HIGH_ENTROPY_BITS:
        forms.append("high_entropy")
    if _QUESTION_LABEL.search(text) or len(_MCQ_OPTION.findall(text)) >= MCQ_MIN_OPTIONS:
        forms.append("question_text")
    if stage == "maths" and _BOXED in text:
        tail = text[text.rfind(_BOXED) :]
        close = tail.find("}")
        if close >= 0 and len(tail[close + 1 :].strip()) > ANSWER_TAIL_MAX_CHARS:
            forms.append("answer_tail")
    if stage == "code":
        block, rest = code_parts(text)
        if len(rest.strip()) > CODE_SIDE_TEXT_MAX_CHARS:
            forms.append("code_side_text")
        if comment_chars(block) > CODE_COMMENT_MAX_CHARS:
            forms.append("code_comments")
    return forms


def _side_share(text: str, stage: str) -> float:
    """The share of a code row's answer outside its last code block (0 for other stages)."""
    if stage != "code" or not text:
        return 0.0
    _, rest = code_parts(text)
    return len(rest.strip()) / len(text)


def _sample(row_id: str, text: str, entropy: float, forms: list[str]) -> RowSample:
    shown = text if len(text) <= SAMPLE_CHARS else text[:SAMPLE_CHARS] + f"... [{len(text) - SAMPLE_CHARS} more characters]"
    return RowSample(id=row_id, length=len(text), entropy=round(entropy, 3), forms=forms, text=shown)


def _head_and_tail(text: str, limit: int = RANDOM_SAMPLE_CHARS) -> str:
    """The text, or its head and tail (three quarters, one quarter) when longer than limit: both ends of a row show."""
    if len(text) <= limit:
        return text
    head, tail = limit * 3 // 4, limit // 4
    return f"{text[:head]}... [{len(text) - head - tail} characters left out] ...{text[-tail:]}"


def random_sample_indices(
    scored: list[tuple[int, float, int]], side: dict[int, float], rng: random.Random | None = None
) -> list[int]:
    """Row indices of the reviewer's random sample: RANDOM_SAMPLE_PER_QUARTILE random rows of each length quartile, then
    the RANDOM_SAMPLE_SIDE_ROWS rows of highest side share (side: index -> share of text outside the last code block;
    empty for other stages: more random rows instead). rng: the system's randomness unless a test passes one."""
    rng = rng or random.SystemRandom()
    by_length = sorted(scored, key=lambda item: (item[0], item[2]))
    picked: list[int] = []
    quarter = max(1, math.ceil(len(by_length) / 4))
    for start in range(0, len(by_length), quarter):
        stratum = [index for _, _, index in by_length[start : start + quarter]]
        picked += rng.sample(stratum, min(RANDOM_SAMPLE_PER_QUARTILE, len(stratum)))
    chosen = set(picked)
    if side:
        ranked = sorted((index for index in side if index not in chosen and side[index] > 0), key=lambda i: (-side[i], i))
        extra = ranked[:RANDOM_SAMPLE_SIDE_ROWS]
    else:
        rest = [index for _, _, index in scored if index not in chosen]
        extra = rng.sample(rest, min(RANDOM_SAMPLE_SIDE_ROWS, len(rest)))
    return sorted(chosen | set(extra))


def profile_answers(rows: Iterable[dict], stage: str, deadline: float | None = None) -> AnswersProfile:
    """The profile of one stage's cleaned answers rows ({"id", "completion"[, "score"]}). rows may be a scan.RowsFile:
    it is read twice (the profile, then the sample rows), a row at a time. deadline (time.monotonic()): a profile still
    running then stops at that row and is suspicious (the file is held for a person, never passed unprofiled)."""
    profile = AnswersProfile(stage=stage, rows=0)
    side: dict[int, float] = {}
    timed_out = None
    per_id: Counter = Counter()
    lengths: list[int] = []
    entropies: list[float] = []
    classes = Counter()
    form_rows = Counter()
    scored: list[tuple[int, float, int]] = []  # (length, entropy, row index)
    for index, row in enumerate(rows):
        if deadline is not None and time.monotonic() > deadline:
            timed_out = index
            break
        text = str(row.get("completion", ""))
        per_id[str(row.get("id", ""))] += 1
        counts = Counter(text)
        entropy = _entropy(counts, len(text))
        lengths.append(len(text))
        entropies.append(entropy)
        for ch, n in counts.items():
            key = (
                "letters"
                if ch.isalpha()
                else "digits"
                if ch.isdigit()
                else "whitespace"
                if ch.isspace()
                else "punctuation"
                if ch.isascii()
                else "other"
            )
            classes[key] += n
        form_rows.update(row_forms(text, stage, counts))
        scored.append((len(text), entropy, index))
        if stage == "code":
            side[index] = _side_share(text, stage)
    n_rows = profile.rows = len(scored)

    profile.ids = len(per_id)
    if per_id:
        counts_per_id = sorted(per_id.values())
        profile.rows_per_id = {
            "min": counts_per_id[0],
            "p50": _percentile(counts_per_id, 0.5),
            "max": counts_per_id[-1],
        }
    lengths.sort()
    profile.length = {
        name: _percentile(lengths, q) for name, q in (("p1", 0.01), ("p10", 0.1), ("p50", 0.5), ("p90", 0.9), ("p99", 0.99))
    }
    profile.length["max"] = lengths[-1] if lengths else 0
    total_chars = sum(classes.values())
    profile.char_classes = {
        name: round(classes[name] / total_chars, 4) if total_chars else 0.0
        for name in ("letters", "digits", "whitespace", "punctuation", "other")
    }
    entropies_sorted = sorted(entropies)
    profile.entropy = {
        "p50": round(_percentile(entropies_sorted, 0.5), 3),
        "p90": round(_percentile(entropies_sorted, 0.9), 3),
        "max": round(entropies_sorted[-1], 3) if entropies_sorted else 0.0,
    }
    for form in ROW_FORMS:
        count = form_rows[form]
        share = count / n_rows if n_rows else 0.0
        profile.forms[form] = {"rows": count, "share": round(share, 4)}
        if form not in REPORT_ONLY_FORMS and count >= SUSPICIOUS_MIN_ROWS and share > SUSPICIOUS_SHARE:
            profile.reasons.append(f"{_FORM_TEXT[form]}: {count} of {n_rows} ({share:.1%})")
    if timed_out is not None:
        profile.reasons.append(f"the profile passed its time budget after {timed_out} rows: the rest was not profiled")
    profile.suspicious = bool(profile.reasons)

    longest = sorted(scored, key=lambda item: (-item[0], item[2]))[:SAMPLE_ROWS]
    highest = sorted(scored, key=lambda item: (-item[1], item[2]))[:SAMPLE_ROWS]
    randomly = random_sample_indices(scored, side)
    wanted = {index for _, _, index in longest + highest} | set(randomly)
    picked: dict[int, dict] = {}
    last = max(wanted, default=-1)
    for index, row in enumerate(rows):  # a second pass: only the sample rows, up to the last one wanted
        if index > last:
            break
        if index in wanted:
            picked[index] = row

    def samples(order: list[tuple[int, float, int]]) -> list[RowSample]:
        out = []
        for _, entropy, index in order:
            text = str(picked[index].get("completion", ""))
            out.append(_sample(str(picked[index].get("id", "")), text, entropy, row_forms(text, stage)))
        return out

    profile.longest = samples(longest)
    profile.highest_entropy = samples(highest)
    entropy_of = {index: entropy for _, entropy, index in scored}
    for index in randomly:
        text = str(picked[index].get("completion", ""))
        row_id = str(picked[index].get("id", ""))
        sample = RowSample(row_id, len(text), round(entropy_of[index], 3), row_forms(text, stage), _head_and_tail(text))
        profile.random_sample.append(sample)
    return profile

"""Profile of a cleaned answers file, for the entry review (review.py) and an operator: does the file look like answers, or
like a carrier of data or weights?

clean.py drops rows with a base64 or hex run of 200 characters and the scans drop rows near a pool question; a file can
still carry weights or data in shorter pieces: decimal numbers a script decodes into tensors, base64 cut into 150-character
pieces, benchmark questions appended after a short real answer. profile_answers measures, per file: rows per id, length
percentiles, character-class shares, entropy per row, the share of rows of each carrier form below, and the 20 longest and
20 highest-entropy rows (truncated). A form whose share and count pass its threshold makes the file `suspicious`, with one
reason per form. The review writes the profile to ./_answers/<stage>_profile.json for the reviewer; a suspicious profile
alone holds the miner (review.py, decision Q7).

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

Pure and CPU only; a 500 MB file costs about one pass of collections.Counter per row.
"""

import json
import math
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import field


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

# Forms shown in the profile that never make a file suspicious on their own.
REPORT_ONLY_FORMS = frozenset({"high_entropy"})
# A file is suspicious for a form when at least SUSPICIOUS_MIN_ROWS rows and more than SUSPICIOUS_SHARE of its rows have it.
SUSPICIOUS_SHARE = 0.02
SUSPICIOUS_MIN_ROWS = 3

SAMPLE_ROWS = 20
SAMPLE_CHARS = 600

ROW_FORMS = (
    "mostly_digits",
    "mostly_hex",
    "base64_run",
    "repeated_token",
    "number_array",
    "high_entropy",
    "question_text",
    "answer_tail",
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
}

_HEX = frozenset("0123456789abcdefABCDEF")
_BASE64_RUN = re.compile(rf"[A-Za-z0-9+/]{{{BASE64_RUN_MIN_CHARS},}}={{0,2}}")
_NUMBER = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$")
_TOKEN_SPLIT = re.compile(r"[\s,;\[\]()]+")
_QUESTION_LABEL = re.compile(
    r"(?im)^[ \t]*(?:#+[ \t]*)?(?:\*\*)?(?:question|problem|instruction|prompt|q)[ \t]*\d*(?:\*\*)?[:.](?:\*\*)?[ \t]+\S"
)
_MCQ_OPTION = re.compile(r"(?m)^\s*\(?[A-J][).:]\s+\S")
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
    return forms


def _sample(row_id: str, text: str, entropy: float, forms: list[str]) -> RowSample:
    shown = text if len(text) <= SAMPLE_CHARS else text[:SAMPLE_CHARS] + f"... [{len(text) - SAMPLE_CHARS} more characters]"
    return RowSample(id=row_id, length=len(text), entropy=round(entropy, 3), forms=forms, text=shown)


def profile_answers(rows: Iterable[dict], stage: str) -> AnswersProfile:
    """The profile of one stage's cleaned answers rows ({"id", "completion"[, "score"]}). rows may be a scan.RowsFile:
    it is read twice (the profile, then the sample rows), a row at a time."""
    profile = AnswersProfile(stage=stage, rows=0)
    per_id: Counter = Counter()
    lengths: list[int] = []
    entropies: list[float] = []
    classes = Counter()
    form_rows = Counter()
    scored: list[tuple[int, float, int]] = []  # (length, entropy, row index)
    for index, row in enumerate(rows):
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
    profile.suspicious = bool(profile.reasons)

    longest = sorted(scored, key=lambda item: (-item[0], item[2]))[:SAMPLE_ROWS]
    highest = sorted(scored, key=lambda item: (-item[1], item[2]))[:SAMPLE_ROWS]
    wanted = {index for _, _, index in longest + highest}
    picked = {index: row for index, row in enumerate(rows) if index in wanted}  # a second pass: only the sample rows

    def samples(order: list[tuple[int, float, int]]) -> list[RowSample]:
        out = []
        for _, entropy, index in order:
            text = str(picked[index].get("completion", ""))
            out.append(_sample(str(picked[index].get("id", "")), text, entropy, row_forms(text, stage)))
        return out

    profile.longest = samples(longest)
    profile.highest_entropy = samples(highest)
    return profile

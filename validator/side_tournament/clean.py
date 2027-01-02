"""Parsing, cleaning and filtering of a miner's answers file and of the train rows the script gets."""

import functools
import json
import re
import sys
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass


# MINER-FACING: at most this much answers data per stage, the stage's files together (WanderingWeights, 2027-01-01).
MAX_ANSWERS_BYTES = 1024 * 1024 * 1024
# MINER-FACING: at most this many rows per stage, the stage's files together (so also per file). About 2 rows per IF
# question, 7 per maths and 10 per code question of the sets. It bounds what one stage file can cost: the clean, the
# scan, and the copy check's memory (one 1 KiB signature per row and
# entrant). Over it, the stage is rejected with a reason and played without answers.
MAX_ANSWERS_ROWS = 100_000
# MINER-FACING: at most this many characters of JSON text per answers row (the row object as written in the file, its
# completion included). A longer row rejects its stage's files, read no further: the stage is played without answers.
# It bounds what one row can cost every step that reads it whole (the parser, the clean, the scan's word lists and
# decoders, the copy check's signature). A completion of 32,768 tokens is about 150,000 characters.
MAX_ANSWERS_ROW_CHARS = 1_000_000
# The stored files the validator writes (revealed, cleaned) can carry a row a little longer than the miner's (JSON
# re-encoding): their readers allow this much more.
STORED_ROW_SLACK_CHARS = 4096
BASE64_BLOB_MIN_CHARS = 200
HEX_BLOB_MIN_CHARS = 200

_BASE64_BLOB = re.compile(rf"[A-Za-z0-9+/=]{{{BASE64_BLOB_MIN_CHARS},}}")
_HEX_BLOB = re.compile(rf"[0-9a-fA-F]{{{HEX_BLOB_MIN_CHARS},}}")
# A blob cut into pieces: runs of at least BASE64_PIECE_MIN_CHARS base64 characters separated only by what joins string
# pieces in code or JSON (quotes, whitespace, +, commas, backslashes), BASE64_BLOB_MIN_CHARS together, with upper and
# lower case letters and digits (as any long base64 text has; prose, numbers and identifiers do not come in such runs).
# Measured on 1,000 honest reference solutions of the code set (W1-b case 6): no drop.
# MINER-FACING: answers rows of every stage with such a split blob are dropped.
BASE64_PIECE_MIN_CHARS = 16
_BASE64_PIECES = re.compile(
    rf"[A-Za-z0-9+/]{{{BASE64_PIECE_MIN_CHARS},}}=*(?:[\s\"'+,\\]+[A-Za-z0-9+/]{{{BASE64_PIECE_MIN_CHARS},}}=*)+"
)
_BASE64_PIECE = re.compile(rf"[A-Za-z0-9+/]{{{BASE64_PIECE_MIN_CHARS},}}=*")
_ZERO_WIDTH = {"​", "‌", "‍", "‎", "‏", "⁠", "⁡", "⁢", "⁣", "⁤", "﻿", "­"}
_KEEP = {"\n", "\t"}
# MINER-FACING: a row's optional own score (stages.ANSWER_ROW_SCORE_KEY): kept as sent when it is a finite number with
# an absolute value of at most MAX_SCORE_ABS, written in at most MAX_SCORE_JSON_CHARS characters of JSON text (so the
# field cannot carry data); anything else makes the row a bad row.
SCORE_KEY = "score"
MAX_SCORE_ABS = 1e9
MAX_SCORE_JSON_CHARS = 32


class AnswersFormatError(ValueError):
    """The answers file is too large or not a JSON list of {"id", "completion"} objects."""


class AnswersTooSlow(AnswersFormatError):
    """Cleaning or scanning the file took longer than its time budget: the file is rejected, not retried."""


def too_many_rows_reason(max_rows: int = MAX_ANSWERS_ROWS) -> str:
    return f"holds more than {max_rows} rows, over the cap of {max_rows} rows per stage"


def row_too_long_reason(max_row_chars: int = MAX_ANSWERS_ROW_CHARS) -> str:
    return f"has a row over the cap of {max_row_chars} characters of JSON text per row"


@dataclass
class CleanReport:
    rows_submitted: int = 0
    dropped_invalid_schema: int = 0
    dropped_unknown_id: int = 0
    dropped_pool: int = 0
    dropped_blob: int = 0
    cleaned: int = 0


def parse_answers(raw_bytes: bytes, max_bytes: int = MAX_ANSWERS_BYTES) -> list:
    """Enforce the byte cap and that the file is a JSON list. Row schema is checked per row by clean_answers."""
    if len(raw_bytes) > max_bytes:
        raise AnswersFormatError(f"answers file is {len(raw_bytes)} bytes, over the cap of {max_bytes}")
    try:
        data = answers_decoder().decode(raw_bytes.decode(json.detect_encoding(raw_bytes), "surrogatepass"))
    except (ValueError, RecursionError) as e:
        raise AnswersFormatError(f"answers file is not valid JSON: {e}") from e
    if not isinstance(data, list):
        raise AnswersFormatError("answers file must be a JSON list")
    return data


def _is_hidden(ch: str) -> bool:
    return ch not in _KEEP and (ch in _ZERO_WIDTH or unicodedata.category(ch) in ("Cc", "Cf"))


@functools.cache
def _hidden_pattern() -> re.Pattern:
    """Every hidden code point as one character class (built once: a regex pass is many times faster than a per-character
    loop on a 1 GiB file)."""
    ranges: list[list[int]] = []
    for code in range(sys.maxunicode + 1):
        if _is_hidden(chr(code)):
            if ranges and ranges[-1][1] == code - 1:
                ranges[-1][1] = code
            else:
                ranges.append([code, code])
    parts = (re.escape(chr(a)) if a == b else f"{re.escape(chr(a))}-{re.escape(chr(b))}" for a, b in ranges)
    return re.compile("[" + "".join(parts) + "]+")


def strip_hidden_chars(text: str) -> str:
    """Remove zero-width and control characters, keeping newline and tab."""
    return _hidden_pattern().sub("", text)


def _split_blob(text: str) -> bool:
    for match in _BASE64_PIECES.finditer(text):
        joined = "".join(_BASE64_PIECE.findall(match.group(0)))
        if (
            len(joined) >= BASE64_BLOB_MIN_CHARS
            and re.search(r"[A-Z]", joined)
            and re.search(r"[a-z]", joined)
            and re.search(r"[0-9]", joined)
        ):
            return True
    return False


def has_blob(text: str) -> bool:
    return bool(_BASE64_BLOB.search(text) or _HEX_BLOB.search(text) or _split_blob(text))


def _number_or_null(parse: Callable[[str], int | float]) -> Callable[[str], int | float | None]:
    def hook(text: str) -> int | float | None:
        if len(text) > MAX_SCORE_JSON_CHARS:
            return None
        value = parse(text)
        return value if abs(value) <= MAX_SCORE_ABS else None  # False for NaN and infinities

    return hook


def answers_decoder() -> json.JSONDecoder:
    """The JSON decoder of answers files: a number whose JSON text is over MAX_SCORE_JSON_CHARS characters, whose absolute
    value is over MAX_SCORE_ABS, or that is NaN or Infinity reads as null, so a "score" can carry no data (the row is then
    a bad row) and a long integer is never parsed."""
    return json.JSONDecoder(parse_int=_number_or_null(int), parse_float=_number_or_null(float), parse_constant=lambda _text: None)


def valid_score(value) -> bool:
    """A row's optional "score" is the miner's own, for any purpose: a finite JSON number (int or float, not a bool) whose
    absolute value is at most MAX_SCORE_ABS (answers_decoder also bounds its JSON text to MAX_SCORE_JSON_CHARS)."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and abs(value) <= MAX_SCORE_ABS  # False for NaN and infinities; an int too large for a float compares exactly
    )


def clean_answers(answers: list, known_ids: set[str], pool_ids: set[str]) -> tuple[list[dict], CleanReport]:
    """Keeps every row, several per id allowed; drops rows with bad schema (a "score" that is not valid_score included),
    unknown ids (not in the stage's questions file, known_ids), pool ids (drawn this week) and blobs. A kept row is
    {"id", "completion"} plus the miner's "score" unchanged when it gave one (stages.ANSWER_ROW_SCORE_KEY); nothing is
    graded."""
    report = CleanReport(rows_submitted=len(answers))
    cleaned: list[dict] = []
    for row in answers:
        if not (isinstance(row, dict) and isinstance(row.get("id"), str) and isinstance(row.get("completion"), str)):
            report.dropped_invalid_schema += 1
            continue
        has_score = SCORE_KEY in row
        if has_score and not valid_score(row[SCORE_KEY]):
            report.dropped_invalid_schema += 1
            continue
        question_id = row["id"]
        if question_id in pool_ids:
            report.dropped_pool += 1
            continue
        if question_id not in known_ids:
            report.dropped_unknown_id += 1
            continue
        completion = strip_hidden_chars(row["completion"])
        if has_blob(completion):
            report.dropped_blob += 1
            continue
        kept = {"id": question_id, "completion": completion}
        if has_score:
            kept[SCORE_KEY] = row[SCORE_KEY]
        cleaned.append(kept)
    report.cleaned = len(cleaned)
    return cleaned, report


def filter_train_rows(rows: list[dict], pool_ids: set[str]) -> list[dict]:
    """Drop the drawn pool ids from train rows (rows carry extra.task_id and the gold extra.answer)."""
    return [row for row in rows if str((row.get("extra") or {}).get("task_id")) not in pool_ids]

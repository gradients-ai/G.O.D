"""Clean and grade one stage answers file outside the tournament runner: a `python -m` worker (wave 3 wires it in).

    python -m validator.side_tournament.prep_worker --raw RAW --stage STAGE --train-ids TRAIN --pool-ids POOL \\
        --extras EXTRAS [--out OUT]

RAW is the miner's revealed answers file (a JSON list of {"id", "completion"}, at most clean.MAX_ANSWERS_BYTES, each row at
most clean.MAX_ANSWERS_ROW_CHARS characters of JSON text). TRAIN and
POOL hold one question id per line: the stage's train ids and its drawn pool ids. EXTRAS is JSON Lines, one
{"id": question id, "extra": pool.Candidate.grading_extra()} per question (the driver's run.question_extras). OUT
(default RAW + ".cleaned.json") gets the cleaned rows as a JSON list, each with its "score" when graded: the file
reveal.upload_stage_answers stores. stdout gets one JSON object: {"cleaned_path", "clean": clean.CleanReport,
"grade": grade.GradeReport with mean_score}. On failure stdout gets {"error": kind, "message"} and the exit code says
what the caller does: 2 the file is not a valid answers file (reject it), 3 the grader cannot run now
(grade.GraderUnavailable: retry), 1 anything else (retry).

The file is streamed, never held whole: rows are parsed one by one (iter_json_list), cleaned with clean.clean_answers in
pieces of PIECE_ROWS and spooled to a JSON Lines file beside OUT; only the extras of the kept rows' question ids are
then read; the spool is graded (one grade.grading session: one grading child, or the code grader) a piece at a time in
turn over the rows' ids (every id's first row, then every id's second, ...; the code stage's grading time then reaches
every question), and written out in the file's order with the scores. Memory is a piece of rows, the kept ids' extras,
and an offset and a score per row.
"""

import argparse
import json
import os
import sys
import time
from collections.abc import Iterator
from collections.abc import Mapping
from dataclasses import asdict
from dataclasses import dataclass

from validator.side_tournament import clean
from validator.side_tournament import grade
from validator.side_tournament import stages


PIECE_ROWS = 2048  # rows cleaned, graded and written per piece (a code piece is two code grader jobs)
READ_BYTES = 1 << 20

EXIT_FORMAT = 2
EXIT_GRADER_UNAVAILABLE = 3
EXIT_FAILED = 1


@dataclass
class PrepReports:
    clean: clean.CleanReport
    grade: grade.GradeReport

    def as_dict(self) -> dict:
        return {"clean": asdict(self.clean), "grade": {**asdict(self.grade), "mean_score": self.grade.mean_score}}


def iter_json_list(
    path: str,
    read_bytes: int = READ_BYTES,
    max_bytes: int = clean.MAX_ANSWERS_BYTES,
    max_item_chars: int = clean.MAX_ANSWERS_ROW_CHARS,
) -> Iterator[object]:
    """The items of the JSON list in path, one at a time, reading read_bytes at a time (an item longer than that is read
    in as many reads as it needs). clean.AnswersFormatError when the file is over max_bytes, not UTF-8, or not a JSON
    list, as clean.parse_answers would say, or when an item's JSON text is over max_item_chars: that is found while the
    item is still being read (at most about max_item_chars + read_bytes characters are held), before it is parsed into
    objects, so no caller ever sees an item over the cap."""
    size = os.path.getsize(path)
    if size > max_bytes:
        raise clean.AnswersFormatError(f"answers file is {size} bytes, over the cap of {max_bytes}")
    decoder = json.JSONDecoder()
    with open(path, encoding="utf-8") as handle:
        buffer, position, eof = "", 0, False

        def more(minimum: int) -> bool:
            nonlocal buffer, position, eof
            if eof:
                return False
            try:
                data = handle.read(max(read_bytes, minimum))
            except UnicodeDecodeError as e:
                raise clean.AnswersFormatError(f"answers file is not valid UTF-8: {e}") from e
            if not data:
                eof = True
                return False
            buffer, position = buffer[position:] + data, 0
            return True

        def skip_space() -> str | None:
            """The next non-space character (not consumed), or None at the end of the file."""
            nonlocal position
            while True:
                while position < len(buffer) and buffer[position] in " \t\n\r":
                    position += 1
                if position < len(buffer):
                    return buffer[position]
                if not more(0):
                    return None

        if skip_space() != "[":
            raise clean.AnswersFormatError("answers file must be a JSON list")
        position += 1
        first = True
        while True:
            char = skip_space()
            if char is None:
                raise clean.AnswersFormatError("answers file is not valid JSON: the list is not closed")
            if char == "]":
                position += 1
                if skip_space() is not None:
                    raise clean.AnswersFormatError("answers file is not valid JSON: extra data after the list")
                return
            if not first:
                if char != ",":
                    raise clean.AnswersFormatError(f"answers file is not valid JSON: expected ',' at {char!r}")
                position += 1
                if skip_space() is None:
                    raise clean.AnswersFormatError("answers file is not valid JSON: the list is not closed")
            first = False
            while True:
                try:
                    item, end = decoder.raw_decode(buffer, position)
                except RecursionError as e:
                    raise clean.AnswersFormatError(f"answers file is not valid JSON: {e}") from e
                except json.JSONDecodeError as e:
                    if len(buffer) - position > max_item_chars:
                        # Complete items would have parsed: this one is over the cap (or broken past it). Read no further.
                        raise clean.AnswersFormatError(
                            f"answers file {clean.row_too_long_reason(max_item_chars)} (or a row that is not valid JSON)"
                        ) from e
                    # Perhaps the item runs past the buffer: read on (at least as much again) and retry.
                    if more(len(buffer) - position):
                        continue
                    raise clean.AnswersFormatError(f"answers file is not valid JSON: {e}") from e
                except ValueError as e:  # parsed, but not a value we take (an integer of over 4,300 digits)
                    raise clean.AnswersFormatError(f"answers file has a value that cannot be read: {e}") from e
                if end == len(buffer) and not eof:
                    # A number at the end of the buffer may go on in the next read ("12" of "123"): read on first.
                    if more(len(buffer) - position):
                        continue
                break
            if end - position > max_item_chars:
                raise clean.AnswersFormatError(f"answers file {clean.row_too_long_reason(max_item_chars)}")
            position = end
            yield item


def _read_ids(path: str) -> set[str]:
    with open(path, encoding="utf-8") as handle:
        return {line.strip() for line in handle if line.strip()}


def _read_extras(path: str, wanted: set[str]) -> dict[str, object]:
    """The extras of the wanted question ids, from a JSON Lines file of {"id", "extra"}; the others are not kept."""
    extras: dict[str, object] = {}
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict) or "id" not in record:
                raise ValueError(f"extras line {number} is not an object with an id")
            if str(record["id"]) in wanted:
                extras[str(record["id"])] = record.get("extra")
    return extras


def _pieces(items: Iterator, size: int) -> Iterator[list]:
    piece = []
    for item in items:
        piece.append(item)
        if len(piece) >= size:
            yield piece
            piece = []
    if piece:
        yield piece


def _add(total: clean.CleanReport, part: clean.CleanReport) -> None:
    for name, value in asdict(part).items():
        setattr(total, name, getattr(total, name) + value)


def _check_deadline(deadline: float | None, step: str) -> None:
    if deadline is not None and time.monotonic() > deadline:
        raise clean.AnswersTooSlow(f"{step} passed the file's time budget")


def clean_and_grade(
    raw_path: str,
    train_ids: set[str],
    pool_ids: set[str],
    stage: stages.Stage | str,
    extras_path: "str | Mapping[str, object]",
    out_path: str | None = None,
    grader: grade.Grader | None = None,
    piece_rows: int = PIECE_ROWS,
    max_rows: int = clean.MAX_ANSWERS_ROWS,
    deadline: float | None = None,
) -> tuple[str, PrepReports]:
    """Clean raw_path against the stage's train and pool ids, grade every kept row (grade.grading: grade, don't drop) and
    write the cleaned file; (its path, the clean and grade reports). Raises clean.AnswersFormatError for a file that is
    not an answers file, grade.GraderUnavailable / GraderFailed when grading cannot finish; out_path is then not
    written. grader is grade_rows' test hook. extras_path may also be the extras themselves (question id -> extra), as the
    driver holds them. A file of more than max_rows rows is an AnswersFormatError (read no further); one still being
    cleaned or graded at deadline (time.monotonic()) is clean.AnswersTooSlow: both reject the file."""
    stage = stages.as_stage(stage)
    out_path = out_path or f"{raw_path}.cleaned.json"
    spool_path = f"{out_path}.spool.jsonl"
    partial_path = f"{out_path}.partial"
    clean_report = clean.CleanReport()
    kept_ids: set[str] = set()
    # (rank of the row among its id's rows, row index, spool offset): the rows are graded round-robin over their ids
    # (every id's first row, then every id's second, ...), so a file's grading time (the code stage's budget) reaches
    # every question before any question's hundredth row, whatever order the file has.
    order: list[tuple[int, int, int]] = []
    ranks: dict[str, int] = {}
    try:
        with open(spool_path, "wb") as spool:
            for piece in _pieces(iter_json_list(raw_path), piece_rows):
                if clean_report.rows_submitted + len(piece) > max_rows:
                    raise clean.AnswersFormatError(f"the answers file {clean.too_many_rows_reason(max_rows)}")
                _check_deadline(deadline, "cleaning")
                cleaned, part = clean.clean_answers(piece, train_ids, pool_ids)
                _add(clean_report, part)
                for row in cleaned:
                    kept_ids.add(row["id"])
                    rank = ranks[str(row["id"])] = ranks.get(str(row["id"]), -1) + 1
                    order.append((rank, len(order), spool.tell()))
                    spool.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
        order.sort()
        extras = extras_path if isinstance(extras_path, Mapping) else _read_extras(extras_path, kept_ids)
        scores: dict[int, float] = {}
        # Code rows have the file's grading time (grade.CODE_FILE_GRADE_BUDGET_S) instead of the wall-clock deadline:
        # time spent waiting for the grader slot behind other files is not this file's.
        wall_clock = stages.as_stage(stage) not in grade.SANDBOXED_STAGES or grader is not None
        with grade.grading(stage, grader, deadline=deadline if wall_clock else None) as session:
            with open(spool_path, "rb") as spool:
                for piece in _pieces(iter(order), piece_rows):
                    if wall_clock:
                        _check_deadline(deadline, "grading")
                    rows = []
                    for _, _, offset in piece:
                        spool.seek(offset)
                        rows.append(json.loads(spool.readline()))
                    try:
                        session.grade(rows, extras)
                    except grade.GradingTimedOut as e:
                        raise clean.AnswersTooSlow(str(e)) from e
                    for (_, index, _), row in zip(piece, rows, strict=True):
                        if grade.SCORE_KEY in row:
                            scores[index] = row[grade.SCORE_KEY]
        with open(spool_path, "rb") as spool, open(partial_path, "w", encoding="utf-8") as out:
            out.write("[")
            for index, line in enumerate(spool):
                row = json.loads(line)
                if index in scores:
                    row[grade.SCORE_KEY] = scores[index]
                out.write(("" if index == 0 else ", ") + json.dumps(row, ensure_ascii=False))
            out.write("]")
        os.replace(partial_path, out_path)
    finally:
        for path in (spool_path, partial_path):
            if os.path.exists(path):
                os.remove(path)
    return out_path, PrepReports(clean=clean_report, grade=session.report)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Clean and grade one side tournament stage answers file.")
    parser.add_argument("--raw", required=True, help="the revealed answers file (JSON list)")
    parser.add_argument("--stage", required=True, choices=[stage.value for stage in stages.Stage])
    parser.add_argument("--train-ids", required=True, help="the stage's train question ids, one per line")
    parser.add_argument("--pool-ids", required=True, help="the stage's pool question ids, one per line")
    parser.add_argument("--extras", required=True, help='JSON Lines of {"id", "extra"}: each question\'s grading data')
    parser.add_argument("--out", default=None, help="the cleaned file (default RAW.cleaned.json)")
    args = parser.parse_args(argv)
    try:
        out_path, reports = clean_and_grade(
            args.raw, _read_ids(args.train_ids), _read_ids(args.pool_ids), args.stage, args.extras, args.out
        )
    except clean.AnswersFormatError as e:
        print(json.dumps({"error": "format", "message": str(e)}))
        return EXIT_FORMAT
    except grade.GraderUnavailable as e:
        print(json.dumps({"error": "grader_unavailable", "message": str(e)}))
        return EXIT_GRADER_UNAVAILABLE
    except Exception as e:  # noqa: BLE001 - reported to the caller, which retries
        print(json.dumps({"error": "failed", "message": f"{type(e).__name__}: {e}"}))
        return EXIT_FAILED
    print(json.dumps({"cleaned_path": out_path, **reports.as_dict()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())

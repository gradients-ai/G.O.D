"""Clean one stage answers file outside the tournament runner: a `python -m` worker.

    python -m validator.side_tournament.prep_worker --raw RAW --known-ids KNOWN --pool-ids POOL [--out OUT]

RAW is the miner's revealed answers file (a JSON list of {"id", "completion"[, "score"]}, at most clean.MAX_ANSWERS_BYTES,
each row at most clean.MAX_ANSWERS_ROW_CHARS characters of JSON text). KNOWN and POOL hold one question id per line: the
ids of the stage's questions file and its drawn pool ids. OUT (default RAW + ".cleaned.json") gets the cleaned rows as a
JSON list, in the file's order, each with the miner's own "score" when it gave one (clean.clean_answers; never computed or
changed here): the file reveal.upload_stage_answers stores. stdout gets one JSON object: {"cleaned_path", "clean":
clean.CleanReport}. On failure stdout gets {"error": kind, "message"} and the exit code says what the caller does: 2 the
file is not a valid answers file (reject it), 1 anything else (retry).

The file is streamed, never held whole: rows are parsed one by one (iter_json_list), cleaned with clean.clean_answers in
pieces of PIECE_ROWS and written out as they come. Memory is a piece of rows.
"""

import argparse
import json
import os
import sys
import time
from collections.abc import Iterator
from dataclasses import asdict
from dataclasses import dataclass

from validator.side_tournament import clean


PIECE_ROWS = 2048  # rows cleaned and written per piece
READ_BYTES = 1 << 20

EXIT_FORMAT = 2
EXIT_FAILED = 1


@dataclass
class PrepReports:
    clean: clean.CleanReport

    def as_dict(self) -> dict:
        return {"clean": asdict(self.clean)}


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
    decoder = clean.answers_decoder()  # a number that is not a bounded score reads as null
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
                except ValueError as e:  # parsed, but not a value we take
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


def clean_file(
    raw_path: str,
    known_ids: set[str],
    pool_ids: set[str],
    out_path: str | None = None,
    piece_rows: int = PIECE_ROWS,
    max_rows: int = clean.MAX_ANSWERS_ROWS,
    deadline: float | None = None,
) -> tuple[str, PrepReports]:
    """Clean raw_path against the stage's known and pool ids and write the cleaned file, in the file's order; (its path,
    the clean report). Raises clean.AnswersFormatError for a file that is not an answers file; out_path is then not
    written. A file of more than max_rows rows is an AnswersFormatError (read no further); one still being cleaned at
    deadline (time.monotonic()) is clean.AnswersTooSlow: both reject the file."""
    out_path = out_path or f"{raw_path}.cleaned.json"
    partial_path = f"{out_path}.partial"
    clean_report = clean.CleanReport()
    try:
        with open(partial_path, "w", encoding="utf-8") as out:
            out.write("[")
            first = True
            for piece in _pieces(iter_json_list(raw_path), piece_rows):
                if clean_report.rows_submitted + len(piece) > max_rows:
                    raise clean.AnswersFormatError(f"the answers file {clean.too_many_rows_reason(max_rows)}")
                _check_deadline(deadline, "cleaning")
                cleaned, part = clean.clean_answers(piece, known_ids, pool_ids)
                for row in cleaned:
                    out.write(("" if first else ", ") + json.dumps(row, ensure_ascii=False))
                    first = False
                _add(clean_report, part)
            out.write("]")
        os.replace(partial_path, out_path)
    finally:
        if os.path.exists(partial_path):
            os.remove(partial_path)
    return out_path, PrepReports(clean=clean_report)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Clean one side tournament stage answers file.")
    parser.add_argument("--raw", required=True, help="the revealed answers file (JSON list)")
    parser.add_argument("--known-ids", required=True, help="the ids of the stage's questions file, one per line")
    parser.add_argument("--pool-ids", required=True, help="the stage's pool question ids, one per line")
    parser.add_argument("--out", default=None, help="the cleaned file (default RAW.cleaned.json)")
    args = parser.parse_args(argv)
    try:
        out_path, reports = clean_file(args.raw, _read_ids(args.known_ids), _read_ids(args.pool_ids), args.out)
    except clean.AnswersFormatError as e:
        print(json.dumps({"error": "format", "message": str(e)}))
        return EXIT_FORMAT
    except Exception as e:  # noqa: BLE001 - reported to the caller, which retries
        print(json.dumps({"error": "failed", "message": f"{type(e).__name__}: {e}"}))
        return EXIT_FAILED
    print(json.dumps({"cleaned_path": out_path, **reports.as_dict()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())

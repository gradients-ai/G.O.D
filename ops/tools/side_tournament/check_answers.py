"""Miner CLI: check an answers JSON file and print the sha256 to put in your config (MINER_ANSWERS_SHA256).

python -m ops.tools.side_tournament.check_answers answers.json
"""

import argparse
import hashlib
import sys

from validator.side_tournament.clean import MAX_ANSWERS_BYTES
from validator.side_tournament.clean import AnswersFormatError
from validator.side_tournament.clean import parse_answers


def check_answers_bytes(raw: bytes) -> tuple[int, list[str]]:
    """Returns (row count, problems). Raises AnswersFormatError when the file is unusable as a whole."""
    answers = parse_answers(raw)
    problems: list[str] = []
    seen: set[str] = set()
    for index, row in enumerate(answers):
        if not (isinstance(row, dict) and isinstance(row.get("id"), str) and isinstance(row.get("completion"), str)):
            problems.append(f"row {index}: must be an object with string fields 'id' and 'completion'")
            continue
        if row["id"] in seen:
            problems.append(f"row {index}: duplicate id {row['id']!r} (only the first row per id is kept)")
        seen.add(row["id"])
    return len(answers), problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("path", help="answers JSON file: a list of {'id': str, 'completion': str}")
    args = parser.parse_args(argv)

    with open(args.path, "rb") as f:
        raw = f.read(MAX_ANSWERS_BYTES + 1)
    try:
        rows, problems = check_answers_bytes(raw)
    except AnswersFormatError as e:
        print(f"INVALID: {e}", file=sys.stderr)
        return 1

    print(f"rows: {rows}")
    print(f"bytes: {len(raw)}")
    for problem in problems[:20]:
        print(f"problem: {problem}", file=sys.stderr)
    if len(problems) > 20:
        print(f"... and {len(problems) - 20} more problems", file=sys.stderr)
    print(f"sha256: {hashlib.sha256(raw).hexdigest()}")
    print("Put this in your miner config as MINER_ANSWERS_SHA256, and the file's URL as MINER_ANSWERS_URL.")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

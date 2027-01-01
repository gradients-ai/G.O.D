"""Miner CLI: check an answers JSON file and print the sha256 to put in your config (MINER_ANSWERS_SHA256_<STAGE>).

python -m ops.tools.side_tournament.check_answers answers.json --stage maths

One file per stage: its sha256 goes in MINER_ANSWERS_SHA256_<STAGE> and its URL in MINER_ANSWERS_URL_<STAGE>, where
<STAGE> is IF, MATHS or CODE (miner/endpoints/training_repo.py).
"""

import argparse
import hashlib
import sys

from validator.side_tournament.clean import MAX_ANSWERS_BYTES
from validator.side_tournament.clean import AnswersFormatError
from validator.side_tournament.clean import parse_answers
from validator.side_tournament.stages import Stage


STAGE_NAMES = [stage.value for stage in Stage]


def config_hint(stage: str | None) -> str:
    """Which miner env vars take the file's sha256 and URL (miner/endpoints/training_repo.py reads them per stage)."""
    if stage is None:
        names = ", ".join(name.upper() for name in STAGE_NAMES)
        return (
            "Put this in your miner config as MINER_ANSWERS_SHA256_<STAGE>, and the file's URL as MINER_ANSWERS_URL_<STAGE>, "
            f"where <STAGE> is the stage this file answers ({names})."
        )
    name = stage.upper()
    return f"Put this in your miner config as MINER_ANSWERS_SHA256_{name}, and the file's URL as MINER_ANSWERS_URL_{name}."


def check_answers_bytes(raw: bytes) -> tuple[int, list[str]]:
    """Returns (row count, problems); several rows per id are allowed. Raises AnswersFormatError when the file is unusable."""
    answers = parse_answers(raw)
    problems: list[str] = []
    for index, row in enumerate(answers):
        if not (isinstance(row, dict) and isinstance(row.get("id"), str) and isinstance(row.get("completion"), str)):
            problems.append(f"row {index}: must be an object with string fields 'id' and 'completion'")
            continue
    return len(answers), problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("path", help="answers JSON file: a list of {'id': str, 'completion': str}")
    parser.add_argument("--stage", choices=STAGE_NAMES, default=None, help="the stage this file answers")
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
    print(config_hint(args.stage))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

"""Miner CLI: check the Cascade answers files in your training repo before you commit them.

python -m ops.tools.side_tournament.check_answers /path/to/your/repo

Your answers go in the repo itself: answers/<stage>/*.json, where <stage> is if, maths or code. A stage may have several
files (keep each under GitHub's 100 MB limit); they are read in name order and their rows joined. A stage with no file is
played without answers. The checker reads the repo exactly as the validator does after the deadline
(validator/side_tournament/repo_answers.py): the per-stage and per-entry size caps, no Git LFS pointers, no symlinks out
of the repo, every file a JSON list, and every row an object with string "id" and "completion" (and a finite number
"score" up to 1e9, if it has one). It prints each stage's files, rows and size against the caps, and exits with code 1
on any problem.
"""

import argparse
import subprocess
import sys
from pathlib import Path

from validator.side_tournament import repo_answers
from validator.side_tournament.clean import MAX_ANSWERS_BYTES
from validator.side_tournament.clean import MAX_ANSWERS_ROWS
from validator.side_tournament.repo_answers import MAX_ENTRY_ANSWERS_BYTES
from validator.side_tournament.stages import STAGE_NAMES


GITHUB_FILE_LIMIT_BYTES = 100 * 1000 * 1000  # GitHub refuses a file over 100 MB in a push
MAX_PROBLEMS_SHOWN = 20


def _size(n: int) -> str:
    return f"{n:,} bytes ({n / (1 << 20):,.1f} MiB)"


def _uncommitted(repo: Path) -> list[str]:
    """Paths under answers/ that git reports as not committed ([] when the path is not a git checkout)."""
    if not (repo / ".git").exists():
        return []
    proc = subprocess.run(
        ["git", "status", "--porcelain", "--", repo_answers.ANSWERS_DIR], cwd=repo, capture_output=True, text=True
    )
    return [line[3:] for line in proc.stdout.splitlines() if line.strip()] if proc.returncode == 0 else []


def check_repo(repo: str | Path, out=None, err=None) -> int:
    """Print the report of the repo's answers; returns the exit code (0 ok, 1 a problem)."""
    out, err = out or sys.stdout, err or sys.stderr
    repo = Path(repo)
    problems: list[str] = []
    listing = repo_answers.list_answers(repo)
    print(f"answers in {repo / repo_answers.ANSWERS_DIR}", file=out)
    print(
        f"caps: {_size(MAX_ANSWERS_BYTES)} and {MAX_ANSWERS_ROWS:,} rows per stage, {_size(MAX_ENTRY_ANSWERS_BYTES)} per entry",
        file=out,
    )
    for stage in STAGE_NAMES:
        stage_listing = listing.stages.get(stage)
        if stage_listing is None:
            print(f"{stage}: no files (played without answers)", file=out)
            continue
        names = ", ".join(rel.rsplit("/", 1)[1] for rel, _, _ in stage_listing.files) or "-"
        for rel, _, size in stage_listing.files:
            if size > GITHUB_FILE_LIMIT_BYTES:
                problems.append(f"{rel} is {_size(size)}: GitHub refuses files over 100 MB, split it into several files")
        try:
            read = repo_answers.read_stage(stage_listing, max_examples=MAX_PROBLEMS_SHOWN)
        except repo_answers.StageRejected as e:
            print(f"{stage}: REJECTED: {e}", file=out)
            problems.append(f"{stage}: {e}")
            continue
        print(
            f"{stage}: {read.rows:,} of {MAX_ANSWERS_ROWS:,} rows in {len(stage_listing.files)} file(s) ({names}), "
            f"{_size(stage_listing.total_bytes)} of {_size(MAX_ANSWERS_BYTES)}",
            file=out,
        )
        if read.bad_rows:
            form = "{'id': str, 'completion': str[, 'score': finite number, |score| <= 1e9]}"
            problems.append(f"{stage}: {read.bad_rows} rows are not {form} (they would be dropped)")
            problems.extend(read.bad_examples)
    print(f"total: {_size(listing.total_bytes)} of {_size(MAX_ENTRY_ANSWERS_BYTES)}", file=out)
    if listing.rejected_reason:
        problems.append(f"entry: {listing.rejected_reason}")
    for path in _uncommitted(repo):
        problems.append(f"not committed: {path} (the validator reads only the commit you enter with)")
    for problem in problems[:MAX_PROBLEMS_SHOWN]:
        print(f"problem: {problem}", file=err)
    if len(problems) > MAX_PROBLEMS_SHOWN:
        print(f"... and {len(problems) - MAX_PROBLEMS_SHOWN} more problems", file=err)
    print("OK" if not problems else "PROBLEMS FOUND", file=out)
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("repo", help="your training repo checkout (the answers are in answers/<stage>/*.json)")
    args = parser.parse_args(argv)
    if not Path(args.repo).is_dir():
        print(f"INVALID: {args.repo} is not a directory", file=sys.stderr)
        return 1
    return check_repo(args.repo)


if __name__ == "__main__":
    sys.exit(main())

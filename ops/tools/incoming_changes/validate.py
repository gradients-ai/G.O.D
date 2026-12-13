"""Validate docs/incoming_changes.yaml.

Usage: python -m ops.tools.incoming_changes.validate [path]
"""

import argparse
import re
import sys
from pathlib import Path

import yaml
from pydantic import ValidationError

from ops.tools.incoming_changes.models import INCOMING_CHANGES_PATH
from ops.tools.incoming_changes.models import REPO_ROOT
from ops.tools.incoming_changes.models import ChangeStatus
from ops.tools.incoming_changes.models import IncomingChange
from ops.tools.incoming_changes.models import IncomingChanges
from ops.tools.incoming_changes.models import parse_incoming_changes


MAX_SUMMARY_CHARS = 900

# Phrases that defer a decision to a later edit. Matched case-insensitively on word boundaries.
PLACEHOLDER_PHRASES: tuple[str, ...] = (
    "tbd",
    "tbc",
    "to be confirmed",
    "to be decided",
    "to be announced",
    "confirmed here",
    "once testing completes",
    "numbers to follow",
)
_PLACEHOLDER_RE = re.compile(
    r"\b(" + "|".join(r"\s+".join(map(re.escape, phrase.split())) for phrase in PLACEHOLDER_PHRASES) + r")\b",
    re.IGNORECASE,
)


def missing_docs(changes: IncomingChanges, repo_root: Path = REPO_ROOT) -> list[str]:
    return [f"{change.id}: {path}" for change in changes.changes for path in change.docs if not (repo_root / path).exists()]


def _entry_wording_problems(change: IncomingChange) -> list[str]:
    problems = []
    if len(change.summary) > MAX_SUMMARY_CHARS:
        problems.append(f"{change.id}: summary is {len(change.summary)} characters (max {MAX_SUMMARY_CHARS})")
    for field in ("summary", "miner_action"):
        for match in _PLACEHOLDER_RE.finditer(getattr(change, field)):
            problems.append(f"{change.id}: {field} contains placeholder {' '.join(match.group(0).split())!r}")
    if change.status == ChangeStatus.TESTING and not change.prs:
        problems.append(f"{change.id}: status testing needs at least one PR in prs")
    return problems


def wording_problems(changes: IncomingChanges) -> list[str]:
    """Wording rules for entries that are not shipped; shipped entries are history and are left alone."""
    return [
        problem
        for change in changes.changes
        if change.status != ChangeStatus.SHIPPED
        for problem in _entry_wording_problems(change)
    ]


def validate(path: Path, repo_root: Path = REPO_ROOT) -> list[str]:
    """Return a list of problems; empty means the file is valid."""
    try:
        changes = parse_incoming_changes(path.read_text())
    except (OSError, yaml.YAMLError) as exc:
        return [f"cannot read {path}: {exc}"]
    except ValidationError as exc:
        return [f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}" for error in exc.errors()]
    return [f"doc path not found: {problem}" for problem in missing_docs(changes, repo_root)] + wording_problems(changes)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("path", nargs="?", type=Path, default=INCOMING_CHANGES_PATH)
    args = parser.parse_args()

    problems = validate(args.path)
    for problem in problems:
        print(f"error: {problem}", file=sys.stderr)
    if problems:
        return 1
    print(f"{args.path}: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())

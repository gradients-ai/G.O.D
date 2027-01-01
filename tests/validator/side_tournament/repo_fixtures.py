"""Helpers for tests that need a miner repo with answers/<stage>/*.json committed in it."""

import json
import subprocess
from pathlib import Path


def git(*args, cwd) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def write_answers(root: Path, stage: str, name: str, rows) -> Path:
    path = root / "answers" / stage / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(rows if isinstance(rows, str) else json.dumps(rows))
    return path


def commit_all(root: Path) -> str:
    """git init (once), add everything, commit; returns the commit sha."""
    if not (root / ".git").exists():
        git("init", "-q", cwd=root)
    git("add", "-A", cwd=root)
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "c", cwd=root)
    return git("rev-parse", "HEAD", cwd=root)

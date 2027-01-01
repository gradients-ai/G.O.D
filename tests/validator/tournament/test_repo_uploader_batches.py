"""clone_and_push_repository against a local bare remote: the default single push, and the batched push of answers/."""

import subprocess
from pathlib import Path

import pytest

from validator.tournament import repo_uploader


BRANCH = "teambot/published-test"


def git(*args, cwd) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def source(tmp_path):
    root = tmp_path / "miner"
    for rel, size in (
        ("train.py", 10),
        ("Dockerfile", 10),
        ("answers/if/part-000.json", 400),
        ("answers/if/part-001.json", 400),
        ("answers/maths/part-000.json", 300),
        ("answers/code/part-000.json", 900),  # over the batch cap on its own
    ):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x" * size)
    (root / ".gitignore").write_text("*.json\n")  # committed anyway (added with -f): they must be published too
    git("init", "-q", cwd=root)
    git("add", "-f", "-A", cwd=root)
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "c", cwd=root)
    commit = git("rev-parse", "HEAD", cwd=root)
    (root / "later.py").write_text("y")
    git("add", "-A", cwd=root)
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "later", cwd=root)
    return root, commit


@pytest.fixture
def remote(tmp_path, monkeypatch):
    bare = tmp_path / "published.git"
    git("init", "-q", "--bare", str(bare), cwd=tmp_path)
    pushes = []
    # A teambot/* branch: this host's git hooks refuse a push of main, even to a local bare repo.
    monkeypatch.setattr(repo_uploader, "PUBLISHED_BRANCH", BRANCH)
    monkeypatch.setattr(repo_uploader, "GIT_ALLOWED_PROTOCOL_ENV", {"GIT_ALLOW_PROTOCOL": "file"})
    monkeypatch.setattr(repo_uploader, "build_authenticated_git_url", lambda url, token: url)
    return bare, pushes


def _published(bare: Path) -> tuple[list[str], list[str]]:
    files = sorted(git("ls-tree", "-r", "--name-only", BRANCH, cwd=bare).split())
    messages = git("log", "--format=%s", BRANCH, cwd=bare).splitlines()[::-1]
    return files, messages


def _trees(bare: Path) -> list[list[str]]:
    """The files of each published commit, oldest first."""
    commits = git("rev-list", "--reverse", BRANCH, cwd=bare).split()
    return [sorted(git("ls-tree", "-r", "--name-only", c, cwd=bare).split()) for c in commits]


EXPECTED_FILES = sorted(
    [
        ".gitignore",
        "Dockerfile",
        "train.py",
        "answers/if/part-000.json",
        "answers/if/part-001.json",
        "answers/maths/part-000.json",
        "answers/code/part-000.json",
    ]
)


def test_the_default_is_one_orphan_commit_in_one_push(source, remote):
    root, commit = source
    bare, _ = remote
    repo_uploader.clone_and_push_repository(str(root), str(bare), "tok", commit)
    files, messages = _published(bare)
    assert files == EXPECTED_FILES  # the entered commit, not the later one
    assert messages == [f"Tournament winner repository - Commit: {commit[:8]}"]


def test_batched_dirs_push_the_code_first_then_answers_in_capped_batches(source, remote, monkeypatch):
    root, commit = source
    bare, _ = remote
    pushes = []
    real = repo_uploader._push_in_batches
    monkeypatch.setattr(repo_uploader, "_push_in_batches", lambda *a: pushes.append(real(*a)) or pushes[-1])
    repo_uploader.clone_and_push_repository(str(root), str(bare), "tok", commit, batched_dirs=("answers",), max_batch_bytes=800)
    files, messages = _published(bare)
    assert files == EXPECTED_FILES
    assert pushes == [4]  # the code, then three answers batches, one push each
    trees = _trees(bare)
    assert trees[0] == [".gitignore", "Dockerfile", "train.py"]  # the code alone first
    # answers/ in name order, at most 800 bytes per push; the 900-byte file goes alone
    added = [sorted(set(after) - set(before)) for before, after in zip(trees, trees[1:])]
    assert added == [
        ["answers/code/part-000.json"],
        ["answers/if/part-000.json", "answers/if/part-001.json"],
        ["answers/maths/part-000.json"],
    ]
    assert len(messages) == 4 and messages[1].endswith("answers part 1 of 3")


def test_batch_files_groups_by_size(tmp_path):
    for rel, size in (("a/1", 5), ("a/2", 5), ("a/3", 20), ("a/b/4", 1)):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x" * size)
    assert repo_uploader.batch_files(str(tmp_path), ("a",), 10) == [["a/1", "a/2"], ["a/3"], ["a/b/4"]]
    assert repo_uploader.MAX_BATCH_PUSH_BYTES == 1536 * 1024 * 1024

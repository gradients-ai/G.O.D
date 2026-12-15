import subprocess
from pathlib import Path

import pytest

from ops.validator_ops import run_validator_auto_update as auto_update
from ops.validator_ops.run_validator_auto_update import apply_update
from ops.validator_ops.run_validator_auto_update import changed_paths_between
from ops.validator_ops.run_validator_auto_update import is_non_runtime_path
from ops.validator_ops.run_validator_auto_update import needs_restart


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


def _commit(repo: Path, files: dict[str, str]) -> str:
    for name, content in files.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "change")
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "test@example.com")
    _git(tmp_path, "config", "user.name", "test")
    _commit(
        tmp_path,
        {
            "README.md": "readme\n",
            "docs/incoming_changes.yaml": "changes: []\n",
            "validator/app.py": "x = 1\n",
            "tests/test_app.py": "def test(): pass\n",
        },
    )
    return tmp_path


@pytest.fixture
def restarts(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    calls: list[int] = []
    monkeypatch.setattr(auto_update, "run_update_steps", lambda: calls.append(1))
    return calls


@pytest.mark.parametrize(
    "path",
    [
        "docs/incoming_changes.yaml",
        "docs/miner.md",
        "docs/assets/readme/banner-dark.svg",
        "README.md",
        "validator/README.md",
        "ops/validator_ops/README.md",
        "tests/ops/test_incoming_changes.py",
        "tests/README.md",
    ],
)
def test_non_runtime_paths(path: str):
    assert is_non_runtime_path(path)


@pytest.mark.parametrize(
    "path",
    [
        "validator/app.py",
        "pyproject.toml",
        "Taskfile.yml",
        "ops/compose/docker-compose.yml",
        "ops/validator_ops/autoupdate_validator_steps.sh",
        "validator/db/migrations/20261201000000_add_column.sql",
        "validator/config.yaml",
        "incoming_changes.yaml",
        "validator/docs/notes.yaml",
        "validator/tests/helper.py",
        "notes.md.py",
        "README.MD",
        "documentation/guide.txt",
    ],
)
def test_runtime_paths(path: str):
    assert not is_non_runtime_path(path)


def test_unknown_or_empty_diff_restarts():
    assert needs_restart(None)
    assert needs_restart([])


def test_docs_only_diff_does_not_restart(repo: Path, restarts: list[int]):
    base = _git(repo, "rev-parse", "HEAD")
    head = _commit(repo, {"docs/incoming_changes.yaml": "changes: [x]\n", "docs/miner.md": "guide\n"})

    assert apply_update(base, head, cwd=str(repo)) == base
    assert restarts == []


def test_md_and_tests_only_diff_does_not_restart(repo: Path, restarts: list[int]):
    base = _git(repo, "rev-parse", "HEAD")
    head = _commit(repo, {"validator/README.md": "notes\n", "tests/test_app.py": "def test(): assert True\n"})

    assert apply_update(base, head, cwd=str(repo)) == base
    assert restarts == []


def test_mixed_diff_restarts(repo: Path, restarts: list[int]):
    base = _git(repo, "rev-parse", "HEAD")
    head = _commit(repo, {"docs/incoming_changes.yaml": "changes: [x]\n", "validator/app.py": "x = 2\n"})

    assert apply_update(base, head, cwd=str(repo)) == head
    assert restarts == [1]


def test_several_commits_judged_on_combined_diff(repo: Path, restarts: list[int]):
    base = _git(repo, "rev-parse", "HEAD")
    _commit(repo, {"validator/app.py": "x = 2\n"})
    head = _commit(repo, {"docs/miner.md": "guide\n"})

    assert apply_update(base, head, cwd=str(repo)) == head
    assert restarts == [1]


def test_code_change_after_docs_only_pull_restarts(repo: Path, restarts: list[int]):
    running = _git(repo, "rev-parse", "HEAD")
    docs_commit = _commit(repo, {"docs/incoming_changes.yaml": "changes: [x]\n"})
    running = apply_update(running, docs_commit, cwd=str(repo))
    assert restarts == []

    code_commit = _commit(repo, {"validator/app.py": "x = 2\n"})
    assert apply_update(running, code_commit, cwd=str(repo)) == code_commit
    assert restarts == [1]


def test_yaml_outside_docs_restarts(repo: Path, restarts: list[int]):
    base = _git(repo, "rev-parse", "HEAD")
    head = _commit(repo, {"ops/compose/docker-compose.yml": "services: {}\n"})

    assert apply_update(base, head, cwd=str(repo)) == head
    assert restarts == [1]


def test_rename_out_of_runtime_code_restarts(repo: Path, restarts: list[int]):
    base = _git(repo, "rev-parse", "HEAD")
    _git(repo, "mv", "validator/app.py", "docs/app.py")
    _git(repo, "commit", "-q", "-m", "move")
    head = _git(repo, "rev-parse", "HEAD")

    assert changed_paths_between(base, head, cwd=str(repo)) == ["docs/app.py", "validator/app.py"]
    assert apply_update(base, head, cwd=str(repo)) == head
    assert restarts == [1]


def test_unknown_base_commit_restarts(repo: Path, restarts: list[int]):
    head = _commit(repo, {"docs/miner.md": "guide\n"})

    assert apply_update("0" * 40, head, cwd=str(repo)) == head
    assert restarts == [1]

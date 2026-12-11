"""clone_and_push_repository with real git, on a host that has no global git identity."""

import subprocess
from pathlib import Path

import validator.tournament.repo_uploader as ru


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def test_the_squashed_commit_is_made_without_a_global_identity(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    _git(source, "init", "--quiet", "--initial-branch=main")
    _git(source, "config", "user.name", "Miner")
    _git(source, "config", "user.email", "miner@example.com")
    (source / "train.py").write_text("print('hi')\n")
    _git(source, "add", ".")
    _git(source, "commit", "--quiet", "-m", "first")
    commit = _git(source, "rev-parse", "HEAD")
    target = tmp_path / "target.git"
    _git(tmp_path, "init", "--quiet", "--bare", "--initial-branch=main", str(target))

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(home / "none"))
    for var in ("GIT_AUTHOR_NAME", "GIT_AUTHOR_EMAIL", "GIT_COMMITTER_NAME", "GIT_COMMITTER_EMAIL", "EMAIL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(ru, "GIT_ALLOWED_PROTOCOL_ENV", {"GIT_ALLOW_PROTOCOL": "file"})

    ru.clone_and_push_repository(f"file://{source}", f"file://{target}", "token", commit)

    assert _git(target, "log", "-1", "--format=%an <%ae>", "main") == "GOD Tournament Bot <tournament@god.ai>"
    assert _git(target, "show", "main:train.py") == "print('hi')"

import subprocess

import pytest

from validator.tournament import image_builds
from validator.tournament.image_builds import ImageBuildSettings
from validator.tournament.image_builds import SnapshotError
from validator.tournament.image_builds import snapshot_submission


SETTINGS = ImageBuildSettings(
    woodpecker_url="https://woodpecker.example",
    woodpecker_token="token",
    woodpecker_repo_id=1,
    snapshot_repo="https://github.com/example/snapshot.git",
    snapshot_token="token",
    registry="registry.example",
    registry_username="user",
    registry_password="password",
)
REPO = "https://github.com/example/trainer"
COMMIT = "ab" * 20
BRANCH = "t/untracked/0123456789abcdef"


def test_fetch_puts_the_remote_and_commit_after_a_double_dash(monkeypatch):
    seen = []

    def fake(args, cwd, *secrets):
        seen.append(args)
        if args[0] == "fetch":
            raise SnapshotError("stop after fetch")
        return ""

    monkeypatch.setattr("validator.tournament.image_builds._git", fake)
    with pytest.raises(SnapshotError, match="stop after fetch"):
        snapshot_submission(REPO, COMMIT.upper(), None, BRANCH, SETTINGS)
    fetch = next(args for args in seen if args[0] == "fetch")
    assert fetch[-3:] == ["--", REPO, COMMIT]


@pytest.mark.parametrize(
    ("repo", "commit", "branch"),
    [
        ("file:///tmp/repo", COMMIT, BRANCH),
        ("https://github.com/example/trainer/extra", COMMIT, BRANCH),
        (REPO, "not-a-sha", BRANCH),
        (REPO, "-" + "a" * 39, BRANCH),
        (REPO, COMMIT, "t/../../abc"),
        (REPO, COMMIT, "t/untracked/../other"),
    ],
)
def test_snapshot_rejects_before_running_git(monkeypatch, repo, commit, branch):
    def boom(*args, **kwargs):
        raise AssertionError("git was called")

    monkeypatch.setattr("validator.tournament.image_builds._git", boom)
    with pytest.raises(SnapshotError):
        snapshot_submission(repo, commit, None, branch, SETTINGS)


def _run(*args, cwd):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def test_snapshot_drops_ci_config(monkeypatch, tmp_path):
    source = tmp_path / "source"
    for path in ("Dockerfile", ".woodpecker.yml", ".github/workflows/ci.yml", ".github/CODEOWNERS", "src/train.py"):
        (source / path).parent.mkdir(parents=True, exist_ok=True)
        (source / path).write_text("x\n")
    _run("init", "-q", cwd=source)
    _run("add", "-A", cwd=source)
    _run("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "init", cwd=source)
    target = tmp_path / "snapshot.git"
    _run("init", "-q", "--bare", str(target), cwd=tmp_path)

    urls = {REPO: str(source), SETTINGS.snapshot_repo: str(target)}
    real_env = image_builds._git_env
    monkeypatch.setattr(image_builds, "_git_env", lambda: {**real_env(), "GIT_ALLOW_PROTOCOL": "file"})
    monkeypatch.setattr("validator.tournament.image_builds.build_authenticated_git_url", lambda url, token: urls[url])
    snapshot_submission(REPO, None, None, BRANCH, SETTINGS)

    listed = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", BRANCH], cwd=target, check=True, capture_output=True, text=True
    ).stdout.split()
    assert sorted(listed) == [".github/CODEOWNERS", "Dockerfile", "src/train.py"]


def test_a_cascade_snapshot_leaves_out_the_answers_directory(monkeypatch, tmp_path):
    source = tmp_path / "source"
    for path in ("Dockerfile", "answers/if/a.json", "answers/maths/b.json", "src/answers.py"):
        (source / path).parent.mkdir(parents=True, exist_ok=True)
        (source / path).write_text("x\n")
    _run("init", "-q", cwd=source)
    _run("add", "-A", cwd=source)
    _run("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "init", cwd=source)
    target = tmp_path / "snapshot.git"
    _run("init", "-q", "--bare", str(target), cwd=tmp_path)

    urls = {REPO: str(source), SETTINGS.snapshot_repo: str(target)}
    real_env = image_builds._git_env
    monkeypatch.setattr(image_builds, "_git_env", lambda: {**real_env(), "GIT_ALLOW_PROTOCOL": "file"})
    monkeypatch.setattr("validator.tournament.image_builds.build_authenticated_git_url", lambda url, token: urls[url])
    snapshot_submission(REPO, None, None, BRANCH, SETTINGS, image_builds.CASCADE_SNAPSHOT_EXCLUDED_PATHS)

    listed = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", BRANCH], cwd=target, check=True, capture_output=True, text=True
    ).stdout.split()
    assert sorted(listed) == ["Dockerfile", "src/answers.py"]


@pytest.mark.asyncio
async def test_only_a_cascade_scope_excludes_the_answers(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from core.models.tournament_models import TournamentType

    kinds = {"cascade-1": TournamentType.CASCADE, "text-1": TournamentType.TEXT}
    monkeypatch.setattr(
        image_builds.tournament_sql,
        "get_tournament",
        AsyncMock(side_effect=lambda tid, db: SimpleNamespace(tournament_type=kinds[tid]) if tid in kinds else None),
    )
    config = SimpleNamespace(psql_db=None)
    assert await image_builds._scope_excluded_paths("cascade-1", config) == ("answers",)
    assert await image_builds._scope_excluded_paths("text-1", config) == ()
    assert await image_builds._scope_excluded_paths(image_builds.UNTRACKED_SCOPE, config) == ()

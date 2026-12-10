import pytest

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

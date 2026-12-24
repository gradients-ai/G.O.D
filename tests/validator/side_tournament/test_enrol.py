from datetime import datetime
from datetime import timedelta
from datetime import timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from core.models.payload_models import TrainingRepoResponse
from core.models.tournament_models import TournamentType
from validator.side_tournament import enrol
from validator.tournament.models import RespondingNode


DEADLINE = datetime(2026, 12, 30, tzinfo=timezone.utc)
BEFORE = DEADLINE - timedelta(hours=1)
AFTER = DEADLINE + timedelta(hours=1)
H1, H2 = "a" * 64, "b" * 64


def _node(hotkey):
    return SimpleNamespace(hotkey=hotkey, ip=f"ip-{hotkey}", coldkey=f"ck-{hotkey}")


def _resp(hotkey, sha=H1, url="https://files.example/a.json", token=None):
    return RespondingNode(
        node=_node(hotkey),
        training_repo_response=TrainingRepoResponse(
            github_repo=f"https://github.com/{hotkey}/repo",
            commit_hash="c" * 40,
            github_token=token,
            answers_sha256=sha,
            answers_url=url,
        ),
    )


@pytest.fixture
def env(monkeypatch):
    m = SimpleNamespace(
        committed=[],
        insert=AsyncMock(return_value=True),
        add=AsyncMock(),
        update_url=AsyncMock(),
        update_repo=AsyncMock(),
        responding=[],
    )
    monkeypatch.setattr(
        enrol, "get_tournament", AsyncMock(return_value=SimpleNamespace(tournament_type=TournamentType.AFFINE_ANSWERS))
    )
    monkeypatch.setattr(enrol.side_sql, "get_side_submissions", AsyncMock(side_effect=lambda *a: m.committed))
    monkeypatch.setattr(enrol.side_sql, "insert_side_submission", m.insert)
    monkeypatch.setattr(enrol.side_sql, "update_side_submission_url", m.update_url)
    monkeypatch.setattr(enrol, "get_all_nodes", AsyncMock(return_value=[_node("hk1"), _node("hk2")]))
    monkeypatch.setattr(enrol, "_fetch_responding_nodes", AsyncMock(side_effect=lambda *a: m.responding))
    monkeypatch.setattr(enrol, "validate_github_tokens", AsyncMock())
    monkeypatch.setattr(enrol, "_passes_repo_checks", AsyncMock(return_value=None))
    monkeypatch.setattr(enrol, "add_tournament_participants", m.add)
    monkeypatch.setattr(enrol, "update_tournament_participant_training_repo", m.update_repo)
    return m


def test_validate_commitment():
    assert enrol.validate_commitment(H1.upper(), "https://x/y") == (H1, "https://x/y")
    assert isinstance(enrol.validate_commitment(None, "https://x/y"), str)
    assert isinstance(enrol.validate_commitment("zz", "https://x/y"), str)
    assert isinstance(enrol.validate_commitment(H1, "http://x/y"), str)


@pytest.mark.asyncio
async def test_commits_and_creates_participant(env):
    env.responding = [_resp("hk1", token="t")]
    report = await enrol.enrol_side_tournament("t1", None, None, DEADLINE, now=BEFORE)
    assert report.committed == ["hk1"]
    env.add.assert_awaited_once()
    participant = env.add.await_args.args[0][0]
    assert (participant.hotkey, participant.training_repo, participant.training_commit_hash) == (
        "hk1",
        "https://github.com/hk1/repo",
        "c" * 40,
    )
    env.update_repo.assert_awaited_once()  # the token is stored through the update helper
    assert env.insert.await_args.args[:5] == ("t1", "hk1", "https://github.com/hk1/repo", "c" * 40, H1)


@pytest.mark.asyncio
async def test_missing_commitment_is_excluded(env):
    env.responding = [_resp("hk1", sha=None)]
    report = await enrol.enrol_side_tournament("t1", None, None, DEADLINE, now=BEFORE)
    assert "hk1" in report.excluded
    env.add.assert_not_awaited()
    env.insert.assert_not_awaited()


@pytest.mark.asyncio
async def test_late_hash_change_rejected_first_commit_kept(env):
    env.committed = [{"hotkey": "hk1", "answers_sha256": H1, "answers_url": "https://files.example/a.json"}]
    env.responding = [_resp("hk1", sha=H2)]
    report = await enrol.enrol_side_tournament("t1", None, None, DEADLINE, now=BEFORE)
    assert report.rejected_changed_hash == ["hk1"]
    env.insert.assert_not_awaited()
    env.add.assert_not_awaited()


@pytest.mark.asyncio
async def test_same_hash_new_url_updates_url_only(env):
    env.committed = [{"hotkey": "hk1", "answers_sha256": H1, "answers_url": "https://old.example/a.json"}]
    env.responding = [_resp("hk1", url="https://new.example/a.json")]
    report = await enrol.enrol_side_tournament("t1", None, None, DEADLINE, now=BEFORE)
    assert report.unchanged == ["hk1"]
    env.update_url.assert_awaited_once_with("t1", "hk1", "https://new.example/a.json", None)


@pytest.mark.asyncio
async def test_no_new_commit_after_deadline(env):
    env.responding = [_resp("hk1")]
    fetch = enrol._fetch_responding_nodes
    report = await enrol.enrol_side_tournament("t1", None, None, DEADLINE, now=AFTER)
    assert report.committed == []
    assert [n.hotkey for n in fetch.await_args.args[0]] == []  # nobody uncommitted is even asked after the deadline
    env.insert.assert_not_awaited()


@pytest.mark.asyncio
async def test_wrong_tournament_type(env, monkeypatch):
    monkeypatch.setattr(enrol, "get_tournament", AsyncMock(return_value=SimpleNamespace(tournament_type=TournamentType.TEXT)))
    env.responding = [_resp("hk1")]
    report = await enrol.enrol_side_tournament("t1", None, None, DEADLINE, now=BEFORE)
    assert report.committed == []
    env.insert.assert_not_awaited()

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
C1, C2 = "c" * 40, "d" * 40


def _node(hotkey):
    return SimpleNamespace(hotkey=hotkey, ip=f"ip-{hotkey}", coldkey=f"ck-{hotkey}")


def _resp(hotkey, commit=C1, token=None, repo=None):
    return RespondingNode(
        node=_node(hotkey),
        training_repo_response=TrainingRepoResponse(
            github_repo=repo or f"https://github.com/{hotkey}/repo", commit_hash=commit, github_token=token
        ),
    )


@pytest.fixture
def env(monkeypatch):
    m = SimpleNamespace(
        committed=[],
        insert=AsyncMock(return_value=True),
        add=AsyncMock(),
        update_repo=AsyncMock(),
        responding=[],
    )
    monkeypatch.setattr(enrol, "get_tournament", AsyncMock(return_value=SimpleNamespace(tournament_type=TournamentType.CASCADE)))
    monkeypatch.setattr(enrol.side_sql, "get_side_submissions", AsyncMock(side_effect=lambda *a: m.committed))
    monkeypatch.setattr(enrol.side_sql, "insert_side_submission", m.insert)
    monkeypatch.setattr(enrol, "get_all_nodes", AsyncMock(return_value=[_node("hk1"), _node("hk2")]))
    monkeypatch.setattr(enrol, "_fetch_responding_nodes", AsyncMock(side_effect=lambda *a: m.responding))
    monkeypatch.setattr(enrol, "validate_github_tokens", AsyncMock())
    monkeypatch.setattr(enrol, "_passes_repo_checks", AsyncMock(return_value=None))
    monkeypatch.setattr(enrol, "add_tournament_participants", m.add)
    monkeypatch.setattr(enrol, "update_tournament_participant_training_repo", m.update_repo)
    return m


@pytest.mark.asyncio
async def test_commits_the_repo_and_commit_only_and_creates_participant(env):
    env.responding = [_resp("hk1", token="t")]
    report = await enrol.enrol_side_tournament("t1", None, None, DEADLINE, now=BEFORE)
    assert report.committed == ["hk1"]
    participant = env.add.await_args.args[0][0]
    assert (participant.hotkey, participant.training_repo, participant.training_commit_hash) == (
        "hk1",
        "https://github.com/hk1/repo",
        C1,
    )
    env.update_repo.assert_awaited_once()  # the token is stored through the update helper
    # no answers hash and no per-stage rows: the answers are read from the repo after the deadline
    assert env.insert.await_args.args[:5] == ("t1", "hk1", "https://github.com/hk1/repo", C1, None)
    assert "stage_answers" not in env.insert.await_args.kwargs


@pytest.mark.asyncio
async def test_a_failed_repo_check_excludes_the_new_entrant(env, monkeypatch):
    monkeypatch.setattr(enrol, "_passes_repo_checks", AsyncMock(return_value="repo failed the license check"))
    env.responding = [_resp("hk1")]
    report = await enrol.enrol_side_tournament("t1", None, None, DEADLINE, now=BEFORE)
    assert report.excluded == {"hk1": "repo failed the license check"}
    env.insert.assert_not_awaited()
    env.add.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_later_different_commit_is_rejected_and_the_first_stands(env):
    env.committed = [{"hotkey": "hk1", "repo": "https://github.com/hk1/repo", "commit_hash": C1}]
    env.responding = [_resp("hk1", commit=C2)]
    report = await enrol.enrol_side_tournament("t1", None, None, DEADLINE, now=BEFORE)
    assert report.rejected_changed_commit == ["hk1"]
    env.insert.assert_not_awaited()
    env.add.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_later_different_repo_is_rejected(env):
    env.committed = [{"hotkey": "hk1", "repo": "https://github.com/hk1/repo", "commit_hash": C1}]
    env.responding = [_resp("hk1", repo="https://github.com/hk1/other")]
    report = await enrol.enrol_side_tournament("t1", None, None, DEADLINE, now=BEFORE)
    assert report.rejected_changed_commit == ["hk1"]


@pytest.mark.asyncio
async def test_the_same_commit_again_is_unchanged(env):
    env.committed = [{"hotkey": "hk1", "repo": "https://github.com/hk1/repo", "commit_hash": C1.upper()}]
    env.responding = [_resp("hk1")]
    report = await enrol.enrol_side_tournament("t1", None, None, DEADLINE, now=BEFORE)
    assert report.unchanged == ["hk1"] and not report.rejected_changed_commit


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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "shared, second",
    [
        ("coldkey", SimpleNamespace(hotkey="hk2", ip="ip-hk2", coldkey="ck-hk1")),
        ("IP address", SimpleNamespace(hotkey="hk2", ip="ip-hk1", coldkey="ck-hk2")),
        ("GitHub account", SimpleNamespace(hotkey="hk2", ip="ip-hk2", coldkey="ck-hk2")),
    ],
)
async def test_a_second_hotkey_on_a_later_pass_is_excluded_when_it_shares_an_entrants_identity(env, monkeypatch, shared, second):
    """Pass 1 commits hk1. Pass 2 (hours later, the window is 72 h) has hk2 of the same coldkey, IP or GitHub account:
    it is excluded, not committed, whatever the other checks say."""
    env.responding = [_resp("hk1")]
    first = await enrol.enrol_side_tournament("t1", None, None, DEADLINE, now=BEFORE - timedelta(hours=48))
    assert first.committed == ["hk1"]
    env.committed = [{"hotkey": "hk1", "repo": "https://github.com/hk1/repo", "commit_hash": C1}]
    monkeypatch.setattr(enrol, "get_all_nodes", AsyncMock(return_value=[_node("hk1"), second]))
    repo = "https://github.com/HK1/another-repo" if shared == "GitHub account" else None
    env.responding = [
        _resp("hk1"),
        RespondingNode(node=second, training_repo_response=_resp("hk2", repo=repo).training_repo_response),
    ]
    report = await enrol.enrol_side_tournament("t1", None, None, DEADLINE, now=BEFORE)
    assert report.committed == [] and report.unchanged == ["hk1"]
    assert f"duplicate {shared} of the entrant hk1" in report.excluded["hk2"]
    assert env.insert.await_count == 1  # hk1 only, from pass 1


@pytest.mark.asyncio
async def test_a_distinct_second_entrant_on_a_later_pass_is_committed(env):
    env.committed = [{"hotkey": "hk1", "repo": "https://github.com/hk1/repo", "commit_hash": C1}]
    env.responding = [_resp("hk1"), _resp("hk2")]
    report = await enrol.enrol_side_tournament("t1", None, None, DEADLINE, now=BEFORE)
    assert report.committed == ["hk2"] and not report.excluded


@pytest.mark.asyncio
async def test_the_commit_stores_the_node_s_coldkey_and_ip(env):
    env.responding = [_resp("hk1")]
    await enrol.enrol_side_tournament("t1", None, None, DEADLINE, now=BEFORE)
    assert env.insert.await_args.kwargs["coldkey"] == "ck-hk1" and env.insert.await_args.kwargs["ip"] == "ip-hk1"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "shared, second",
    [
        ("coldkey", SimpleNamespace(hotkey="hk2", ip="ip-hk2", coldkey="ck-stored")),
        ("IP address", SimpleNamespace(hotkey="hk2", ip="ip-stored", coldkey="ck-hk2")),
    ],
)
async def test_the_stored_coldkey_and_ip_block_after_the_entrant_s_node_changed_or_left(env, monkeypatch, shared, second):
    """hk1 committed with coldkey ck-stored at ip-stored, then left the metagraph (or moved): a second hotkey with that
    coldkey or IP is still excluded."""
    env.committed = [
        {"hotkey": "hk1", "repo": "https://github.com/hk1/repo", "commit_hash": C1, "coldkey": "ck-stored", "ip": "ip-stored"}
    ]
    monkeypatch.setattr(enrol, "get_all_nodes", AsyncMock(return_value=[second]))  # hk1 is no longer in the metagraph
    env.responding = [RespondingNode(node=second, training_repo_response=_resp("hk2").training_repo_response)]
    report = await enrol.enrol_side_tournament("t1", None, None, DEADLINE, now=BEFORE)
    assert report.committed == [] and f"duplicate {shared} of the entrant hk1" in report.excluded["hk2"]
    env.insert.assert_not_awaited()

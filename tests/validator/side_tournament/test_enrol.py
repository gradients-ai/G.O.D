from datetime import datetime
from datetime import timedelta
from datetime import timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from core.models.payload_models import StageAnswers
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


def _resp(hotkey, sha=H1, url="https://files.example/a.json", token=None, stage_answers=None):
    return RespondingNode(
        node=_node(hotkey),
        training_repo_response=TrainingRepoResponse(
            github_repo=f"https://github.com/{hotkey}/repo",
            commit_hash="c" * 40,
            github_token=token,
            answers_sha256=sha,
            answers_url=url,
            stage_answers=stage_answers,
        ),
    )


def _stages(**files):
    """stage -> (sha, url) as the response's stage_answers."""
    return {stage: StageAnswers(answers_sha256=sha, answers_url=url) for stage, (sha, url) in files.items()}


def _stored(hotkey, **files):
    """The side_submission_answers rows of a committed entrant."""
    return [dict(hotkey=hotkey, stage=stage, answers_sha256=sha, answers_url=url) for stage, (sha, url) in files.items()]


@pytest.fixture
def env(monkeypatch):
    m = SimpleNamespace(
        committed=[],
        stored=[],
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
    monkeypatch.setattr(enrol.side_sql, "get_side_submission_answers", AsyncMock(side_effect=lambda *a, **k: m.stored))
    monkeypatch.setattr(enrol.side_sql, "update_side_answers_url", m.update_url)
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
    assert env.insert.await_args.args[:5] == ("t1", "hk1", "https://github.com/hk1/repo", "c" * 40, None)
    # an old single-field response commits the "if" stage's file
    assert env.insert.await_args.kwargs["stage_answers"] == {
        "if": {"answers_sha256": H1, "answers_url": "https://files.example/a.json"}
    }


@pytest.mark.asyncio
async def test_stage_answers_commit_one_file_per_stage_and_a_left_out_stage_has_none(env):
    files = _stages(code=(H2.upper(), "https://files.example/c.json"), maths=(H1, "https://files.example/m.json"))
    env.responding = [_resp("hk1", sha=None, url=None, stage_answers=files)]
    report = await enrol.enrol_side_tournament("t1", None, None, DEADLINE, now=BEFORE)
    assert report.committed == ["hk1"]
    stage_answers = env.insert.await_args.kwargs["stage_answers"]
    assert list(stage_answers) == ["maths", "code"]  # cascade order; "if" left out: played without answers
    assert stage_answers["code"] == {"answers_sha256": H2, "answers_url": "https://files.example/c.json"}


@pytest.mark.asyncio
async def test_stage_answers_win_over_the_single_fields(env):
    env.responding = [_resp("hk1", sha=H1, stage_answers=_stages(maths=(H2, "https://files.example/m.json")))]
    await enrol.enrol_side_tournament("t1", None, None, DEADLINE, now=BEFORE)
    assert list(env.insert.await_args.kwargs["stage_answers"]) == ["maths"]


@pytest.mark.parametrize(
    "files, reason",
    [
        ({"tb2": (H1, "https://x/y")}, "unknown stage"),
        ({"if": ("zz", "https://x/y")}, "if stage:"),
        ({"code": (H1, "http://x/y")}, "code stage:"),
        ({}, "empty"),
    ],
)
def test_unusable_stage_answers_name_the_problem(files, reason):
    response = _resp("hk1", sha=None, url=None, stage_answers=_stages(**files)).training_repo_response
    assert reason in enrol.stage_commitments(response)


@pytest.mark.asyncio
async def test_a_bad_stage_file_excludes_the_new_entrant(env):
    env.responding = [_resp("hk1", stage_answers=_stages(**{"if": (H1, "https://x/y"), "code": ("zz", "https://x/y")}))]
    report = await enrol.enrol_side_tournament("t1", None, None, DEADLINE, now=BEFORE)
    assert "code stage" in report.excluded["hk1"]
    env.insert.assert_not_awaited()


@pytest.mark.asyncio
async def test_missing_commitment_is_excluded(env):
    env.responding = [_resp("hk1", sha=None)]
    report = await enrol.enrol_side_tournament("t1", None, None, DEADLINE, now=BEFORE)
    assert "hk1" in report.excluded
    env.add.assert_not_awaited()
    env.insert.assert_not_awaited()


@pytest.mark.asyncio
async def test_late_hash_change_rejected_first_commit_kept(env):
    env.committed = [{"hotkey": "hk1", "answers_sha256": None}]
    env.stored = _stored("hk1", **{"if": (H1, "https://files.example/a.json")})
    env.responding = [_resp("hk1", sha=H2)]
    report = await enrol.enrol_side_tournament("t1", None, None, DEADLINE, now=BEFORE)
    assert report.rejected_changed_hash == ["hk1"]
    env.insert.assert_not_awaited()
    env.add.assert_not_awaited()
    env.update_url.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_changed_hash_of_one_stage_is_rejected_and_a_stage_added_later_is_ignored(env):
    env.committed = [{"hotkey": "hk1", "answers_sha256": None}]
    env.stored = _stored("hk1", **{"if": (H1, "https://x/i.json"), "maths": (H1, "https://x/m.json")})
    files = _stages(**{"if": (H1, "https://x/i2.json"), "maths": (H2, "https://x/m.json"), "code": (H1, "https://x/c.json")})
    env.responding = [_resp("hk1", stage_answers=files)]
    report = await enrol.enrol_side_tournament("t1", None, None, DEADLINE, now=BEFORE)
    assert report.rejected_changed_hash == ["hk1"]
    env.update_url.assert_awaited_once_with("t1", "hk1", "if", "https://x/i2.json", None)  # the unchanged stage's url moves
    env.insert.assert_not_awaited()


@pytest.mark.asyncio
async def test_same_hash_new_url_updates_url_only(env):
    env.committed = [{"hotkey": "hk1", "answers_sha256": None}]
    env.stored = _stored("hk1", **{"if": (H1, "https://old.example/a.json")})
    env.responding = [_resp("hk1", url="https://new.example/a.json")]
    report = await enrol.enrol_side_tournament("t1", None, None, DEADLINE, now=BEFORE)
    assert report.unchanged == ["hk1"]
    env.update_url.assert_awaited_once_with("t1", "hk1", "if", "https://new.example/a.json", None)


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

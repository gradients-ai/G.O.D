from datetime import datetime
from datetime import timedelta
from datetime import timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from core.models.tournament_models import TournamentType
from validator.side_tournament import publish
from validator.tournament.models import TournamentParticipant


TID = "cascade_1"
NOW = datetime(2027, 1, 8, tzinfo=timezone.utc)


def _winner(backup_repo=None, training_repo="https://github.com/m/r"):
    return TournamentParticipant(
        tournament_id=TID,
        hotkey="hk1",
        training_repo=training_repo,
        training_commit_hash="c" * 40,
        github_token="tok",
        backup_repo=backup_repo,
    )


@pytest.fixture
def seams(monkeypatch):
    publish._attempted_at.clear()
    m = SimpleNamespace(
        upload=AsyncMock(return_value="https://github.com/org/god-cascade-cascade-1-position-1.git"),
        store=AsyncMock(),
        tournament=SimpleNamespace(tournament_id=TID),
        verdict={"winner_hotkey": "hk1"},
        winner=_winner(),
    )
    monkeypatch.setattr(publish.tournament_sql, "get_latest_completed_tournament", AsyncMock(side_effect=lambda *a: m.tournament))
    monkeypatch.setattr(publish.side_sql, "get_side_final_verdict", AsyncMock(side_effect=lambda *a: m.verdict))
    monkeypatch.setattr(publish.tournament_sql, "get_tournament_participant", AsyncMock(side_effect=lambda *a: m.winner))
    monkeypatch.setattr(publish.tournament_sql, "update_tournament_participant_backup_repo", m.store)
    monkeypatch.setattr(publish.repo_uploader, "upload_tournament_participant_repository", m.upload)
    return m


async def test_the_completed_winner_is_published_with_its_answers_batched(seams):
    config = SimpleNamespace(psql_db=None)
    assert await publish.publish_completed_winner(config, NOW) == seams.upload.return_value
    kwargs = seams.upload.await_args.kwargs
    assert kwargs["tournament_type"] == TournamentType.CASCADE.value and kwargs["position"] == 1
    assert (kwargs["training_repo"], kwargs["commit_hash"]) == ("https://github.com/m/r", "c" * 40)
    assert kwargs["batched_dirs"] == ("answers",) and kwargs["participant_github_token"] == "tok"
    seams.store.assert_awaited_once_with(TID, "hk1", seams.upload.return_value, None)


@pytest.mark.parametrize(
    "change",
    [
        {"tournament": None},
        {"verdict": None},
        {"verdict": {"winner_hotkey": None}},  # the boss holds
        {"winner": _winner(backup_repo="https://github.com/org/x")},  # already published
        {"winner": _winner(training_repo=None)},
    ],
)
async def test_nothing_to_publish_publishes_nothing(seams, change):
    for name, value in change.items():
        setattr(seams, name, value)
    assert await publish.publish_completed_winner(SimpleNamespace(psql_db=None), NOW) is None
    seams.upload.assert_not_awaited()


async def test_a_failed_upload_is_retried_only_after_the_interval(seams):
    seams.upload.return_value = None
    config = SimpleNamespace(psql_db=None)
    await publish.publish_completed_winner(config, NOW)
    await publish.publish_completed_winner(config, NOW + timedelta(seconds=60))
    assert seams.upload.await_count == 1
    await publish.publish_completed_winner(config, NOW + timedelta(seconds=publish.t_cst.WINNER_UPLOAD_RETRY_INTERVAL + 1))
    assert seams.upload.await_count == 2
    seams.store.assert_not_awaited()


async def test_a_failing_lookup_never_raises(seams, monkeypatch):
    monkeypatch.setattr(publish.tournament_sql, "get_latest_completed_tournament", AsyncMock(side_effect=RuntimeError("db")))
    assert await publish.publish_completed_winner(SimpleNamespace(psql_db=None), NOW) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("winner, stored", [("hk1", "hk1"), (None, publish.EMISSION_BURN_HOTKEY)])
async def test_a_played_out_tournament_waits_for_the_sign_off(monkeypatch, winner, stored):
    """The driver records the winner (the boss hotkey when the boss holds or nobody played) and never the COMPLETED
    status: that is the human sign-off's, which is what makes seeds, stage files and task data public."""
    set_winner, set_status = AsyncMock(), AsyncMock()
    monkeypatch.setattr(publish.tournament_sql, "update_tournament_winner_hotkey", set_winner)
    monkeypatch.setattr(publish.tournament_sql, "update_tournament_status", set_status)
    await publish.await_sign_off(TID, winner, None)
    set_winner.assert_awaited_once_with(TID, stored, None)
    set_status.assert_not_awaited()

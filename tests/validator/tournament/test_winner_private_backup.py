"""The winner's repository is copied privately as soon as the winner is decided, before the tournament is completed."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import validator.tournament.tournament_manager as tm
from validator.scoring.constants import EMISSION_BURN_HOTKEY
from validator.tournament.models import TournamentData
from validator.tournament.models import TournamentParticipant
from validator.tournament.models import TournamentStatus
from validator.tournament.models import TournamentType


TID = "tourn_active"
MINER = "5MinerHotkey"
CONFIG = SimpleNamespace(discord_url="https://discord.example/webhook")


def _active(winner: str | None = MINER) -> TournamentData:
    return TournamentData(
        tournament_id=TID, tournament_type=TournamentType.TEXT, status=TournamentStatus.ACTIVE, winner_hotkey=winner
    )


def _winner(backup_repo: str | None = None, training_repo: str | None = "https://github.com/m/r") -> TournamentParticipant:
    return TournamentParticipant(
        tournament_id=TID,
        hotkey=MINER,
        training_repo=training_repo,
        training_commit_hash="abc123",
        backup_repo=backup_repo,
    )


@pytest.fixture
def seams(monkeypatch):
    tm._winner_backup_attempted_at.clear()
    tm._winner_backed_up.clear()
    tm._winner_backup_alerted.clear()
    backup = AsyncMock(return_value="https://github.com/org/god-text-x-position-1.git")
    monkeypatch.setattr(tm, "backup_participant_repository_privately", backup)
    monkeypatch.setattr(tm, "get_active_tournament", AsyncMock(return_value=_active()))
    monkeypatch.setattr(tm, "get_tournament_participant", AsyncMock(return_value=_winner()))
    return backup


async def test_a_decided_winner_is_backed_up_privately_once(seams):
    await tm.backup_decided_tournament_winner(TournamentType.TEXT, None, CONFIG)
    await tm.backup_decided_tournament_winner(TournamentType.TEXT, None, CONFIG)

    seams.assert_awaited_once()
    kwargs = seams.await_args.kwargs
    assert (kwargs["tournament_id"], kwargs["participant_hotkey"], kwargs["commit_hash"], kwargs["position"]) == (
        TID,
        MINER,
        "abc123",
        1,
    )


@pytest.mark.parametrize(
    "tournament, winner",
    [
        pytest.param(None, _winner(), id="no active tournament"),
        pytest.param(_active(winner=None), _winner(), id="winner not decided"),
        pytest.param(_active(winner=EMISSION_BURN_HOTKEY), _winner(), id="boss kept the crown"),
        pytest.param(_active(), _winner(backup_repo="https://github.com/org/b"), id="already public"),
        pytest.param(_active(), _winner(training_repo=None), id="no training repo"),
    ],
)
async def test_nothing_to_back_up_backs_up_nothing(seams, monkeypatch, tournament, winner):
    monkeypatch.setattr(tm, "get_active_tournament", AsyncMock(return_value=tournament))
    monkeypatch.setattr(tm, "get_tournament_participant", AsyncMock(return_value=winner))

    await tm.backup_decided_tournament_winner(TournamentType.TEXT, None, CONFIG)

    seams.assert_not_awaited()


async def test_a_failed_backup_is_not_retried_before_the_interval(seams):
    seams.return_value = None

    await tm.backup_decided_tournament_winner(TournamentType.TEXT, None, CONFIG)
    await tm.backup_decided_tournament_winner(TournamentType.TEXT, None, CONFIG)

    seams.assert_awaited_once()


async def test_a_failing_lookup_never_raises(seams, monkeypatch):
    monkeypatch.setattr(tm, "get_active_tournament", AsyncMock(side_effect=RuntimeError("db down")))

    await tm.backup_decided_tournament_winner(TournamentType.TEXT, None, CONFIG)

    seams.assert_not_awaited()


async def test_the_scheduler_backs_up_the_decided_winner(seams, monkeypatch):
    monkeypatch.setattr(tm, "upload_completed_tournament_winner", AsyncMock())

    await tm.check_and_start_tournament(TournamentType.TEXT, None, CONFIG)

    seams.assert_awaited_once()


async def test_a_failed_backup_alerts_once(seams, monkeypatch):
    seams.return_value = None
    alert = AsyncMock()
    monkeypatch.setattr(tm, "send_to_discord", alert)

    await tm.backup_decided_tournament_winner(TournamentType.TEXT, None, CONFIG)
    tm._winner_backup_attempted_at.clear()
    await tm.backup_decided_tournament_winner(TournamentType.TEXT, None, CONFIG)

    assert seams.await_count == 2
    alert.assert_awaited_once()
    assert TID in alert.await_args.args[1]

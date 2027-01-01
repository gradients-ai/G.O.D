"""TournamentType.CASCADE is run by its own driver: the main tournament loops and the participation-driven emission balance
must ignore it. Weight setting pays it only from its own pool under the Cascade split (tests/validator/scoring/
test_cascade_emissions.py)."""

from unittest.mock import AsyncMock

import pytest

from validator.scoring import emission_balance
from validator.tournament import tournament_manager as tm
from validator.tournament.models import RoundType
from validator.tournament.models import TournamentData
from validator.tournament.models import TournamentRoundData
from validator.tournament.models import TournamentStatus
from validator.tournament.models import TournamentType


class _StopLoop(BaseException):
    """Raised from the patched sleep to end the endless cycle after one pass."""


@pytest.fixture
def one_pass(monkeypatch):
    async def fake_sleep(_seconds):
        raise _StopLoop

    monkeypatch.setattr(tm.asyncio, "sleep", fake_sleep)


def _side(status: TournamentStatus) -> TournamentData:
    return TournamentData(tournament_id="side_1", tournament_type=TournamentType.CASCADE, status=status)


def test_the_type_value():
    assert TournamentType("cascade") is TournamentType.CASCADE


async def test_pending_loop_skips_it(monkeypatch, one_pass):
    populate = AsyncMock()
    monkeypatch.setattr(tm, "get_tournaments_with_status", AsyncMock(return_value=[_side(TournamentStatus.PENDING)]))
    monkeypatch.setattr(tm, "populate_tournament_participants", populate)

    with pytest.raises(_StopLoop):
        await tm.process_pending_tournaments(AsyncMock())

    populate.assert_not_called()


async def test_active_loop_skips_it(monkeypatch, one_pass):
    alert = AsyncMock()
    monkeypatch.setattr(tm, "get_tournaments_with_status", AsyncMock(return_value=[_side(TournamentStatus.ACTIVE)]))
    monkeypatch.setattr(tm, "_alert_if_near_weekly_deadline", alert)

    with pytest.raises(_StopLoop):
        await tm.process_active_tournaments(AsyncMock())

    alert.assert_not_called()


async def test_pending_rounds_loop_skips_it(monkeypatch, one_pass):
    round_data = TournamentRoundData(round_id="r1", tournament_id="side_1", round_number=1, round_type=RoundType.GROUP)
    create_tasks = AsyncMock()
    monkeypatch.setattr(tm, "get_tournament_rounds_with_status", AsyncMock(return_value=[round_data]))
    monkeypatch.setattr(tm, "get_tournament", AsyncMock(return_value=_side(TournamentStatus.ACTIVE)))
    monkeypatch.setattr(tm, "get_tournament_groups", AsyncMock(return_value=[]))
    monkeypatch.setattr(tm, "_create_tournament_tasks", create_tasks)

    with pytest.raises(_StopLoop):
        await tm.process_pending_rounds(AsyncMock())

    create_tasks.assert_not_called()


async def test_scheduling_loop_never_starts_it(monkeypatch):
    started: list[TournamentType] = []

    async def record(tournament_type, _db, _config):
        started.append(tournament_type)

    async def stop(_seconds):
        raise _StopLoop

    monkeypatch.setattr(tm, "check_and_start_tournament", record)
    monkeypatch.setattr(tm.asyncio, "sleep", stop)

    with pytest.raises(_StopLoop):
        await tm.process_tournament_scheduling(AsyncMock())

    assert started
    assert TournamentType.CASCADE not in started


def test_emission_balance_ignores_it():
    assert TournamentType.CASCADE not in emission_balance._TYPES
    assert TournamentType.CASCADE not in emission_balance.fixed_split()
    assert TournamentType.CASCADE not in emission_balance._minimums()

    counts = {TournamentType.TEXT: 10.0, TournamentType.QUANT: 10.0, TournamentType.IMAGE: 10.0}
    base = emission_balance.compute_dynamic_base_weights(counts)
    with_side = emission_balance.compute_dynamic_base_weights({**counts, TournamentType.CASCADE: 1.0})

    assert with_side == base
    assert set(base) == {TournamentType.TEXT, TournamentType.QUANT, TournamentType.IMAGE}
    assert emission_balance.burn_share(with_side) == emission_balance.burn_share(base)


def test_only_the_cascade_split_has_a_cascade_pool():
    assert emission_balance.cascade_split()[TournamentType.CASCADE] > 0
    assert TournamentType.CASCADE not in emission_balance.max_weight_by_type()

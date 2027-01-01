"""Every path that fills advancement slots asks for slots only: a miner with no result in the round never takes one."""

from types import SimpleNamespace

import pytest

import validator.tournament.round_results as rr
from core.models.tournament_models import TournamentType


ORDER = ["A", "B", "C"]


@pytest.fixture
def spy(monkeypatch):
    """Replace the three ordered-hotkey helpers with spies that record the slots_only they were called with."""
    calls: list[tuple[str, bool]] = []

    def _spy(name):
        async def ordered(*_, slots_only=False, **__):
            calls.append((name, slots_only))
            return list(ORDER)

        return ordered

    for name in ("_quant_ordered_hotkeys", "_quant_cumulative_ordered_hotkeys", "planned_round_ordered_hotkeys"):
        monkeypatch.setattr(rr, name, _spy(name))

    async def _none(*_, **__):
        return None

    async def _members(*_, **__):
        return set(ORDER)

    async def _standings(*_, **__):
        return [SimpleNamespace(hotkey=hotkey) for hotkey in ORDER]

    monkeypatch.setattr(rr, "_group_members_of_round", _members)
    monkeypatch.setattr(rr, "get_tournament_tasks", _none)
    monkeypatch.setattr(rr, "round_task_eligible", _none)
    monkeypatch.setattr(rr, "_cumulative_standings", _standings)
    return calls


def _round(number=1):
    return SimpleNamespace(round_id=f"r{number}", round_number=number, tournament_id="t")


def _assert_slots_only(calls):
    assert calls, "no ordered-hotkey helper was called"
    assert all(slots_only for _, slots_only in calls), calls


@pytest.mark.asyncio
async def test_quant_r2_backfill_asks_for_slots_only(spy):
    tournament = SimpleNamespace(tournament_id="t", tournament_type=TournamentType.QUANT)
    await rr.select_round2_entrants(tournament, _round(), set(), psql_db=None)
    _assert_slots_only(spy)


@pytest.mark.asyncio
async def test_planned_r2_backfill_asks_for_slots_only(spy, monkeypatch):
    async def _plays(*_, **__):
        return True

    monkeypatch.setattr(rr, "plays_round_plan", _plays)
    tournament = SimpleNamespace(tournament_id="t", tournament_type=TournamentType.TEXT)
    await rr.select_round2_entrants(tournament, _round(), set(), psql_db=None)
    _assert_slots_only(spy)


@pytest.mark.asyncio
async def test_quant_r1_winners_ask_for_slots_only(spy):
    await rr._get_quant_group_winners(_round(1), [], psql_db=None)
    _assert_slots_only(spy)


@pytest.mark.asyncio
async def test_quant_cumulative_winners_ask_for_slots_only(spy):
    await rr.quant_cumulative_winners("t", _round(2), 2, psql_db=None)
    _assert_slots_only(spy)


@pytest.mark.asyncio
async def test_the_set_advanced_from_round_two_asks_for_slots_only(spy):
    await rr._round_two_advance_set_ordered_hotkeys("t", _round(2), psql_db=None)
    _assert_slots_only(spy)


@pytest.mark.asyncio
async def test_planned_group_winners_ask_for_slots_only(spy):
    await rr.get_planned_group_winners(_round(1), [], TournamentType.TEXT, psql_db=None)
    _assert_slots_only(spy)


@pytest.mark.asyncio
@pytest.mark.parametrize("round_number", [1, 2])
@pytest.mark.parametrize("slots_only", [True, False])
async def test_planned_round_order_forwards_slots_only(monkeypatch, round_number, slots_only):
    calls: list[bool] = []

    async def ordered(*_, slots_only=False, **__):
        calls.append(slots_only)
        return list(ORDER)

    async def _members(*_, **__):
        return set(ORDER)

    async def _none(*_, **__):
        return None

    monkeypatch.setattr(rr, "_quant_ordered_hotkeys", ordered)
    monkeypatch.setattr(rr, "_quant_cumulative_ordered_hotkeys", ordered)
    monkeypatch.setattr(rr, "_group_members_of_round", _members)
    monkeypatch.setattr(rr, "round_task_eligible", _none)

    await rr.planned_round_ordered_hotkeys(_round(round_number), [], TournamentType.TEXT, psql_db=None, slots_only=slots_only)

    assert calls == [slots_only]

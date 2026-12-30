"""Multi-match group standings: average rank, then summed normalised gap, then the most recent round's rank, then hotkey."""

import pytest

import validator.tournament.round_results as rr
from core.models.task_models import TaskType
from validator.scoring.models import MinerResultsText
from validator.tournament.models import GroupMatchStanding
from validator.tournament.models import TournamentTask


ROUND_ID = "round-1"
TASK_IDS = [f"{i}1111111-2222-3333-4444-555555555555" for i in range(4)]
INF = float("inf")


def _result(hotkey, loss, rank=None, rank_metric=None, task_type=TaskType.INSTRUCTTEXTTASK):
    return MinerResultsText(
        hotkey=hotkey,
        test_loss=loss,
        synth_loss=loss,
        is_finetune=True,
        task_type=task_type,
        adjusted_loss=loss,
        rank=rank,
        rank_metric=rank_metric,
    )


def _tasks(count: int, round_id: str = ROUND_ID) -> list[TournamentTask]:
    return [TournamentTask(tournament_id="t", round_id=round_id, task_id=task_id) for task_id in TASK_IDS[:count]]


@pytest.fixture
def wire(monkeypatch):
    """Serve `results_by_task[i]` for task i, already ranked; return the list every built standing lands in."""
    standings: list[GroupMatchStanding] = []

    def _wire(results_by_task):
        async def fake_results(task_id, psql_db):
            return results_by_task[TASK_IDS.index(task_id)]

        def recording_standing(**fields):
            standing = GroupMatchStanding(**fields)
            standings.append(standing)
            return standing

        monkeypatch.setattr(rr, "get_task_results_for_ranking", fake_results)
        monkeypatch.setattr(rr, "calculate_miner_ranking_and_scores", lambda results: results)
        monkeypatch.setattr(rr, "GroupMatchStanding", recording_standing)
        return standings

    return _wire


def _latin_square(hotkeys):
    """Every hotkey takes every place once, so average rank and summed gap tie for all of them."""
    return [
        [_result(hotkey, float((place + shift) % len(hotkeys) + 1)) for place, hotkey in enumerate(hotkeys)]
        for shift in range(len(hotkeys))
    ]


@pytest.mark.asyncio
async def test_equal_average_rank_goes_to_the_smaller_gap(wire):
    # A wins task 0 narrowly and loses task 1 badly; B is the reverse. Both average rank 1.5.
    wire([[_result("A", 1.0), _result("B", 1.1)], [_result("B", 1.0), _result("A", 1.5)]])

    ordered = await rr._quant_ordered_hotkeys(_tasks(2), psql_db=None)

    assert ordered == ["B", "A"]


@pytest.mark.asyncio
async def test_gap_is_normalised_per_task(wire):
    # Raw loss sums favour B (2.2 + 100.0 < 2.0 + 105.0); relative to each task's best A is closer.
    standings = wire([[_result("A", 2.0), _result("B", 2.2)], [_result("B", 100.0), _result("A", 105.0)]])

    ordered = await rr._quant_ordered_hotkeys(_tasks(2), psql_db=None)

    by_hotkey = {standing.hotkey: standing for standing in standings}
    assert by_hotkey["A"].summed_gap == pytest.approx(0.05)
    assert by_hotkey["B"].summed_gap == pytest.approx(0.1)
    assert ordered == ["A", "B"]


@pytest.mark.asyncio
async def test_tie_on_rank_and_gap_goes_to_the_better_rank_in_the_most_recent_round(wire):
    # A latin square over two rounds: every hotkey ties on average rank and summed gap; the last two tasks are round 2.
    hotkeys = ["5A", "5B", "5C", "5D"]
    standings = wire(_latin_square(hotkeys))
    tasks = _tasks(2, "round-1") + [
        TournamentTask(tournament_id="t", round_id="round-2", task_id=task_id) for task_id in TASK_IDS[2:4]
    ]

    ordered = await rr._quant_ordered_hotkeys(tasks, psql_db=None)

    recent = {standing.hotkey: standing.recent_round_rank for standing in standings}
    assert len({standing.summed_gap for standing in standings}) == 1
    assert ordered == sorted(hotkeys, key=lambda hotkey: (recent[hotkey], hotkey))
    assert recent[ordered[0]] < recent[ordered[-1]]


@pytest.mark.asyncio
async def test_full_tie_is_ordered_by_hotkey_the_same_in_every_round(wire):
    hotkeys = ["5D", "5B", "5C", "5A"]
    wire(_latin_square(hotkeys))

    orders = {tuple(await rr._quant_ordered_hotkeys(_tasks(4, f"round-{i}"), psql_db=None)) for i in range(8)}

    assert orders == {("5A", "5B", "5C", "5D")}


@pytest.mark.asyncio
async def test_missed_match_contributes_infinite_gap_and_an_error(wire):
    standings = wire([[_result("A", 1.0), _result("B", 2.0)], [_result("B", 1.0)]])

    ordered = await rr._quant_ordered_hotkeys(_tasks(2), psql_db=None)

    by_hotkey = {standing.hotkey: standing for standing in standings}
    assert by_hotkey["A"].has_error and by_hotkey["A"].summed_gap == INF
    assert by_hotkey["B"].summed_gap == pytest.approx(1.0)
    assert ordered == ["B", "A"]


@pytest.mark.asyncio
async def test_rank_from_the_ranking_function_beats_loss_order(wire):
    # Freeform-style: ranked by effective bytes, so rank disagrees with loss and rank_metric is the effective byte count.
    freeform = TaskType.QUANTFREEFORMTASK
    standings = wire(
        [
            [
                _result("A", 3.0, rank=1, rank_metric=100.0, task_type=freeform),
                _result("B", 1.0, rank=2, rank_metric=150.0, task_type=freeform),
                _result("C", 2.0, rank=3, rank_metric=200.0, task_type=freeform),
            ]
        ]
    )

    ordered = await rr._quant_ordered_hotkeys(_tasks(1), psql_db=None)

    by_hotkey = {standing.hotkey: standing for standing in standings}
    assert ordered == ["A", "B", "C"]
    assert by_hotkey["B"].summed_gap == pytest.approx(0.5)
    assert by_hotkey["C"].summed_gap == pytest.approx(1.0)


@pytest.mark.asyncio
async def test_freeform_effective_bytes_feed_the_match_gap(wire):
    freeform = TaskType.QUANTFREEFORMTASK
    standings = wire(
        [
            [
                _result("A", 1.0, rank=1, rank_metric=1000.0, task_type=freeform),
                _result("B", 1.0, rank=2, rank_metric=1030.0, task_type=freeform),
            ]
        ]
    )

    await rr._quant_ordered_hotkeys(_tasks(1), psql_db=None)

    by_hotkey = {standing.hotkey: standing for standing in standings}
    assert by_hotkey["A"].summed_gap == pytest.approx(0.0)
    assert by_hotkey["B"].summed_gap == pytest.approx(0.03)


@pytest.mark.asyncio
async def test_without_ranks_the_order_is_adjusted_loss_ascending(wire):
    wire([[_result("A", 3.0), _result("B", 1.0), _result("C", 2.0)]])

    ordered = await rr._quant_ordered_hotkeys(_tasks(1), psql_db=None)

    assert ordered == ["B", "C", "A"]


@pytest.mark.asyncio
async def test_partial_ranks_fall_back_to_adjusted_loss(wire):
    wire([[_result("A", 3.0, rank=1), _result("B", 1.0), _result("C", 2.0, rank=2)]])

    ordered = await rr._quant_ordered_hotkeys(_tasks(1), psql_db=None)

    assert ordered == ["B", "C", "A"]


def test_scored_failures_contribute_infinite_gap():
    assert rr._match_gaps({"A": 1.0, "B": INF}, is_higher_better=False) == {"A": 0.0, "B": INF}


def test_all_failed_match_gives_every_competitor_infinite_gap():
    assert rr._match_gaps({"A": INF, "B": INF}, is_higher_better=False) == {"A": INF, "B": INF}


def test_perfect_best_uses_absolute_gap():
    assert rr._match_gaps({"A": 0.0, "B": 0.25}, is_higher_better=False) == {"A": 0.0, "B": 0.25}


def test_higher_is_better_gap_is_measured_down_from_the_max():
    gaps = rr._match_gaps({"A": 4.0, "B": 3.0, "C": -1.0}, is_higher_better=True)

    assert gaps == {"A": 0.0, "B": 0.25, "C": 1.25}
    assert all(gap >= 0 for gap in gaps.values())



@pytest.mark.asyncio
async def test_a_member_with_no_result_takes_no_slot(wire):
    # C is in the cohort but has no valid result on either task: it ranks last, and is left out of the slots.
    wire([[_result("A", 1.0), _result("B", 2.0)], [_result("B", 1.0), _result("A", 2.0)]])
    cohort = {"A", "B", "C"}

    ranked = await rr._quant_ordered_hotkeys(_tasks(2), psql_db=None, cohort=cohort)
    slots = await rr._quant_ordered_hotkeys(_tasks(2), psql_db=None, cohort=cohort, slots_only=True)

    assert ranked[-1] == "C"
    assert slots == ranked[:-1]


@pytest.mark.asyncio
async def test_a_member_with_a_result_on_one_task_of_the_round_keeps_its_slot(wire):
    wire([[_result("A", 1.0), _result("B", 2.0)], [_result("A", 1.0)]])

    slots = await rr._quant_ordered_hotkeys(_tasks(2), psql_db=None, cohort={"A", "B"}, slots_only=True)

    assert slots == ["A", "B"]


@pytest.mark.asyncio
async def test_a_member_with_no_result_in_the_latest_round_takes_no_slot(wire):
    # B played round 1 but has no result on round 2's task.
    wire([[_result("B", 1.0), _result("A", 2.0)], [_result("A", 1.0)]])
    tasks = _tasks(1, "round-1") + [TournamentTask(tournament_id="t", round_id="round-2", task_id=TASK_IDS[1])]

    slots = await rr._quant_ordered_hotkeys(tasks, psql_db=None, cohort={"A", "B"}, slots_only=True)

    assert slots == ["A"]


@pytest.mark.asyncio
async def test_a_latest_round_with_no_scored_task_filters_nobody(wire):
    wire([[_result("B", 1.0), _result("A", 2.0)], []])
    tasks = _tasks(1, "round-1") + [TournamentTask(tournament_id="t", round_id="round-2", task_id=TASK_IDS[1])]

    slots = await rr._quant_ordered_hotkeys(tasks, psql_db=None, cohort={"A", "B"}, slots_only=True)

    assert slots == ["B", "A"]


@pytest.mark.asyncio
async def test_a_latest_round_scored_only_for_others_still_filters(wire):
    # Round 2's task has a result only from a hotkey outside the cohort (the boss): the round was scored, so cohort
    # members with no result on it take no slot.
    wire([[_result("B", 1.0), _result("A", 2.0)], [_result("BOSS", 1.0)]])
    tasks = _tasks(1, "round-1") + [TournamentTask(tournament_id="t", round_id="round-2", task_id=TASK_IDS[1])]

    slots = await rr._quant_ordered_hotkeys(tasks, psql_db=None, cohort={"A", "B"}, slots_only=True)

    assert slots == []


@pytest.mark.asyncio
async def test_a_compression_scored_fail_takes_no_slot(wire):
    # F's scored fail (adjusted_loss inf) ranks it, ahead of Z with nothing, but it is no result: neither takes a slot.
    wire([[_result("A", 1.0), _result("F", INF)]])
    cohort = {"A", "F", "Z"}

    ranked = await rr._quant_ordered_hotkeys(_tasks(1), psql_db=None, cohort=cohort)
    slots = await rr._quant_ordered_hotkeys(_tasks(1), psql_db=None, cohort=cohort, slots_only=True)

    assert ranked == ["A", "F", "Z"]
    assert slots == ["A"]


@pytest.mark.asyncio
async def test_a_scored_fail_on_one_task_of_the_round_keeps_the_slot_of_a_valid_result(wire):
    wire([[_result("A", 1.0), _result("F", INF)], [_result("F", 1.0), _result("A", 2.0)]])

    slots = await rr._quant_ordered_hotkeys(_tasks(2), psql_db=None, cohort={"A", "F"}, slots_only=True)

    assert sorted(slots) == ["A", "F"]


@pytest.mark.asyncio
async def test_a_round_where_every_entry_scored_failed_fills_no_slot(wire):
    # Round 2 was scored, but only with scored fails: nobody has a valid result on it, so nobody advances from it.
    wire([[_result("B", 1.0), _result("A", 2.0)], [_result("A", INF), _result("B", INF)]])
    tasks = _tasks(1, "round-1") + [TournamentTask(tournament_id="t", round_id="round-2", task_id=TASK_IDS[1])]

    slots = await rr._quant_ordered_hotkeys(tasks, psql_db=None, cohort={"A", "B"}, slots_only=True)

    assert slots == []

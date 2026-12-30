"""The stored head-to-heads against the boss of the miners in 2nd and 3rd place (boss_head_to_heads.py), and the one reading
of the head-to-heads the crown shares with them (round_results.challenger_head_to_heads).

Driven over the in-memory tournaments of the crown tests: the quant one (test_quant_boss_crown_rule.Tournament) and the
planned image one (test_image_boss_round_crown.Cup). Only the database layer is faked.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import validator.tournament.affine_tasks as affine_tasks
import validator.tournament.boss_head_to_heads as bh
import validator.tournament.round_results as rr
import validator.tournament.tournament_manager as tm
from core.models.task_models import TaskType
from tests.validator.tournament import test_image_boss_round_crown as image_crown
from tests.validator.tournament import test_quant_boss_crown_rule as quant_crown
from validator.scoring.constants import EMISSION_BURN_HOTKEY
from validator.tournament.crown import HeadToHeadOutcome
from validator.tournament.crown import crown_verdict
from validator.tournament.models import BossComparison
from validator.tournament.models import BossHeadToHeadRecord
from validator.tournament.models import RoundType
from validator.tournament.models import TournamentData
from validator.tournament.models import TournamentRoundData
from validator.tournament.models import TournamentTask
from validator.tournament.models import TournamentType


BOSS = EMISSION_BURN_HOTKEY
CHALLENGER = quant_crown.CHALLENGER
THIRD = "5Third"
TID = quant_crown.TID
TASK_IDS = quant_crown.TASK_IDS
ROUND_TASK_IDS, BOSS_ROUND_TASK_IDS = TASK_IDS[:3], TASK_IDS[3:]

WIN, SMALLER, LARGER, BEYOND = quant_crown.WIN, quant_crown.SMALLER, quant_crown.LARGER, quant_crown.BEYOND
OUTCOME = {
    WIN: HeadToHeadOutcome.WIN,
    SMALLER: HeadToHeadOutcome.WITHIN_SMALLER,
    LARGER: HeadToHeadOutcome.WITHIN_LARGER,
    BEYOND: HeadToHeadOutcome.BEYOND,
}

QUANT = TournamentData(tournament_id=TID, tournament_type=TournamentType.QUANT)


@pytest.fixture(autouse=True)
def _no_affine_task(monkeypatch):
    """No task is an Affine task unless a test says so (the real lookup needs the database)."""
    monkeypatch.setattr(bh, "is_affine_task", AsyncMock(return_value=False))


def _rounds(boss_round: bool = True) -> list[TournamentRoundData]:
    rounds = [
        TournamentRoundData(round_id=f"r{n}", tournament_id=TID, round_number=n, round_type=RoundType.GROUP)
        for n in (1, 2, 3)
    ]
    if boss_round:
        rounds.append(
            TournamentRoundData(
                round_id="boss", tournament_id=TID, round_number=4, round_type=RoundType.KNOCKOUT, is_final_round=True
            )
        )
    return rounds


class Stored:
    """The tournament_boss_head_to_heads table, in memory."""

    def __init__(self, monkeypatch) -> None:
        self.rows: list[BossHeadToHeadRecord] = []
        self.stores = 0

        async def get(_tid, _db):
            return list(self.rows)

        async def store(_tid, records, _db):
            self.stores += 1
            self.rows.extend(records)

        monkeypatch.setattr(bh, "get_boss_head_to_heads", get)
        monkeypatch.setattr(bh, "store_boss_head_to_heads", store)

    def of(self, hotkey: str) -> list[tuple[str, int, HeadToHeadOutcome]]:
        return [(row.task_id, row.round_number, row.outcome) for row in self.rows if row.hotkey == hotkey]


async def _quant(monkeypatch, outcomes: list[str | None], boss_round: bool = True) -> quant_crown.Tournament:
    """A quant tournament whose boss round has been resolved, with the recorder's own reads pointed at it."""
    tournament = quant_crown.Tournament(monkeypatch, outcomes)
    tournament.winner = await tournament.run()
    rounds = _rounds(boss_round)
    monkeypatch.setattr(rr, "get_tournament_rounds", AsyncMock(return_value=rounds))
    monkeypatch.setattr(bh, "get_tournament_rounds", AsyncMock(return_value=rounds))
    monkeypatch.setattr(
        bh, "get_tournament_tasks", AsyncMock(side_effect=lambda round_id, _db: tournament.round_tasks.get(round_id, []))
    )
    monkeypatch.setattr(bh, "get_tournament", AsyncMock(return_value=QUANT))
    return tournament


def _add_third(tournament: quant_crown.Tournament, outcomes: list[str]) -> None:
    """Give a third miner a result on the tasks of rounds 1-3 (freeform, fixed, freeform)."""
    for task_id, kind, outcome in zip(ROUND_TASK_IDS, quant_crown.KINDS, outcomes):
        if kind == quant_crown.FREEFORM:
            total_bytes = {WIN: 96_000, SMALLER: 99_000, LARGER: 100_000, BEYOND: 101_001}[outcome]
            tournament.results[task_id].append(quant_crown._freeform(THIRD, total_bytes))
            continue
        loss = {WIN: 0.9, SMALLER: 0.995, LARGER: 1.0, BEYOND: 1.1}[outcome]
        tournament.results[task_id].append(quant_crown._fixed(THIRD, loss))
        tournament.vectors[(task_id, THIRD)] = [loss] * quant_crown.ROWS


QUANT_CASES = [
    [WIN] * 7,
    [WIN] * 6 + [SMALLER],
    [WIN] * 6 + [BEYOND],
    [SMALLER, WIN, LARGER] + [WIN] * 4,
    [LARGER, WIN, LARGER] + [WIN] * 4,
    [WIN] * 4 + [SMALLER, SMALLER, SMALLER],
    [BEYOND, LARGER, SMALLER, WIN, BEYOND, LARGER, SMALLER],
    [WIN] * 6 + [None],
]


class TestTheCrownAndTheStoredOutcomesAreOneReading:
    @pytest.mark.parametrize("outcomes", QUANT_CASES)
    async def test_quant(self, monkeypatch, outcomes):
        seen = []
        real = rr.challenger_head_to_heads

        async def spy(*args):
            seen.append(await real(*args))
            return seen[-1]

        monkeypatch.setattr(rr, "challenger_head_to_heads", spy)
        tournament = await _quant(monkeypatch, outcomes)

        again = await real(QUANT, CHALLENGER, tournament.round_tasks.get("boss", []), None)

        assert len(seen) == 1, "the crown is decided on challenger_head_to_heads"
        assert again == seen[0]
        expected = [OUTCOME[outcome] for outcome in outcomes if outcome is not None]
        assert [head_to_head.outcome for head_to_head in again.decided] == expected
        assert [head_to_head.task_id for head_to_head in again.rounds] == ROUND_TASK_IDS
        assert crown_verdict(again.decided).crowned == (tournament.winner == CHALLENGER)

    async def test_quant_boss_side_seed_failure_is_a_win_in_both(self, monkeypatch):
        tournament = quant_crown.Tournament(monkeypatch, [WIN] * 6 + [BEYOND])
        tournament.boss_side_failures.add(TASK_IDS[6])
        winner = await tournament.run()

        head_to_heads = await rr.challenger_head_to_heads(QUANT, CHALLENGER, tournament.round_tasks["boss"], None)

        assert winner == CHALLENGER
        assert head_to_heads.boss_round[-1].outcome == HeadToHeadOutcome.WIN
        assert crown_verdict(head_to_heads.decided).crowned

    @pytest.mark.parametrize("scores, crowned", image_crown.VERDICT_CASES)
    async def test_image(self, monkeypatch, scores, crowned):
        cup = image_crown.Cup(monkeypatch)
        cup.play(scores)

        outcome = await cup.knockout()
        head_to_heads = await rr.challenger_head_to_heads(
            cup.tournament, image_crown.CONTENDER, cup.rows(cup.boss_round), None
        )

        assert outcome.winners == ([image_crown.CONTENDER] if crowned else [BOSS])
        assert head_to_heads.faulted_task_ids == []
        assert len(head_to_heads.rounds) == 3 and len(head_to_heads.boss_round) == 4
        assert crown_verdict(head_to_heads.decided).crowned == crowned
        # The persisted boss-round winners are the stored reading's boss-round outcomes.
        persisted = {row["task_id"]: row["winner_hotkey"] for row in cup.persisted}
        assert persisted == {
            head_to_head.task_id: image_crown.CONTENDER if head_to_head.is_win else BOSS
            for head_to_head in head_to_heads.boss_round
        }

    async def test_an_image_fault_is_named_not_raised(self, monkeypatch):
        cup = image_crown.Cup(monkeypatch)
        round_ids, boss_ids = cup.play([image_crown.CLEAR_WIN] * 7)
        cup.losses[round_ids[1]] = {BOSS: None, image_crown.CONTENDER: None}
        cup.losses[boss_ids[3]] = {BOSS: None, image_crown.CONTENDER: None}

        head_to_heads = await rr.challenger_head_to_heads(
            cup.tournament, image_crown.CONTENDER, cup.rows(cup.boss_round), None
        )

        assert head_to_heads.faulted_task_ids == [round_ids[1], boss_ids[3]]
        assert len(head_to_heads.decided) == 5
        with pytest.raises(rr.CrownEvaluationFault):
            head_to_heads.raise_on_fault()
        with pytest.raises(rr.CrownEvaluationFault):
            await rr.round_head_to_heads(cup.tournament, image_crown.CONTENDER, None)


class TestRecording:
    async def test_the_boss_kept_the_crown_after_a_boss_round(self, monkeypatch):
        outcomes = [WIN, SMALLER, WIN, BEYOND, WIN, LARGER, WIN]
        tournament = await _quant(monkeypatch, outcomes)
        _add_third(tournament, [LARGER, WIN, BEYOND])
        stored = Stored(monkeypatch)

        await bh.record_boss_head_to_heads(TID, CHALLENGER, THIRD, None)

        assert tournament.winner == BOSS
        assert stored.of(CHALLENGER) == [
            (task_id, min(index + 1, 4), OUTCOME[outcome])
            for index, (task_id, outcome) in enumerate(zip(TASK_IDS, outcomes))
        ]
        assert stored.of(THIRD) == [
            (ROUND_TASK_IDS[0], 1, HeadToHeadOutcome.WITHIN_LARGER),
            (ROUND_TASK_IDS[1], 2, HeadToHeadOutcome.WIN),
            (ROUND_TASK_IDS[2], 3, HeadToHeadOutcome.BEYOND),
        ]
        assert {row.final_position for row in stored.rows if row.hotkey == CHALLENGER} == {2}
        assert {row.final_position for row in stored.rows if row.hotkey == THIRD} == {3}

    async def test_an_early_stop_stores_the_three_round_tasks_only(self, monkeypatch):
        tournament = await _quant(monkeypatch, [WIN, BEYOND, WIN, None, None, None, None], boss_round=False)
        _add_third(tournament, [WIN, WIN, WIN])
        stored = Stored(monkeypatch)

        await bh.record_boss_head_to_heads(TID, CHALLENGER, THIRD, None)

        assert stored.of(CHALLENGER) == [
            (ROUND_TASK_IDS[0], 1, HeadToHeadOutcome.WIN),
            (ROUND_TASK_IDS[1], 2, HeadToHeadOutcome.BEYOND),
            (ROUND_TASK_IDS[2], 3, HeadToHeadOutcome.WIN),
        ]
        assert [outcome for _, _, outcome in stored.of(THIRD)] == [HeadToHeadOutcome.WIN] * 3

    async def test_a_boss_round_task_that_was_never_created_has_no_row(self, monkeypatch):
        await _quant(monkeypatch, [WIN] * 6 + [None])
        stored = Stored(monkeypatch)

        await bh.record_boss_head_to_heads(TID, CHALLENGER, None, None)

        assert [task_id for task_id, _, _ in stored.of(CHALLENGER)] == TASK_IDS[:6]

    async def test_a_crown_stores_nothing_for_the_old_boss_and_thirds_rounds_against_it(self, monkeypatch):
        tournament = await _quant(monkeypatch, [WIN] * 7)
        _add_third(tournament, [SMALLER, WIN, WIN])
        stored = Stored(monkeypatch)

        await bh.record_boss_head_to_heads(TID, BOSS, THIRD, None)

        assert tournament.winner == CHALLENGER
        assert {row.hotkey for row in stored.rows} == {THIRD}
        assert [outcome for _, _, outcome in stored.of(THIRD)] == [
            HeadToHeadOutcome.WITHIN_SMALLER,
            HeadToHeadOutcome.WIN,
            HeadToHeadOutcome.WIN,
        ]

    async def test_third_place_never_gets_boss_round_rows(self, monkeypatch):
        tournament = await _quant(monkeypatch, [WIN] * 6 + [BEYOND])
        _add_third(tournament, [WIN, WIN, WIN])
        stored = Stored(monkeypatch)

        await bh.record_boss_head_to_heads(TID, CHALLENGER, THIRD, None)

        assert [round_number for _, round_number, _ in stored.of(THIRD)] == [1, 2, 3]

    async def test_a_second_place_that_did_not_play_the_boss_round_has_round_rows_only(self, monkeypatch):
        tournament = await _quant(monkeypatch, [WIN] * 6 + [BEYOND])
        _add_third(tournament, [WIN, LARGER, WIN])  # promoted to 2nd, e.g. after the challenger was disqualified
        stored = Stored(monkeypatch)

        await bh.record_boss_head_to_heads(TID, THIRD, None, None)

        assert [(round_number, outcome) for _, round_number, outcome in stored.of(THIRD)] == [
            (1, HeadToHeadOutcome.WIN),
            (2, HeadToHeadOutcome.WITHIN_LARGER),
            (3, HeadToHeadOutcome.WIN),
        ]

    async def test_stored_rows_are_never_recomputed(self, monkeypatch):
        tournament = await _quant(monkeypatch, [WIN] * 6 + [BEYOND])
        _add_third(tournament, [WIN, WIN, WIN])
        stored = Stored(monkeypatch)

        await bh.record_boss_head_to_heads(TID, CHALLENGER, THIRD, None)
        first = list(stored.rows)
        recompute = AsyncMock(side_effect=AssertionError("recomputed"))
        monkeypatch.setattr(bh, "challenger_head_to_heads", recompute)
        await bh.record_boss_head_to_heads(TID, CHALLENGER, THIRD, None)

        assert stored.rows == first and stored.stores == 1
        recompute.assert_not_awaited()

    async def test_a_place_without_rows_is_filled_by_a_later_call(self, monkeypatch):
        tournament = await _quant(monkeypatch, [WIN] * 6 + [BEYOND])
        _add_third(tournament, [WIN, WIN, WIN])
        stored = Stored(monkeypatch)

        await bh.record_boss_head_to_heads(TID, CHALLENGER, None, None)
        second_rows = list(stored.of(CHALLENGER))
        await bh.record_boss_head_to_heads(TID, CHALLENGER, THIRD, None)

        assert stored.of(CHALLENGER) == second_rows
        assert [outcome for _, _, outcome in stored.of(THIRD)] == [HeadToHeadOutcome.WIN] * 3

    async def test_a_tournament_that_does_not_play_the_round_plan_stores_nothing(self, monkeypatch):
        await _quant(monkeypatch, [WIN] * 7)
        stored = Stored(monkeypatch)
        monkeypatch.setattr(bh, "plays_round_plan", AsyncMock(return_value=False))

        await bh.record_boss_head_to_heads(TID, CHALLENGER, THIRD, None)

        assert stored.rows == [] and stored.stores == 0

    async def test_no_paid_contender_stores_nothing(self, monkeypatch):
        await _quant(monkeypatch, [WIN] * 7)
        stored = Stored(monkeypatch)

        await bh.record_boss_head_to_heads(TID, BOSS, None, None)
        await bh.record_boss_head_to_heads(TID, None, None, None)

        assert stored.rows == [] and stored.stores == 0

    async def test_an_image_task_with_an_evaluation_fault_has_no_row(self, monkeypatch):
        cup = image_crown.Cup(monkeypatch)
        round_ids, boss_ids = cup.play([image_crown.CLEAR_WIN, image_crown.CLEAR_WIN, image_crown.BEYOND] + [image_crown.WIN] * 4)
        cup.losses[round_ids[0]] = {BOSS: None, image_crown.CONTENDER: None}
        stored = Stored(monkeypatch)
        monkeypatch.setattr(bh, "get_tournament", AsyncMock(return_value=cup.tournament))
        monkeypatch.setattr(bh, "get_tournament_rounds", AsyncMock(return_value=list(cup.rounds)))
        monkeypatch.setattr(bh, "get_tournament_tasks", AsyncMock(side_effect=lambda round_id, _db: cup.rows_of(round_id)))
        cup.rows_of = lambda round_id: [row for row in cup.registry if row.round_id == round_id]

        await bh.record_boss_head_to_heads(image_crown.TID, image_crown.CONTENDER, None, None)

        assert stored.of(image_crown.CONTENDER) == [
            (round_ids[1], 2, HeadToHeadOutcome.WIN),
            (round_ids[2], 3, HeadToHeadOutcome.BEYOND),
            *[(task_id, 4, HeadToHeadOutcome.WIN) for task_id in boss_ids],
        ]


class TestRecordingNeverRaises:
    async def test_the_stored_rows_cannot_be_read(self, monkeypatch):
        await _quant(monkeypatch, [WIN] * 7)
        stored = Stored(monkeypatch)
        monkeypatch.setattr(bh, "get_boss_head_to_heads", AsyncMock(side_effect=RuntimeError("no table")))

        await bh.record_boss_head_to_heads(TID, CHALLENGER, THIRD, None)

        assert stored.stores == 0

    async def test_the_rows_cannot_be_stored(self, monkeypatch):
        await _quant(monkeypatch, [WIN] * 7)
        Stored(monkeypatch)
        monkeypatch.setattr(bh, "store_boss_head_to_heads", AsyncMock(side_effect=RuntimeError("no table")))

        await bh.record_boss_head_to_heads(TID, CHALLENGER, None, None)

    async def test_no_database_at_all(self):
        await bh.record_boss_head_to_heads(TID, CHALLENGER, THIRD, None)

    async def test_one_place_that_cannot_be_read_does_not_cost_the_other_its_rows(self, monkeypatch):
        tournament = await _quant(monkeypatch, [WIN] * 6 + [BEYOND])
        _add_third(tournament, [WIN, WIN, WIN])
        stored = Stored(monkeypatch)
        real = rr.challenger_head_to_heads

        async def faulty(tournament_data, hotkey, boss_round_tasks, psql_db):
            if hotkey == CHALLENGER:
                raise ValueError("round 2 holds 0 task(s)")
            return await real(tournament_data, hotkey, boss_round_tasks, psql_db)

        monkeypatch.setattr(bh, "challenger_head_to_heads", faulty)

        await bh.record_boss_head_to_heads(TID, CHALLENGER, THIRD, None)

        assert stored.of(CHALLENGER) == []
        assert [outcome for _, _, outcome in stored.of(THIRD)] == [HeadToHeadOutcome.WIN] * 3


class TestCompletionRecordsTheHeadToHeads:
    """tournament_manager stores the head-to-heads with the placements, whoever holds the crown."""

    @pytest.fixture
    def cup(self, monkeypatch):
        cup = image_crown.Cup(monkeypatch)
        cup.recorded = AsyncMock()
        monkeypatch.setattr(tm, "record_boss_head_to_heads", cup.recorded)
        return cup

    async def test_the_boss_kept_the_crown(self, cup):
        cup.play([image_crown.CLEAR_WIN] * 5 + [image_crown.LEVEL, image_crown.LIMIT])

        await cup.advance(cup.boss_round)

        assert cup.placements == [(image_crown.TID, BOSS, image_crown.CONTENDER, image_crown.RUNNER_UP)]
        cup.recorded.assert_awaited_once_with(
            image_crown.TID, image_crown.CONTENDER, image_crown.RUNNER_UP, None, winner=BOSS, prize_excluded=[], discord_url=None
        )

    async def test_the_challenger_took_the_crown(self, cup):
        cup.play([image_crown.CLEAR_WIN] * 7)

        await cup.advance(cup.boss_round)

        assert cup.placements == [(image_crown.TID, image_crown.CONTENDER, BOSS, image_crown.RUNNER_UP)]
        cup.recorded.assert_awaited_once_with(
            image_crown.TID,
            BOSS,
            image_crown.RUNNER_UP,
            None,
            winner=image_crown.CONTENDER,
            prize_excluded=[],
            discord_url=None,
        )

    async def test_the_early_stop_after_round_three(self, cup):
        cup.play_rounds([image_crown.BEYOND] * 3)

        await cup.advance(cup.round_three)

        assert cup.placements == [(image_crown.TID, BOSS, image_crown.CONTENDER, image_crown.RUNNER_UP)]
        cup.recorded.assert_awaited_once_with(
            image_crown.TID, image_crown.CONTENDER, image_crown.RUNNER_UP, None, winner=BOSS, discord_url=None
        )
        # Without a boss round the boss keeps the crown: the burn hotkey is 1st and never takes the Affine task prize.
        assert cup.recorded.await_args.kwargs["winner"] == EMISSION_BURN_HOTKEY

    async def test_a_tournament_without_the_round_plan_records_nothing(self, monkeypatch):
        cup = image_crown.Cup(monkeypatch, planned=False)
        cup.recorded = AsyncMock()
        monkeypatch.setattr(tm, "record_boss_head_to_heads", cup.recorded)
        cup.play([image_crown.CLEAR_WIN] * 7)

        await cup.advance(cup.boss_round)

        cup.recorded.assert_not_awaited()


# The round-2 task (fixed track, scored on adjusted loss) stands in for an Affine task.
AFFINE = ROUND_TASK_IDS[1]
OUTSIDER = "5Outsider"


def _affine_tasks(monkeypatch, task_ids: set[str] = frozenset({AFFINE})) -> None:
    monkeypatch.setattr(bh, "is_affine_task", AsyncMock(side_effect=lambda task_id, _db: task_id in task_ids))


def _row(stored: Stored, hotkey: str, task_id: str = AFFINE) -> BossHeadToHeadRecord:
    return next(row for row in stored.rows if row.hotkey == hotkey and row.task_id == task_id)


def _top_scorers(stored: Stored) -> list[tuple[str, int | None]]:
    return [(row.hotkey, row.final_position) for row in stored.rows if row.affine_top_scorer]


class TestTheAffineTaskFlag:
    async def test_set_from_the_affine_grpo_build_record(self, monkeypatch):
        tournament = await _quant(monkeypatch, [WIN] * 6 + [BEYOND])
        _add_third(tournament, [WIN, WIN, WIN])
        stored = Stored(monkeypatch)
        builds = AsyncMock(side_effect=lambda task_id, _db: object() if str(task_id) == AFFINE else None)
        monkeypatch.setattr(affine_tasks, "get_affine_grpo_task_build", builds)
        monkeypatch.setattr(bh, "is_affine_task", affine_tasks.is_affine_task)

        await bh.record_boss_head_to_heads(TID, CHALLENGER, THIRD, None, winner=BOSS)

        assert {(row.hotkey, row.task_id) for row in stored.rows if row.is_affine_task} == {(CHALLENGER, AFFINE), (THIRD, AFFINE)}

    async def test_a_lookup_that_fails_stores_nothing_and_the_next_call_decides(self, monkeypatch):
        tournament = await _quant(monkeypatch, [WIN] * 6 + [BEYOND])
        _add_third(tournament, [WIN, WIN, WIN])
        stored = Stored(monkeypatch)
        monkeypatch.setattr(bh, "is_affine_task", AsyncMock(side_effect=RuntimeError("no table")))

        await bh.record_boss_head_to_heads(TID, CHALLENGER, THIRD, None, winner=BOSS)

        assert stored.rows == [] and stored.stores == 0
        _affine_tasks(monkeypatch)
        await bh.record_boss_head_to_heads(TID, CHALLENGER, THIRD, None, winner=BOSS)
        assert len(stored.rows) == 10 and _top_scorers(stored) == [(CHALLENGER, 2)]

    async def test_is_affine_task_reads_the_build_record(self, monkeypatch):
        builds = AsyncMock(side_effect=lambda task_id, _db: object() if str(task_id) == AFFINE else None)
        monkeypatch.setattr(affine_tasks, "get_affine_grpo_task_build", builds)

        assert await affine_tasks.is_affine_task(AFFINE, None) is True
        assert await affine_tasks.is_affine_task(ROUND_TASK_IDS[0], None) is False


class TestTheAffineTaskTopScorer:
    async def test_a_tie_on_the_best_score_goes_to_the_better_place(self, monkeypatch):
        tournament = await _quant(monkeypatch, [WIN] * 6 + [BEYOND])
        _add_third(tournament, [WIN, WIN, WIN])  # the same loss as 2nd on the Affine task
        _affine_tasks(monkeypatch)
        stored = Stored(monkeypatch)

        await bh.record_boss_head_to_heads(TID, CHALLENGER, THIRD, None, winner=BOSS)

        assert _top_scorers(stored) == [(CHALLENGER, 2)]
        assert _row(stored, CHALLENGER).wins_affine_prize

    async def test_third_place_with_the_best_score(self, monkeypatch):
        tournament = await _quant(monkeypatch, [WIN, SMALLER, WIN, WIN, WIN, WIN, BEYOND])
        _add_third(tournament, [LARGER, WIN, BEYOND])
        _affine_tasks(monkeypatch)
        stored = Stored(monkeypatch)

        await bh.record_boss_head_to_heads(TID, CHALLENGER, THIRD, None, winner=BOSS)

        assert _top_scorers(stored) == [(THIRD, 3)]
        assert _row(stored, CHALLENGER).is_affine_task and not _row(stored, CHALLENGER).affine_top_scorer

    async def test_the_top_scorer_in_first_gets_no_row(self, monkeypatch):
        tournament = await _quant(monkeypatch, [WIN] * 7)
        _add_third(tournament, [WIN, SMALLER, WIN])
        _affine_tasks(monkeypatch)
        stored = Stored(monkeypatch)

        await bh.record_boss_head_to_heads(TID, BOSS, THIRD, None, winner=CHALLENGER)

        assert _top_scorers(stored) == []
        assert {row.hotkey for row in stored.rows} == {THIRD}

    async def test_a_miner_outside_the_top_three_gets_a_row_of_its_own(self, monkeypatch):
        tournament = await _quant(monkeypatch, [WIN] * 6 + [BEYOND])
        _add_third(tournament, [WIN, WIN, WIN])
        tournament.results[AFFINE].append(quant_crown._fixed(OUTSIDER, 0.8))
        _affine_tasks(monkeypatch)
        comparisons = AsyncMock(return_value=[BossComparison(hotkey=OUTSIDER, outcome="win")])
        monkeypatch.setattr(bh, "round_task_boss_comparisons", comparisons)
        monkeypatch.setattr(bh, "get_task", AsyncMock(return_value=object()))
        stored = Stored(monkeypatch)

        await bh.record_boss_head_to_heads(TID, CHALLENGER, THIRD, None, winner=BOSS)

        assert _row(stored, OUTSIDER) == BossHeadToHeadRecord(
            hotkey=OUTSIDER,
            final_position=None,
            task_id=AFFINE,
            round_number=2,
            outcome=HeadToHeadOutcome.WIN,
            is_affine_task=True,
            affine_top_scorer=True,
        )
        assert _top_scorers(stored) == [(OUTSIDER, None)]
        assert comparisons.await_args.args[1] == AFFINE and comparisons.await_args.args[3] == [OUTSIDER]

    async def test_the_round_three_affine_task_with_four_entrants_gives_the_prize_to_a_scorer_outside_the_top_three(
        self, monkeypatch
    ):
        affine = ROUND_TASK_IDS[2]
        tournament = await _quant(monkeypatch, [WIN] * 6 + [BEYOND])
        _add_third(tournament, [WIN, WIN, WIN])
        # The round's task is a fixed-track one here, so every entrant has an adjusted loss to rank on.
        tournament.kinds[affine] = quant_crown.FIXED
        losses = {BOSS: 1.0, CHALLENGER: 0.9, THIRD: 0.9, OUTSIDER: 0.8}
        tournament.results[affine] = [quant_crown._fixed(hotkey, loss) for hotkey, loss in losses.items()]
        tournament.vectors.update({(affine, hotkey): [loss] * quant_crown.ROWS for hotkey, loss in losses.items()})
        tournament.statuses[affine][OUTSIDER] = quant_crown.SUCCESS
        _affine_tasks(monkeypatch, {affine})
        comparisons = AsyncMock(return_value=[BossComparison(hotkey=OUTSIDER, outcome="win")])
        monkeypatch.setattr(bh, "round_task_boss_comparisons", comparisons)
        monkeypatch.setattr(bh, "get_task", AsyncMock(return_value=object()))
        stored = Stored(monkeypatch)

        assert await rr.task_top_scorers(tournament.round_tasks["r3"][0], None) == [OUTSIDER]
        await bh.record_boss_head_to_heads(TID, CHALLENGER, THIRD, None, winner=BOSS)

        assert _row(stored, OUTSIDER, affine) == BossHeadToHeadRecord(
            hotkey=OUTSIDER,
            final_position=None,
            task_id=affine,
            round_number=3,
            outcome=HeadToHeadOutcome.WIN,
            is_affine_task=True,
            affine_top_scorer=True,
        )
        assert _top_scorers(stored) == [(OUTSIDER, None)]
        assert _row(stored, CHALLENGER, affine).is_affine_task and not _row(stored, CHALLENGER, affine).affine_top_scorer

    async def test_an_excluded_miner_never_takes_it(self, monkeypatch):
        tournament = await _quant(monkeypatch, [WIN] * 6 + [BEYOND])
        _add_third(tournament, [WIN, WIN, WIN])
        tournament.results[AFFINE].append(quant_crown._fixed(OUTSIDER, 0.8))
        _affine_tasks(monkeypatch)
        stored = Stored(monkeypatch)

        await bh.record_boss_head_to_heads(TID, CHALLENGER, THIRD, None, winner=BOSS, prize_excluded=[OUTSIDER])

        assert _top_scorers(stored) == [(CHALLENGER, 2)]

    async def test_the_boss_is_never_the_top_scorer(self, monkeypatch):
        tournament = await _quant(monkeypatch, [WIN, SMALLER, WIN, WIN, WIN, WIN, BEYOND])
        tournament.results[AFFINE] = [quant_crown._fixed(BOSS, 0.5), quant_crown._fixed(CHALLENGER, 0.995)]

        assert await rr.task_top_scorers(tournament.round_tasks["r2"][0], None) == [CHALLENGER]

    async def test_a_top_scorer_that_cannot_be_read_stores_nothing_and_the_next_call_decides(self, monkeypatch):
        tournament = await _quant(monkeypatch, [WIN] * 6 + [BEYOND])
        _add_third(tournament, [WIN, WIN, WIN])
        _affine_tasks(monkeypatch)
        real = rr.task_top_scorers
        monkeypatch.setattr(bh, "task_top_scorers", AsyncMock(side_effect=RuntimeError("db")))
        stored = Stored(monkeypatch)

        await bh.record_boss_head_to_heads(TID, CHALLENGER, THIRD, None, winner=BOSS)

        assert stored.rows == [] and stored.stores == 0
        monkeypatch.setattr(bh, "task_top_scorers", real)
        await bh.record_boss_head_to_heads(TID, CHALLENGER, THIRD, None, winner=BOSS)
        assert len(stored.rows) == 10 and _top_scorers(stored) == [(CHALLENGER, 2)]

    async def test_a_place_that_cannot_be_read_on_an_affine_tournament_stores_nothing(self, monkeypatch):
        tournament = await _quant(monkeypatch, [WIN, SMALLER, WIN, WIN, WIN, WIN, BEYOND])
        _add_third(tournament, [LARGER, WIN, BEYOND])  # 3rd has the best score on the Affine task
        _affine_tasks(monkeypatch)
        stored = Stored(monkeypatch)
        real = rr.challenger_head_to_heads

        async def faulty(tournament_data, hotkey, boss_round_tasks, psql_db):
            if hotkey == CHALLENGER:
                raise ValueError("round 2 holds 0 task(s)")
            return await real(tournament_data, hotkey, boss_round_tasks, psql_db)

        monkeypatch.setattr(bh, "challenger_head_to_heads", faulty)

        await bh.record_boss_head_to_heads(TID, CHALLENGER, THIRD, None, winner=BOSS)

        assert stored.rows == [] and stored.stores == 0
        monkeypatch.setattr(bh, "challenger_head_to_heads", real)
        await bh.record_boss_head_to_heads(TID, CHALLENGER, THIRD, None, winner=BOSS)
        assert _top_scorers(stored) == [(THIRD, 3)] and _row(stored, CHALLENGER).is_affine_task

    async def test_a_tournament_with_rows_stored_earlier_never_gains_a_prize(self, monkeypatch):
        tournament = await _quant(monkeypatch, [WIN, SMALLER, WIN, WIN, WIN, WIN, BEYOND])
        _add_third(tournament, [LARGER, WIN, BEYOND])  # 3rd has the best score on the Affine task
        stored = Stored(monkeypatch)
        await bh.record_boss_head_to_heads(TID, CHALLENGER, None, None, winner=BOSS)  # stored before the flags
        _affine_tasks(monkeypatch)

        await bh.record_boss_head_to_heads(TID, CHALLENGER, THIRD, None, winner=BOSS)

        # A place filled later has both flags False: its win on the Affine task is paid as an ordinary win.
        assert not _row(stored, THIRD).is_affine_task
        assert _top_scorers(stored) == []

    async def test_the_prize_row_does_not_count_as_a_stored_place(self, monkeypatch):
        tournament = await _quant(monkeypatch, [WIN] * 6 + [BEYOND])
        _add_third(tournament, [WIN, WIN, WIN])
        stored = Stored(monkeypatch)
        stored.rows.append(
            BossHeadToHeadRecord(
                hotkey=OUTSIDER, final_position=None, task_id=AFFINE, round_number=2, outcome=HeadToHeadOutcome.WIN,
                is_affine_task=True, affine_top_scorer=True,
            )
        )  # fmt: skip

        await bh.record_boss_head_to_heads(TID, CHALLENGER, THIRD, None, winner=BOSS)

        assert len(stored.of(CHALLENGER)) == 7 and len(stored.of(THIRD)) == 3
        assert not any(row.is_affine_task for row in stored.rows if row.hotkey != OUTSIDER)


class TestOnlyTheDecidingCallFlagsAffineTasks:
    """The module's invariant: is_affine_task is True only on rows written by the call that decided the prize."""

    async def test_a_place_filled_after_the_deciding_call_gets_both_flags_false(self, monkeypatch):
        tournament = await _quant(monkeypatch, [WIN] * 6 + [BEYOND])
        _add_third(tournament, [WIN, WIN, WIN])  # tied with 2nd on the Affine task; 2nd has no place in the first call
        _affine_tasks(monkeypatch)
        stored = Stored(monkeypatch)

        await bh.record_boss_head_to_heads(TID, None, THIRD, None, winner=BOSS)  # 2nd left without rows
        await bh.record_boss_head_to_heads(TID, CHALLENGER, THIRD, None, winner=BOSS)

        assert _top_scorers(stored) == [(THIRD, 3)]
        assert not _row(stored, CHALLENGER).is_affine_task and _row(stored, CHALLENGER).is_win
        assert not any(row.is_affine_task and not row.affine_top_scorer for row in stored.rows if row.hotkey == CHALLENGER)

    async def test_a_call_that_does_not_decide_the_prize_stores_both_flags_false(self, monkeypatch):
        tournament = await _quant(monkeypatch, [WIN] * 6 + [BEYOND])
        _add_third(tournament, [WIN, WIN, WIN])
        _affine_tasks(monkeypatch)
        stored = Stored(monkeypatch)

        await bh.record_boss_head_to_heads(TID, CHALLENGER, THIRD, None, winner=BOSS, decide_affine_prize=False)

        assert len(stored.rows) == 10
        assert not any(row.is_affine_task or row.affine_top_scorer for row in stored.rows)
        bh.is_affine_task.assert_not_awaited()


# An absolutely scored GRPO task (higher is better), as round 3's Affine GRPO task, in a text tournament.
GRPO_TID = "tourn_text_affine"
GRPO_TASK = "11111111-2222-3333-4444-0000000000aa"
GRPO_CHALLENGER = "5Second"
GRPO_OTHER = "5Other"


def _grpo_result(hotkey: str, score: float):
    from validator.scoring.models import MinerResultsText

    return MinerResultsText(hotkey=hotkey, test_loss=score, synth_loss=score, is_finetune=True, task_type=TaskType.GRPOTASK)


class TestAnAffineGrpoTask:
    @pytest.fixture
    def grpo(self, monkeypatch):
        """Round 3 of a text tournament holds the Affine GRPO task; results are a mean reward, higher is better."""
        from tests.validator.tournament import test_grpo_head_to_head_reads as grpo_reads

        task = TournamentTask(tournament_id=GRPO_TID, round_id="r3", task_id=GRPO_TASK, group_id="g")
        round_three = TournamentRoundData(round_id="r3", tournament_id=GRPO_TID, round_number=3, round_type=RoundType.GROUP)
        outsider = grpo_reads.CHALLENGER
        reads = grpo_reads._reads(grpo_reads._scores(0.50, 1), grpo_reads._scores(0.53, 2))
        results = {GRPO_TASK: [*reads.results, _grpo_result(GRPO_CHALLENGER, 0.51), _grpo_result(GRPO_OTHER, 0.40)]}
        monkeypatch.setattr(rr, "get_task_results_for_ranking", AsyncMock(side_effect=lambda task_id, _db: results[str(task_id)]))
        monkeypatch.setattr(rr, "load_task_reads", AsyncMock(return_value=reads))
        monkeypatch.setattr(bh, "plays_round_plan", AsyncMock(return_value=True))
        monkeypatch.setattr(bh, "get_tournament_rounds", AsyncMock(return_value=[round_three]))
        monkeypatch.setattr(bh, "get_tournament_tasks", AsyncMock(return_value=[task]))
        monkeypatch.setattr(bh, "get_task", AsyncMock(return_value=grpo_reads.ABSOLUTE))
        _affine_tasks(monkeypatch, {GRPO_TASK})
        return SimpleNamespace(task=task, results=results, outsider=outsider)

    async def test_the_top_scorer_is_the_highest_mean_reward(self, grpo):
        assert await rr.task_top_scorers(grpo.task, None) == [grpo.outsider]

    async def test_a_tie_on_the_highest_mean_reward_returns_both(self, grpo):
        grpo.results[GRPO_TASK].append(_grpo_result(GRPO_OTHER + "2", 0.53))

        assert set(await rr.task_top_scorers(grpo.task, None)) == {grpo.outsider, GRPO_OTHER + "2"}

    async def test_the_boss_with_the_best_reward_is_never_the_top_scorer(self, grpo):
        grpo.results[GRPO_TASK].append(_grpo_result(BOSS, 0.99))

        assert await rr.task_top_scorers(grpo.task, None) == [grpo.outsider]

    async def test_an_unplaced_top_scorer_is_read_by_the_real_round_comparison(self, grpo):
        tournament = TournamentData(tournament_id=GRPO_TID, tournament_type=TournamentType.TEXT)

        records = await bh.boss_head_to_head_records(tournament, None, None, None, winner=BOSS)

        assert records == [
            BossHeadToHeadRecord(
                hotkey=grpo.outsider,
                final_position=None,
                task_id=GRPO_TASK,
                round_number=3,
                outcome=HeadToHeadOutcome.WIN,
                is_affine_task=True,
                affine_top_scorer=True,
            )
        ]
        assert records[0].wins_affine_prize


class TestCompletionExcludesADisqualifiedChallenger:
    async def test_the_disqualified_challenger_is_excluded_from_the_prize(self, monkeypatch):
        cup = image_crown.Cup(monkeypatch)
        cup.recorded = AsyncMock()
        monkeypatch.setattr(tm, "record_boss_head_to_heads", cup.recorded)
        monkeypatch.setattr(
            tm,
            "resolve_stored_boss_code_review",
            AsyncMock(return_value=SimpleNamespace(halt=False, disqualified=True, replacement_hotkey=image_crown.RUNNER_UP)),
        )
        monkeypatch.setattr(tm, "get_tournament_participant", AsyncMock(return_value=None))
        cup.play([image_crown.CLEAR_WIN] * 7)

        await cup.advance(cup.boss_round)

        (call,) = cup.recorded.await_args_list
        assert call.args[:2] == (image_crown.TID, image_crown.RUNNER_UP)
        assert call.kwargs == {"winner": BOSS, "prize_excluded": [image_crown.CONTENDER], "discord_url": None}


class TestAnUndecidedPrizeIsRetriedThenAlerted:
    """Completion calls once: the deciding attempt is made AFFINE_PRIZE_ATTEMPTS times, then the operators are alerted."""

    @pytest.fixture
    def alert(self, monkeypatch):
        alert = AsyncMock()
        monkeypatch.setattr(bh, "send_to_discord", alert)
        return alert

    async def test_two_failures_then_success_stores_the_rows_without_an_alert(self, monkeypatch, alert):
        tournament = await _quant(monkeypatch, [WIN] * 6 + [BEYOND])
        _add_third(tournament, [WIN, WIN, WIN])
        stored = Stored(monkeypatch)
        attempts = {"failed": 0}

        async def flaky(task_id, _db):
            if attempts["failed"] < 2:
                attempts["failed"] += 1
                raise RuntimeError("connection reset")
            return task_id == AFFINE

        monkeypatch.setattr(bh, "is_affine_task", AsyncMock(side_effect=flaky))
        sleep = AsyncMock()
        monkeypatch.setattr(bh.asyncio, "sleep", sleep)

        await bh.record_boss_head_to_heads(TID, CHALLENGER, THIRD, None, winner=BOSS, discord_url="https://hook")

        assert stored.stores == 1 and len(stored.rows) == 10 and _top_scorers(stored) == [(CHALLENGER, 2)]
        assert sleep.await_count == 2 and sleep.await_args.args == (0,)
        alert.assert_not_awaited()

    async def test_three_failures_store_nothing_and_alert_once(self, monkeypatch, alert):
        tournament = await _quant(monkeypatch, [WIN] * 6 + [BEYOND])
        _add_third(tournament, [WIN, WIN, WIN])
        stored = Stored(monkeypatch)
        lookup = AsyncMock(side_effect=RuntimeError("connection reset"))
        monkeypatch.setattr(bh, "is_affine_task", lookup)

        await bh.record_boss_head_to_heads(TID, CHALLENGER, THIRD, None, winner=BOSS, discord_url="https://hook")

        assert stored.rows == [] and stored.stores == 0
        assert lookup.await_count == bh.AFFINE_PRIZE_ATTEMPTS == 3
        alert.assert_awaited_once()
        url, message = alert.await_args.args
        assert url == "https://hook" and TID in message
        assert f"python -m ops.tools.tournament.backfill_boss_head_to_heads {TID} --decide-affine-prize --apply" in message

    async def test_no_discord_url_sends_nothing(self, monkeypatch, alert):
        await _quant(monkeypatch, [WIN] * 7)
        Stored(monkeypatch)
        monkeypatch.setattr(bh, "is_affine_task", AsyncMock(side_effect=RuntimeError("connection reset")))

        await bh.record_boss_head_to_heads(TID, CHALLENGER, None, None, winner=BOSS)

        alert.assert_not_awaited()

    async def test_an_alert_that_fails_is_swallowed(self, monkeypatch, alert):
        await _quant(monkeypatch, [WIN] * 7)
        stored = Stored(monkeypatch)
        monkeypatch.setattr(bh, "is_affine_task", AsyncMock(side_effect=RuntimeError("connection reset")))
        alert.side_effect = RuntimeError("discord down")

        await bh.record_boss_head_to_heads(TID, CHALLENGER, None, None, winner=BOSS, discord_url="https://hook")

        alert.assert_awaited_once()
        assert stored.stores == 0

    async def test_a_generic_failure_twice_then_success_stores_the_rows_without_an_alert(self, monkeypatch, alert):
        tournament = await _quant(monkeypatch, [WIN] * 6 + [BEYOND])
        _add_third(tournament, [WIN, WIN, WIN])
        stored = Stored(monkeypatch)
        real_get = bh.get_boss_head_to_heads
        reads = AsyncMock(side_effect=[ConnectionResetError("reset"), ConnectionResetError("reset"), []])
        monkeypatch.setattr(bh, "get_boss_head_to_heads", reads)

        await bh.record_boss_head_to_heads(TID, CHALLENGER, THIRD, None, winner=BOSS, discord_url="https://hook")

        assert reads.await_count == 3 and stored.stores == 1 and len(stored.rows) == 10
        assert await real_get(TID, None) == stored.rows
        alert.assert_not_awaited()

    async def test_a_generic_failure_three_times_stores_nothing_and_alerts_once(self, monkeypatch, alert):
        await _quant(monkeypatch, [WIN] * 7)
        stored = Stored(monkeypatch)
        monkeypatch.setattr(bh, "get_tournament", AsyncMock(side_effect=ConnectionResetError("reset")))

        await bh.record_boss_head_to_heads(TID, CHALLENGER, THIRD, None, winner=BOSS, discord_url="https://hook")

        assert bh.get_tournament.await_count == 3 and stored.stores == 0
        alert.assert_awaited_once()
        assert "ConnectionResetError: reset" in alert.await_args.args[1]

    async def test_without_deciding_the_prize_a_failure_is_one_attempt_and_no_alert(self, monkeypatch, alert):
        await _quant(monkeypatch, [WIN] * 7)
        Stored(monkeypatch)
        monkeypatch.setattr(bh, "get_tournament", AsyncMock(side_effect=ConnectionResetError("reset")))
        sleep = AsyncMock()
        monkeypatch.setattr(bh.asyncio, "sleep", sleep)

        await bh.record_boss_head_to_heads(
            TID, CHALLENGER, THIRD, None, winner=BOSS, decide_affine_prize=False, discord_url="https://hook"
        )

        assert bh.get_tournament.await_count == 1
        sleep.assert_not_awaited()
        alert.assert_not_awaited()

    async def test_the_error_text_in_the_alert_is_cut(self, monkeypatch, alert):
        await bh._alert_affine_prize_undecided(TID, RuntimeError("x" * 5000), "https://hook")

        message = alert.await_args.args[1]
        error_line = next(line for line in message.splitlines() if line.startswith("Error: "))
        assert len(error_line) <= len("Error: ") + bh.AFFINE_PRIZE_ALERT_ERROR_CHARS + 3
        assert error_line.endswith("...") and "--decide-affine-prize --apply" in message
        assert "shows its winner" in message

    async def test_a_non_2xx_reply_is_logged_not_raised(self, monkeypatch, alert):
        alert.return_value = SimpleNamespace(status_code=429)
        errors = []
        monkeypatch.setattr(bh.logger, "error", errors.append)

        await bh._alert_affine_prize_undecided(TID, RuntimeError("db"), "https://hook")

        assert any("HTTP 429" in line for line in errors)

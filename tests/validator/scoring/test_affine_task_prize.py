"""The Affine task prize: on each Affine task, the miner with the best score on it among the miners other than the boss is
paid TOURNAMENT_AFFINE_TASK_PRIZE_SHARE of the pool when it won its head-to-head against the boss, whatever place it
holds, out of 1st's share. Pure functions over the audit data; no database."""

from datetime import datetime
from datetime import timezone

import pytest

import validator.scoring.constants as cts
from validator.scoring.tournaments import _QUANT_PLACEMENT_OVERRIDES
from validator.scoring.tournaments import LEGACY_PLACE_SHARES
from validator.scoring.tournaments import PLACE_SHARES
from validator.scoring.tournaments import get_boss_round_pair_weights
from validator.scoring.tournaments import get_quant_tournament_weights_from_data
from validator.scoring.tournaments import paid_place_shares
from validator.scoring.tournaments import place_bonus_wins
from validator.scoring.tournaments import place_share
from validator.tournament.models import BossHeadToHeadRecord
from validator.tournament.models import BossRankComparison
from validator.tournament.models import HeadToHeadOutcome
from validator.tournament.models import PlaceBonusWins
from validator.tournament.models import TournamentResultsWithWinners
from validator.tournament.models import TournamentType


BOSS = cts.EMISSION_BURN_HOTKEY
CHAMPION = "5Champion"
FIRST = "5First"
SECOND = "5Second"
THIRD = "5Third"
OUTSIDER = "5Outsider"
TID = "tourn"
AFFINE_TASK = "task-affine"

WIN = HeadToHeadOutcome.WIN
BEYOND = HeadToHeadOutcome.BEYOND
SMALLER = HeadToHeadOutcome.WITHIN_SMALLER

# Created on or after EMISSION_SPLIT_EFFECTIVE_FROM: PLACE_SHARES, which has the prize.
NEW = datetime(2026, 12, 28, tzinfo=timezone.utc)
# Created before it: LEGACY_PLACE_SHARES, which has none.
OLD = datetime(2026, 12, 14, tzinfo=timezone.utc)


def _ordinary(hotkey: str, position: int | None, wins: int, played: int = 0) -> list[BossHeadToHeadRecord]:
    """``wins`` won and ``played - wins`` lost head-to-heads on tasks that are not Affine tasks."""
    return [
        BossHeadToHeadRecord(
            hotkey=hotkey,
            final_position=position,
            task_id=f"task-{hotkey}-{index}",
            round_number=min(index + 1, 4),
            outcome=WIN if index < wins else BEYOND,
        )
        for index in range(max(wins, played))
    ]


def _affine(hotkey: str, position: int | None, outcome: HeadToHeadOutcome = WIN, top_scorer: bool = True) -> BossHeadToHeadRecord:
    return BossHeadToHeadRecord(
        hotkey=hotkey,
        final_position=position,
        task_id=AFFINE_TASK,
        round_number=3,
        outcome=outcome,
        is_affine_task=True,
        affine_top_scorer=top_scorer,
    )


def _kept(records: list[BossHeadToHeadRecord], created_at: datetime | None = NEW, **update) -> TournamentResultsWithWinners:
    """The boss kept the crown: the challenger is 2nd, the round-3 runner-up 3rd; OUTSIDER has no place."""
    data = TournamentResultsWithWinners(
        tournament_id=TID,
        rounds=[],
        winner_hotkey=BOSS,
        base_winner_hotkey=CHAMPION,
        final_positions={BOSS: 1, SECOND: 2, THIRD: 3},
        created_at=created_at,
        boss_head_to_heads=records,
    )
    return data.model_copy(update=update)


def _crowned(records: list[BossHeadToHeadRecord], created_at: datetime | None = NEW) -> TournamentResultsWithWinners:
    """The challenger FIRST took the crown: the old boss is 2nd."""
    return TournamentResultsWithWinners(
        tournament_id=TID,
        rounds=[],
        winner_hotkey=FIRST,
        base_winner_hotkey=CHAMPION,
        final_positions={FIRST: 1, BOSS: 2, THIRD: 3},
        created_at=created_at,
        boss_head_to_heads=records,
    )


def _weights(data: TournamentResultsWithWinners) -> dict[str, float]:
    weights = get_boss_round_pair_weights(data)
    assert sum(weights.values()) == pytest.approx(1.0)
    return weights


class TestTheConstant:
    def test_the_prize_is_ten_points_of_the_pool(self):
        assert cts.TOURNAMENT_AFFINE_TASK_PRIZE_SHARE == 0.10

    def test_only_the_new_place_shares_pay_it(self):
        assert PLACE_SHARES.affine_task_prize == cts.TOURNAMENT_AFFINE_TASK_PRIZE_SHARE
        assert LEGACY_PLACE_SHARES.affine_task_prize is None


class TestSecondPlace:
    @pytest.mark.parametrize(
        "ordinary_wins, second",
        [(0, 0.15), (1, 0.20), (2, 0.25), (3, 0.25), (4, 0.25)],
    )
    def test_the_prize_with_other_wins_up_to_the_maximum(self, ordinary_wins, second):
        weights = _weights(_kept(_ordinary(SECOND, 2, ordinary_wins) + [_affine(SECOND, 2)]))

        assert weights[SECOND] == pytest.approx(second)
        assert weights[CHAMPION] == pytest.approx(1.0 - second)

    def test_a_win_on_the_affine_task_without_the_best_score_adds_nothing(self):
        records = _ordinary(SECOND, 2, 1) + [_affine(SECOND, 2, top_scorer=False)]

        weights = _weights(_kept(records))

        assert weights == pytest.approx({CHAMPION: 0.90, SECOND: 0.10})

    def test_the_top_scorer_that_did_not_beat_the_boss_has_no_prize(self):
        records = _ordinary(SECOND, 2, 1) + [_affine(SECOND, 2, outcome=SMALLER)]

        assert _weights(_kept(records)) == pytest.approx({CHAMPION: 0.90, SECOND: 0.10})

    def test_the_place_shares_show_the_prize(self):
        records = _ordinary(SECOND, 2, 2) + [_affine(SECOND, 2)]

        places = paid_place_shares(TournamentType.TEXT, _kept(records))

        assert [(p.position, p.hotkey, p.bonus_wins, p.affine_bonus_wins, p.affine_prizes) for p in places] == [
            (1, BOSS, 0, 0, 0),
            (2, SECOND, 3, 1, 1),
        ]
        assert [p.share for p in places] == pytest.approx([0.75, 0.25])


class TestAPrizeOutsideTheTopTwo:
    def test_third_place_with_no_wins_for_second(self):
        weights = _weights(_kept([_affine(THIRD, 3)]))

        assert weights == pytest.approx({CHAMPION: 0.85, SECOND: 0.05, THIRD: 0.10})

    def test_a_miner_with_no_place(self):
        weights = _weights(_kept([_affine(OUTSIDER, None)]))

        assert weights == pytest.approx({CHAMPION: 0.85, SECOND: 0.05, OUTSIDER: 0.10})

    def test_second_at_its_maximum_and_a_prize_elsewhere_leave_first_its_floor(self):
        records = _ordinary(SECOND, 2, 4) + [_affine(SECOND, 2, top_scorer=False), _affine(THIRD, 3)]

        weights = _weights(_kept(records))

        assert weights == pytest.approx({CHAMPION: 0.65, SECOND: 0.25, THIRD: 0.10})

    def test_after_a_crown_the_old_boss_keeps_its_base_share(self):
        weights = _weights(_crowned([_affine(THIRD, 3)]))

        assert weights == pytest.approx({FIRST: 0.85, CHAMPION: 0.05, THIRD: 0.10})

    def test_the_place_shares_list_the_prize_winner(self):
        places = paid_place_shares(TournamentType.TEXT, _kept([_affine(OUTSIDER, None)]))

        assert [(p.position, p.hotkey, p.affine_prizes) for p in places] == [(1, BOSS, 0), (2, SECOND, 0), (None, OUTSIDER, 1)]
        assert [p.share for p in places] == pytest.approx([0.85, 0.05, 0.10])
        assert sum(p.share for p in places) == pytest.approx(1.0)

    def test_a_record_for_a_place_the_miner_no_longer_holds_is_ignored(self):
        data = _kept([_affine(THIRD, 3)], final_positions={BOSS: 1, SECOND: 2, OUTSIDER: 3})

        assert _weights(data) == pytest.approx({CHAMPION: 0.95, SECOND: 0.05})

    def test_the_prize_is_paid_when_second_is_redirected_to_the_boss(self):
        comparison = BossRankComparison(hotkey=SECOND, final_position=2, share_to_boss=True)
        records = _ordinary(SECOND, 2, 1) + [_affine(THIRD, 3)]

        weights = _weights(_kept(records, boss_rank_comparisons=[comparison]))

        assert weights == pytest.approx({CHAMPION: 0.90, THIRD: 0.10})


class TestThePrizeWonByFirst:
    def test_changes_nothing(self):
        records = [_affine(FIRST, 1), *_ordinary(THIRD, 3, 1)]

        assert _weights(_crowned(records)) == pytest.approx({FIRST: 0.95, CHAMPION: 0.05})
        assert place_bonus_wins(_crowned(records)).other_affine_prizes == {}


class TestNothingChangesWithoutTheFlags:
    @pytest.mark.parametrize("wins", range(6))
    def test_rows_stored_before_the_flags_pay_as_before(self, wins):
        records = _ordinary(SECOND, 2, wins, played=7) + _ordinary(THIRD, 3, 2, played=3)

        weights = _weights(_kept(records))

        second = min(0.05 + 0.05 * wins, 0.25)
        assert weights == pytest.approx({CHAMPION: 1.0 - second, SECOND: second})

    def test_the_legacy_rule_pays_an_affine_win_as_any_win_and_no_prize(self):
        records = _ordinary(SECOND, 2, 1) + [_affine(SECOND, 2), _affine(THIRD, 3, top_scorer=False), _affine(OUTSIDER, None)]
        records[-2] = records[-2].model_copy(update={"task_id": "task-third-affine"})

        weights = _weights(_kept(records, created_at=OLD))

        # 2nd: 10% + 2 wins x 5; 3rd: 5% + 1 win x 2.5; nothing for the outsider.
        assert weights == pytest.approx({CHAMPION: 0.725, SECOND: 0.20, THIRD: 0.075})

    def test_a_legacy_flagged_tournament_pays_what_an_unflagged_one_does(self):
        flagged = _ordinary(SECOND, 2, 1) + [_affine(SECOND, 2)]
        unflagged = [record.model_copy(update={"is_affine_task": False, "affine_top_scorer": False}) for record in flagged]

        assert _weights(_kept(flagged, created_at=OLD)) == pytest.approx(_weights(_kept(unflagged, created_at=OLD)))


class TestPlaceShareDirectly:
    def test_a_prize_outside_comes_out_of_first_with_one_paid_place(self):
        wins = PlaceBonusWins(other_affine_prizes={OUTSIDER: 1})

        assert place_share(1, 1, wins, PLACE_SHARES) == pytest.approx(0.90)

    def test_the_legacy_rule_ignores_the_affine_counts(self):
        wins = PlaceBonusWins(second=2, second_affine=1, second_affine_prizes=1, other_affine_prizes={OUTSIDER: 1})

        assert [place_share(3, position, wins, LEGACY_PLACE_SHARES) for position in (1, 2, 3)] == pytest.approx(
            [0.75, 0.20, 0.05]
        )


class TestAQuantPlacementOverridePaysNoPrize:
    def test_the_override_drops_the_prize(self):
        tid = next(iter(_QUANT_PLACEMENT_OVERRIDES))
        first, second, third = _QUANT_PLACEMENT_OVERRIDES[tid]
        data = _kept([_affine(OUTSIDER, None)], tournament_id=tid, winner_hotkey=first)

        weights = get_quant_tournament_weights_from_data(data)

        assert OUTSIDER not in weights
        assert sum(weights.values()) == pytest.approx(1.0)


class TestTheAuditPayload:
    def test_the_json_round_trip_keeps_the_prize(self):
        data = _kept(_ordinary(SECOND, 2, 1) + [_affine(OUTSIDER, None)])

        again = TournamentResultsWithWinners.model_validate_json(data.model_dump_json())

        assert again.boss_head_to_heads == data.boss_head_to_heads
        assert get_boss_round_pair_weights(again) == pytest.approx(get_boss_round_pair_weights(data))
        assert get_boss_round_pair_weights(again)[OUTSIDER] == pytest.approx(0.10)

    def test_a_record_written_before_the_flags_reads_as_not_affine(self):
        record = BossHeadToHeadRecord.model_validate(
            {"hotkey": SECOND, "final_position": 2, "task_id": "t", "round_number": 1, "outcome": "win"}
        )

        assert (record.is_affine_task, record.affine_top_scorer, record.wins_affine_prize) == (False, False, False)

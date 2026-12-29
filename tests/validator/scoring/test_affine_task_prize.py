"""The Affine task prize: on each Affine task, the miner with the best score on it among the miners other than the boss is
paid TOURNAMENT_AFFINE_TASK_PRIZE_SHARE of the pool when it won its head-to-head against the boss, whatever place it
holds but 1st, on top of any place share (2nd's maximum included), out of 1st's share. Pure functions over the audit
data; no database."""

from dataclasses import replace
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
from validator.scoring.tournaments import place_share_rule
from validator.scoring.tournaments import pool_split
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
NEW = datetime(2027, 1, 4, 8, 0, tzinfo=timezone.utc)
# A tournament of the week before the prize rose to 15 points (the 28 December tournaments).
BEFORE_RAISE = datetime(2026, 12, 28, 8, 0, tzinfo=timezone.utc)
EARLIEST = datetime(2026, 12, 21, tzinfo=timezone.utc)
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
    def test_the_prize_is_fifteen_points_of_the_pool(self):
        assert cts.TOURNAMENT_AFFINE_TASK_PRIZE_SHARE == 0.15

    def test_only_the_new_place_shares_pay_it(self):
        assert PLACE_SHARES.affine_task_prize == cts.TOURNAMENT_AFFINE_TASK_PRIZE_SHARE
        assert LEGACY_PLACE_SHARES.affine_task_prize is None

    def test_the_prize_is_fifteen_points_from_the_4_january_tournaments_and_ten_before(self):
        # WanderingWeights, 2026-12-29: 10 points for the 28 December tournaments, 15 from the next.
        assert place_share_rule(NEW) is PLACE_SHARES
        assert place_share_rule(cts.AFFINE_TASK_IFEVAL_AND_PRIZE_EFFECTIVE_FROM) is PLACE_SHARES
        for created_at in (EARLIEST, BEFORE_RAISE, BEFORE_RAISE.replace(tzinfo=None)):
            rule = place_share_rule(created_at)
            assert rule.affine_task_prize == cts.LEGACY_TOURNAMENT_AFFINE_TASK_PRIZE_SHARE == 0.10
            assert replace(rule, affine_task_prize=PLACE_SHARES.affine_task_prize) == PLACE_SHARES


class TestSecondPlace:
    @pytest.mark.parametrize("ordinary_wins", range(6))
    def test_the_prize_is_paid_on_top_of_the_place_share_and_its_maximum(self, ordinary_wins):
        weights = _weights(_kept(_ordinary(SECOND, 2, ordinary_wins) + [_affine(SECOND, 2)]))

        second = min(0.05 + 0.05 * ordinary_wins, 0.25) + 0.15
        assert weights[SECOND] == pytest.approx(second)
        assert weights[CHAMPION] == pytest.approx(1.0 - second)

    def test_second_at_its_maximum_with_the_prize_leaves_first_its_floor(self):
        weights = _weights(_kept(_ordinary(SECOND, 2, 4) + [_affine(SECOND, 2)]))

        assert weights == pytest.approx({CHAMPION: 0.60, SECOND: 0.40})

    def test_a_win_on_the_affine_task_without_the_best_score_adds_nothing(self):
        records = _ordinary(SECOND, 2, 1) + [_affine(SECOND, 2, top_scorer=False)]

        weights = _weights(_kept(records))

        assert weights == pytest.approx({CHAMPION: 0.90, SECOND: 0.10})

    def test_the_top_scorer_that_did_not_beat_the_boss_has_no_prize(self):
        records = _ordinary(SECOND, 2, 1) + [_affine(SECOND, 2, outcome=SMALLER)]

        assert _weights(_kept(records)) == pytest.approx({CHAMPION: 0.90, SECOND: 0.10})

    def test_the_place_shares_show_the_prize_in_seconds_one_entry(self):
        records = _ordinary(SECOND, 2, 2) + [_affine(SECOND, 2)]

        places = paid_place_shares(TournamentType.TEXT, _kept(records))

        assert [(p.position, p.hotkey, p.bonus_wins, p.affine_bonus_wins, p.affine_prizes) for p in places] == [
            (1, BOSS, 0, 0, 0),
            (2, SECOND, 3, 1, 1),
        ]
        assert [p.share for p in places] == pytest.approx([0.70, 0.30])

    def test_the_place_shares_at_the_maximum_with_the_prize(self):
        places = paid_place_shares(TournamentType.TEXT, _kept(_ordinary(SECOND, 2, 5) + [_affine(SECOND, 2)]))

        assert [(p.hotkey, p.affine_prizes) for p in places] == [(BOSS, 0), (SECOND, 1)]
        assert [p.share for p in places] == pytest.approx([0.60, 0.40])
        assert place_share(2, 2, place_bonus_wins(_kept(_ordinary(SECOND, 2, 5) + [_affine(SECOND, 2)])), PLACE_SHARES) == (
            pytest.approx(0.25)
        )


class TestAPrizeOutsideTheTopTwo:
    def test_third_place_with_no_wins_for_second(self):
        weights = _weights(_kept([_affine(THIRD, 3)]))

        assert weights == pytest.approx({CHAMPION: 0.80, SECOND: 0.05, THIRD: 0.15})

    def test_a_miner_with_no_place(self):
        weights = _weights(_kept([_affine(OUTSIDER, None)]))

        assert weights == pytest.approx({CHAMPION: 0.80, SECOND: 0.05, OUTSIDER: 0.15})

    def test_second_at_its_maximum_and_a_prize_elsewhere_leave_first_its_floor(self):
        records = _ordinary(SECOND, 2, 4) + [_affine(SECOND, 2, top_scorer=False), _affine(THIRD, 3)]

        weights = _weights(_kept(records))

        assert weights == pytest.approx({CHAMPION: 0.60, SECOND: 0.25, THIRD: 0.15})

    def test_after_a_crown_the_old_boss_keeps_its_base_share(self):
        weights = _weights(_crowned([_affine(THIRD, 3)]))

        assert weights == pytest.approx({FIRST: 0.80, CHAMPION: 0.05, THIRD: 0.15})

    def test_the_place_shares_list_the_prize_winner(self):
        places = paid_place_shares(TournamentType.TEXT, _kept([_affine(OUTSIDER, None)]))

        assert [(p.position, p.hotkey, p.affine_prizes) for p in places] == [(1, BOSS, 0), (2, SECOND, 0), (None, OUTSIDER, 1)]
        assert [p.share for p in places] == pytest.approx([0.80, 0.05, 0.15])
        assert sum(p.share for p in places) == pytest.approx(1.0)


class TestAPlacementEditMovesThePrizeWithItsMiner:
    """A prize record counts for its hotkey, whatever place the miner holds now (ops/tools/tournament/backfill_third_place.py
    and other placement edits); ordinary wins still count only for the place they were stored for."""

    def test_stored_with_no_place_then_made_third(self):
        data = _kept([_affine(OUTSIDER, None)], final_positions={BOSS: 1, SECOND: 2, OUTSIDER: 3})

        assert _weights(data) == pytest.approx({CHAMPION: 0.80, SECOND: 0.05, OUTSIDER: 0.15})

    def test_stored_for_third_then_left_without_a_place(self):
        data = _kept([_affine(THIRD, 3)], final_positions={BOSS: 1, SECOND: 2, OUTSIDER: 3})

        assert _weights(data) == pytest.approx({CHAMPION: 0.80, SECOND: 0.05, THIRD: 0.15})

    def test_stored_with_no_place_then_made_second(self):
        records = _ordinary(SECOND, 2, 2) + [_affine(OUTSIDER, None)]
        data = _kept(records, final_positions={BOSS: 1, OUTSIDER: 2, SECOND: 3})

        # 2nd's base share (SECOND's wins were stored for 2nd, which it no longer holds) plus the prize.
        assert _weights(data) == pytest.approx({CHAMPION: 0.80, OUTSIDER: 0.20})
        places = paid_place_shares(TournamentType.TEXT, data)
        assert [(p.position, p.hotkey, p.bonus_wins, p.affine_prizes) for p in places] == [(1, BOSS, 0, 0), (2, OUTSIDER, 0, 1)]

    def test_stored_on_seconds_place_rows_then_moved_to_third(self):
        records = _ordinary(SECOND, 2, 3) + [_affine(SECOND, 2)]
        data = _kept(records, final_positions={BOSS: 1, THIRD: 2, SECOND: 3})

        assert _weights(data) == pytest.approx({CHAMPION: 0.80, THIRD: 0.05, SECOND: 0.15})

    def test_a_miner_that_now_holds_first_has_no_prize(self):
        data = _crowned([_affine(FIRST, 3), _affine(THIRD, None)])

        assert _weights(data) == pytest.approx({FIRST: 0.80, CHAMPION: 0.05, THIRD: 0.15})
        assert place_bonus_wins(data).affine_prizes == {THIRD: 1}

    def test_the_boss_placeholder_never_has_one(self):
        assert _weights(_crowned([_affine(BOSS, 2)])) == pytest.approx({FIRST: 0.95, CHAMPION: 0.05})


class TestFirstsShareIsNeverNegative:
    @pytest.mark.parametrize("second_wins", range(6))
    @pytest.mark.parametrize("prizes", [0, 1, 2, 5, 9, 10, 15])
    def test_the_shares_sum_to_one_and_none_is_negative(self, second_wins, prizes):
        wins = PlaceBonusWins(second=second_wins, affine_prizes={f"5Miner{n}": 1 for n in range(prizes)})

        split = pool_split(2, wins, PLACE_SHARES)

        assert split.first >= 0.0 and all(share >= 0.0 for share in split.prizes.values())
        assert split.first + split.second + split.third + sum(split.prizes.values()) == pytest.approx(1.0)
        assert place_share(2, 1, wins, PLACE_SHARES) == pytest.approx(split.first)

    @pytest.mark.parametrize("second_wins", range(6))
    def test_first_is_never_below_60_percent_with_one_affine_task(self, second_wins):
        records = _ordinary(SECOND, 2, second_wins) + [_affine(SECOND, 2)]

        assert _weights(_kept(records))[CHAMPION] >= 0.60 - 1e-9

    def test_too_many_prizes_are_scaled_down_to_what_first_has_left(self):
        wins = PlaceBonusWins(second=4, affine_prizes={f"5Miner{n}": 1 for n in range(10)})

        split = pool_split(2, wins, PLACE_SHARES)

        assert split.first == pytest.approx(0.0) and split.second == pytest.approx(0.25)
        assert list(split.prizes.values()) == pytest.approx([0.075] * 10)

    def test_through_the_weights(self):
        records = _ordinary(SECOND, 2, 4) + [
            _affine(f"5Miner{n}", None).model_copy(update={"task_id": f"task-affine-{n}"}) for n in range(12)
        ]

        weights = _weights(_kept(records))

        assert weights.get(CHAMPION, 0.0) >= 0.0 and weights[SECOND] == pytest.approx(0.25)
        assert sum(share for hotkey, share in weights.items() if hotkey.startswith("5Miner")) == pytest.approx(0.75)


class TestAPlaceRedirectedToTheBoss:
    def test_another_miners_prize_is_paid_to_it(self):
        comparison = BossRankComparison(hotkey=SECOND, final_position=2, share_to_boss=True)
        records = _ordinary(SECOND, 2, 1) + [_affine(THIRD, 3)]

        weights = _weights(_kept(records, boss_rank_comparisons=[comparison]))

        assert weights == pytest.approx({CHAMPION: 0.85, THIRD: 0.15})

    def test_seconds_own_prize_stays_with_it_when_its_place_share_goes_to_the_boss(self):
        comparison = BossRankComparison(hotkey=SECOND, final_position=2, share_to_boss=True)
        records = _ordinary(SECOND, 2, 1) + [_affine(SECOND, 2)]
        data = _kept(records, boss_rank_comparisons=[comparison])

        weights = _weights(data)

        # 2nd's place share (5% + one win) goes to the boss; its prize is still paid to it.
        assert weights == pytest.approx({CHAMPION: 0.75 + 0.10, SECOND: 0.15})
        # The place shares list 2nd's whole share (place share plus prize) under it; who is paid what is not resolved there.
        places = paid_place_shares(TournamentType.TEXT, data)
        assert [(p.position, p.hotkey, p.affine_prizes) for p in places] == [(1, BOSS, 0), (2, SECOND, 1)]
        assert [p.share for p in places] == pytest.approx([0.75, 0.25])

    def test_a_comparison_for_an_unpaid_third_place_does_not_move_its_prize(self):
        comparison = BossRankComparison(hotkey=THIRD, final_position=3, share_to_boss=True)

        weights = _weights(_kept([_affine(THIRD, 3)], boss_rank_comparisons=[comparison]))

        assert weights == pytest.approx({CHAMPION: 0.80, SECOND: 0.05, THIRD: 0.15})


class TestThePrizeWonByFirst:
    def test_changes_nothing(self):
        records = [_affine(FIRST, 1), *_ordinary(THIRD, 3, 1)]

        assert _weights(_crowned(records)) == pytest.approx({FIRST: 0.95, CHAMPION: 0.05})
        assert place_bonus_wins(_crowned(records)).affine_prizes == {}


class TestNothingChangesWithoutTheFlags:
    @pytest.mark.parametrize("wins", range(6))
    def test_rows_stored_before_the_flags_pay_as_before(self, wins):
        records = _ordinary(SECOND, 2, wins, played=7) + _ordinary(THIRD, 3, 2, played=3)

        weights = _weights(_kept(records))

        second = min(0.05 + 0.05 * wins, 0.25)
        assert weights == pytest.approx({CHAMPION: 1.0 - second, SECOND: second})

    def test_unflagged_rows_on_an_affine_task_pay_its_win_as_an_ordinary_win(self):
        # A tournament under PLACE_SHARES whose rows were stored before the prize existed (21 December): the Affine task's
        # row holds both flags False, so 2nd's win on it adds 5 points like any other and nobody gets a prize.
        unflagged = _affine(SECOND, 2).model_copy(update={"is_affine_task": False, "affine_top_scorer": False})
        records = _ordinary(SECOND, 2, 1) + [unflagged]

        weights = _weights(_kept(records, created_at=EARLIEST))

        assert place_share_rule(EARLIEST).paid_ranks == PLACE_SHARES.paid_ranks
        assert weights == pytest.approx({CHAMPION: 0.85, SECOND: 0.15})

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
    def test_a_prize_comes_out_of_first_with_one_paid_place(self):
        wins = PlaceBonusWins(affine_prizes={OUTSIDER: 1})

        assert place_share(1, 1, wins, PLACE_SHARES) == pytest.approx(0.85)

    def test_the_legacy_rule_ignores_the_affine_counts(self):
        wins = PlaceBonusWins(second=2, second_affine=1, affine_prizes={OUTSIDER: 1})

        assert [place_share(3, position, wins, LEGACY_PLACE_SHARES) for position in (1, 2, 3)] == pytest.approx(
            [0.75, 0.20, 0.05]
        )
        assert pool_split(3, wins, LEGACY_PLACE_SHARES).prizes == {}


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
        assert get_boss_round_pair_weights(again)[OUTSIDER] == pytest.approx(0.15)

    def test_a_record_written_before_the_flags_reads_as_not_affine(self):
        record = BossHeadToHeadRecord.model_validate(
            {"hotkey": SECOND, "final_position": 2, "task_id": "t", "round_number": 1, "outcome": "win"}
        )

        assert (record.is_affine_task, record.affine_top_scorer, record.wins_affine_prize) == (False, False, False)

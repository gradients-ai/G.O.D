"""The share of a pool paid to each place: base shares, plus a bonus on 2nd and 3rd for each stored head-to-head they won
against the boss, taken out of 1st. Pure functions over the audit data; no database."""

import json
from unittest.mock import MagicMock
from unittest.mock import patch

import pytest

import validator.scoring.constants as cts
from validator.scoring.models import TournamentScore
from validator.scoring.tournaments import _QUANT_PLACEMENT_OVERRIDES
from validator.scoring.tournaments import get_boss_round_pair_weights
from validator.scoring.tournaments import get_quant_tournament_weights_from_data
from validator.scoring.tournaments import paid_place_shares
from validator.scoring.tournaments import place_bonus_wins
from validator.scoring.tournaments import place_share
from validator.scoring.tournaments import tournament_scores_to_weights
from validator.scoring.weights import get_node_weights_from_tournament_audit_data
from validator.tournament.models import BossHeadToHeadRecord
from validator.tournament.models import BossRankComparison
from validator.tournament.models import HeadToHeadOutcome
from validator.tournament.models import PlaceBonusWins
from validator.tournament.models import TournamentAuditData
from validator.tournament.models import TournamentResultsWithWinners
from validator.tournament.models import TournamentType


BOSS = cts.EMISSION_BURN_HOTKEY
CHAMPION = "5Champion"
SECOND = "5Second"
THIRD = "5Third"
OTHER = "5Other"
TID = "tourn"

WIN = HeadToHeadOutcome.WIN
NON_WINS = (HeadToHeadOutcome.WITHIN_SMALLER, HeadToHeadOutcome.WITHIN_LARGER, HeadToHeadOutcome.BEYOND)


def _records(hotkey: str, position: int, outcomes: list[HeadToHeadOutcome]) -> list[BossHeadToHeadRecord]:
    """One record per outcome: the first three are rounds 1-3, the rest boss-round tasks."""
    return [
        BossHeadToHeadRecord(
            hotkey=hotkey,
            final_position=position,
            task_id=f"task-{position}-{index}",
            round_number=min(index + 1, 4),
            outcome=outcome,
        )
        for index, outcome in enumerate(outcomes)
    ]


def _wins(hotkey: str, position: int, wins: int, played: int) -> list[BossHeadToHeadRecord]:
    """``played`` records of which the first ``wins`` are wins and the rest cycle through the non-win outcomes."""
    outcomes = [WIN] * wins + [NON_WINS[index % len(NON_WINS)] for index in range(played - wins)]
    return _records(hotkey, position, outcomes)


def _kept(records: list[BossHeadToHeadRecord], comparisons: list[BossRankComparison] | None = None, tid: str = TID):
    """The boss kept the crown: the challenger is 2nd."""
    return TournamentResultsWithWinners(
        tournament_id=tid,
        rounds=[],
        winner_hotkey=BOSS,
        base_winner_hotkey=CHAMPION,
        final_positions={BOSS: 1, SECOND: 2, THIRD: 3, OTHER: 4},
        boss_rank_comparisons=comparisons or [],
        boss_head_to_heads=records,
    )


def _crowned(records: list[BossHeadToHeadRecord]):
    """The challenger took the crown: the old boss is 2nd."""
    return TournamentResultsWithWinners(
        tournament_id=TID,
        rounds=[],
        winner_hotkey=SECOND,
        base_winner_hotkey=CHAMPION,
        final_positions={SECOND: 1, BOSS: 2, THIRD: 3},
        boss_head_to_heads=records,
    )


def _second(wins: int) -> float:
    """2nd place's share: 10% plus 5 points per win, at most 40%."""
    return min(0.10 + 0.05 * wins, 0.40)


class TestTheConstants:
    def test_the_numbers_of_a_tournament_created_before_the_effective_date(self):
        assert cts.LEGACY_TOURNAMENT_PAID_RANKS == 3
        assert cts.LEGACY_TOURNAMENT_SECOND_PLACE_BASE_SHARE == 0.10
        assert cts.LEGACY_TOURNAMENT_THIRD_PLACE_BASE_SHARE == 0.05
        assert cts.LEGACY_TOURNAMENT_SECOND_PLACE_WIN_BONUS == 0.05
        assert cts.LEGACY_TOURNAMENT_THIRD_PLACE_WIN_BONUS == 0.025
        assert cts.LEGACY_TOURNAMENT_SECOND_PLACE_MAX_SHARE == 0.40
        assert cts.LEGACY_TOURNAMENT_THIRD_PLACE_MAX_SHARE == 0.125

    def test_the_legacy_maximums_are_six_wins_for_second_and_three_for_third(self):
        six = cts.LEGACY_TOURNAMENT_SECOND_PLACE_BASE_SHARE + 6 * cts.LEGACY_TOURNAMENT_SECOND_PLACE_WIN_BONUS
        three = cts.LEGACY_TOURNAMENT_THIRD_PLACE_BASE_SHARE + 3 * cts.LEGACY_TOURNAMENT_THIRD_PLACE_WIN_BONUS
        assert cts.LEGACY_TOURNAMENT_SECOND_PLACE_MAX_SHARE == pytest.approx(six)
        assert cts.LEGACY_TOURNAMENT_THIRD_PLACE_MAX_SHARE == pytest.approx(three)

    def test_the_numbers_of_a_tournament_created_from_the_effective_date(self):
        assert cts.TOURNAMENT_PAID_RANKS == 2
        assert cts.TOURNAMENT_SECOND_PLACE_BASE_SHARE == 0.05
        assert cts.TOURNAMENT_SECOND_PLACE_WIN_BONUS == 0.05
        assert cts.TOURNAMENT_SECOND_PLACE_MAX_SHARE == 0.25
        four = cts.TOURNAMENT_SECOND_PLACE_BASE_SHARE + 4 * cts.TOURNAMENT_SECOND_PLACE_WIN_BONUS
        assert cts.TOURNAMENT_SECOND_PLACE_MAX_SHARE == pytest.approx(four)


class TestPlaceShare:
    @pytest.mark.parametrize("second_wins", range(8))
    @pytest.mark.parametrize("third_wins", range(4))
    def test_three_paid_places(self, second_wins, third_wins):
        wins = PlaceBonusWins(second=second_wins, third=third_wins)

        first, second, third = (place_share(3, position, wins) for position in (1, 2, 3))

        assert second == pytest.approx(_second(second_wins))
        assert third == pytest.approx(0.05 + 0.025 * third_wins)
        assert first == pytest.approx(1.0 - _second(second_wins) - 0.05 - 0.025 * third_wins)
        assert first + second + third == pytest.approx(1.0, abs=1e-12)
        assert first >= 0.475 - 1e-12

    def test_no_wins_pay_the_base_shares(self):
        assert [place_share(3, position) for position in (1, 2, 3)] == pytest.approx([0.85, 0.10, 0.05])
        assert [place_share(3, position, PlaceBonusWins()) for position in (1, 2, 3)] == pytest.approx([0.85, 0.10, 0.05])

    @pytest.mark.parametrize("second_wins", [6, 7])
    def test_the_maximums(self, second_wins):
        wins = PlaceBonusWins(second=second_wins, third=3)

        assert [place_share(3, position, wins) for position in (1, 2, 3)] == pytest.approx([0.475, 0.40, 0.125])

    def test_more_wins_than_tasks_stay_at_the_maximums(self):
        wins = PlaceBonusWins(second=12, third=9)

        assert [place_share(3, position, wins) for position in (1, 2, 3)] == pytest.approx([0.475, 0.40, 0.125])

    @pytest.mark.parametrize("second_wins", range(8))
    def test_two_paid_places_pay_second_its_share_and_first_the_rest(self, second_wins):
        wins = PlaceBonusWins(second=second_wins, third=3)

        assert place_share(2, 2, wins) == pytest.approx(_second(second_wins))
        assert place_share(2, 1, wins) == pytest.approx(1.0 - _second(second_wins))
        assert place_share(2, 3, wins) == 0.0
        assert place_share(2, 1, wins) + place_share(2, 2, wins) == pytest.approx(1.0, abs=1e-12)

    def test_one_paid_place_takes_the_pool(self):
        assert place_share(1, 1, PlaceBonusWins(second=7, third=3)) == 1.0
        assert place_share(1, 2, PlaceBonusWins(second=7, third=3)) == 0.0

    def test_positions_outside_the_paid_places_get_nothing(self):
        assert place_share(3, 4) == 0.0
        assert place_share(3, 0) == 0.0


class TestBonusWinsFromTheStoredHeadToHeads:
    @pytest.mark.parametrize("second_wins", range(8))
    @pytest.mark.parametrize("third_wins", range(4))
    def test_only_wins_count(self, second_wins, third_wins):
        data = _kept(_wins(SECOND, 2, second_wins, 7) + _wins(THIRD, 3, third_wins, 3))

        assert place_bonus_wins(data) == PlaceBonusWins(second=second_wins, third=third_wins)

    @pytest.mark.parametrize("outcome", NON_WINS)
    def test_a_non_win_earns_nothing(self, outcome):
        data = _kept(_records(SECOND, 2, [outcome] * 7) + _records(THIRD, 3, [outcome] * 3))

        assert place_bonus_wins(data) == PlaceBonusWins()

    def test_no_stored_head_to_heads_is_no_bonus(self):
        assert place_bonus_wins(_kept([])) == PlaceBonusWins()

    def test_a_record_for_a_place_the_miner_does_not_hold_is_ignored(self):
        data = _kept(_wins(OTHER, 2, 7, 7) + _wins(SECOND, 3, 3, 3))

        assert place_bonus_wins(data) == PlaceBonusWins()

    def test_the_boss_never_earns_a_bonus(self):
        data = _crowned(_wins(BOSS, 2, 7, 7))

        assert place_bonus_wins(data) == PlaceBonusWins()

    def test_records_that_cannot_be_read_pay_the_base_shares(self):
        data = _kept([])
        data.boss_head_to_heads = [None]  # a malformed entry must not break weight setting

        assert place_bonus_wins(data) == PlaceBonusWins()
        assert get_boss_round_pair_weights(data) == {
            CHAMPION: pytest.approx(0.85),
            SECOND: pytest.approx(0.10),
            THIRD: pytest.approx(0.05),
        }


class TestThePaidWeights:
    @pytest.mark.parametrize("second_wins", range(8))
    @pytest.mark.parametrize("third_wins", range(4))
    def test_the_boss_kept_the_crown(self, second_wins, third_wins):
        data = _kept(_wins(SECOND, 2, second_wins, 7) + _wins(THIRD, 3, third_wins, 3))

        weights = get_boss_round_pair_weights(data)

        assert weights == {
            CHAMPION: pytest.approx(1.0 - _second(second_wins) - 0.05 - 0.025 * third_wins),
            SECOND: pytest.approx(_second(second_wins)),
            THIRD: pytest.approx(0.05 + 0.025 * third_wins),
        }
        assert sum(weights.values()) == pytest.approx(1.0, abs=1e-12)

    @pytest.mark.parametrize("second_wins", [0, 2, 3])
    def test_an_early_stop_counts_the_three_round_tasks_only(self, second_wins):
        data = _kept(_wins(SECOND, 2, second_wins, 3))

        weights = get_boss_round_pair_weights(data)

        assert weights[SECOND] == pytest.approx(0.10 + 0.05 * second_wins)
        assert weights[THIRD] == pytest.approx(0.05)
        assert sum(weights.values()) == pytest.approx(1.0, abs=1e-12)

    @pytest.mark.parametrize("third_wins", range(4))
    def test_a_crown_pays_the_old_boss_the_base_second_share(self, third_wins):
        data = _crowned(_wins(THIRD, 3, third_wins, 3))

        weights = get_boss_round_pair_weights(data)

        assert weights == {
            SECOND: pytest.approx(0.85 - 0.025 * third_wins),
            CHAMPION: pytest.approx(0.10),
            THIRD: pytest.approx(0.05 + 0.025 * third_wins),
        }
        assert sum(weights.values()) == pytest.approx(1.0, abs=1e-12)

    def test_no_stored_head_to_heads_pay_the_base_shares(self):
        weights = get_boss_round_pair_weights(_kept([]))

        assert weights == {CHAMPION: pytest.approx(0.85), SECOND: pytest.approx(0.10), THIRD: pytest.approx(0.05)}

    def test_two_paid_places(self):
        data = _kept(_wins(SECOND, 2, 4, 7))
        data.final_positions = {BOSS: 1, SECOND: 2}

        weights = get_boss_round_pair_weights(data)

        assert weights == {CHAMPION: pytest.approx(0.70), SECOND: pytest.approx(0.30)}

    def test_one_paid_place(self):
        data = _kept(_wins(SECOND, 2, 4, 7))
        data.final_positions = {BOSS: 1}

        assert get_boss_round_pair_weights(data) == {CHAMPION: pytest.approx(1.0)}


class TestARedirectedPlaceTakesItsBonusWithIt:
    @staticmethod
    def _to_boss(hotkey: str, position: int) -> BossRankComparison:
        return BossRankComparison(
            hotkey=hotkey, final_position=position, contender_average_rank=3, boss_average_rank=1, share_to_boss=True
        )

    def test_second_place_redirected(self):
        data = _kept(_wins(SECOND, 2, 5, 7) + _wins(THIRD, 3, 2, 3), [self._to_boss(SECOND, 2)])

        weights = get_boss_round_pair_weights(data)

        # 2nd's 35% goes to the champion on top of its own 55%; 3rd keeps its 10%.
        assert weights == {CHAMPION: pytest.approx(0.55 + 0.35), THIRD: pytest.approx(0.10)}
        assert sum(weights.values()) == pytest.approx(1.0, abs=1e-12)

    def test_third_place_redirected(self):
        data = _kept(_wins(SECOND, 2, 5, 7) + _wins(THIRD, 3, 2, 3), [self._to_boss(THIRD, 3)])

        weights = get_boss_round_pair_weights(data)

        assert weights == {CHAMPION: pytest.approx(0.55 + 0.10), SECOND: pytest.approx(0.35)}

    def test_both_redirected_pay_the_champion_everything(self):
        comparisons = [self._to_boss(SECOND, 2), self._to_boss(THIRD, 3)]
        data = _kept(_wins(SECOND, 2, 7, 7) + _wins(THIRD, 3, 3, 3), comparisons)

        assert get_boss_round_pair_weights(data) == {CHAMPION: pytest.approx(1.0)}


class TestAPlacementOverridePaysTheBaseShares:
    OVERRIDDEN = next(iter(_QUANT_PLACEMENT_OVERRIDES))

    def _overridden(self, winner: str) -> TournamentResultsWithWinners:
        first, second, third = _QUANT_PLACEMENT_OVERRIDES[self.OVERRIDDEN]
        return TournamentResultsWithWinners(
            tournament_id=self.OVERRIDDEN,
            rounds=[],
            winner_hotkey=winner,
            base_winner_hotkey=CHAMPION,
            final_positions={first: 1, BOSS: 2, second: 3},
            boss_head_to_heads=_wins(second, 2, 7, 7) + _wins(second, 3, 3, 3) + _wins(third, 3, 3, 3),
        )

    def test_the_override_applied(self):
        first, second, third = _QUANT_PLACEMENT_OVERRIDES[self.OVERRIDDEN]

        weights = get_quant_tournament_weights_from_data(self._overridden(first))

        assert weights == {first: pytest.approx(0.85), second: pytest.approx(0.10), third: pytest.approx(0.05)}

    def test_the_override_not_applied_still_pays_no_bonus(self):
        first, second, _ = _QUANT_PLACEMENT_OVERRIDES[self.OVERRIDDEN]

        weights = get_quant_tournament_weights_from_data(self._overridden("5SomeoneElse"))

        assert weights == {first: pytest.approx(0.85), CHAMPION: pytest.approx(0.10), second: pytest.approx(0.05)}

    def test_any_other_quant_tournament_pays_the_bonus(self):
        weights = get_quant_tournament_weights_from_data(_kept(_wins(SECOND, 2, 2, 7)))

        assert weights[SECOND] == pytest.approx(0.20)


class TestPaidPlaceShares:
    def test_the_places_with_their_shares_and_wins(self):
        data = _kept(_wins(SECOND, 2, 3, 7) + _wins(THIRD, 3, 1, 3))

        places = paid_place_shares(TournamentType.TEXT, data)

        assert [(place.position, place.hotkey, place.bonus_wins) for place in places] == [
            (1, BOSS, 0),
            (2, SECOND, 3),
            (3, THIRD, 1),
        ]
        assert [place.share for place in places] == pytest.approx([0.675, 0.25, 0.075])
        assert sum(place.share for place in places) == pytest.approx(sum(get_boss_round_pair_weights(data).values()))

    def test_a_tournament_without_positions_has_none(self):
        data = _kept([])
        data.final_positions = {}

        assert paid_place_shares(TournamentType.TEXT, data) == []
        assert paid_place_shares(TournamentType.IMAGE, None) == []

    def test_a_quant_placement_override_shows_the_base_shares(self):
        tid = next(iter(_QUANT_PLACEMENT_OVERRIDES))
        first, second, third = _QUANT_PLACEMENT_OVERRIDES[tid]
        data = _kept(_wins(second, 2, 7, 7), tid=tid)
        data.winner_hotkey = first

        places = paid_place_shares(TournamentType.QUANT, data)

        assert [(place.position, place.hotkey) for place in places] == [(1, first), (2, second), (3, third)]
        assert [place.share for place in places] == pytest.approx([0.85, 0.10, 0.05])


class TestTiedScores:
    def test_tied_miners_share_the_base_shares_of_the_places_they_occupy(self):
        scores = [TournamentScore(hotkey="a", score=5.0), TournamentScore(hotkey="b", score=5.0)]

        weights = tournament_scores_to_weights(scores, prev_winner_hotkey=CHAMPION, prev_winner_won_final=True)

        assert weights == {CHAMPION: pytest.approx(0.85), "a": pytest.approx(0.075), "b": pytest.approx(0.075)}
        assert sum(weights.values()) == pytest.approx(1.0)

    def test_a_tie_across_the_last_paid_place_shares_what_is_paid(self):
        scores = [TournamentScore(hotkey=hotkey, score=score) for hotkey, score in (("a", 9.0), ("b", 5.0), ("c", 5.0))]

        weights = tournament_scores_to_weights(scores, prev_winner_hotkey=CHAMPION, prev_winner_won_final=True)

        # b and c jointly occupy places 3 and 4; only place 3 is paid.
        assert weights == {
            CHAMPION: pytest.approx(0.85),
            "a": pytest.approx(0.10),
            "b": pytest.approx(0.025),
            "c": pytest.approx(0.025),
        }


class TestWeightsFromTheAuditDataAlone:
    """An auditor rebuilds the weights from the published TournamentAuditData JSON, with no database."""

    @staticmethod
    def _audit() -> TournamentAuditData:
        text = _kept(_wins(SECOND, 2, 4, 7) + _wins(THIRD, 3, 2, 3), tid="text")
        quant = _crowned(_wins(THIRD, 3, 3, 3)).model_copy(update={"tournament_id": "quant"})
        image = _kept(_wins(SECOND, 2, 1, 3), tid="image")  # ended after round 3
        return TournamentAuditData(
            text_tournament_data=text,
            quant_tournament_data=quant,
            image_tournament_data=image,
            participants=[],
            text_tournament_weight=0.4,
            quant_tournament_weight=0.3,
            image_tournament_weight=0.3,
            burn_weight=0.0,
        )

    @staticmethod
    async def _node_weights(audit: TournamentAuditData) -> dict[str, float]:
        hotkeys = [CHAMPION, SECOND, THIRD, OTHER, BOSS]
        nodes = [MagicMock(hotkey=hotkey, node_id=index) for index, hotkey in enumerate(hotkeys)]
        with patch("validator.scoring.weights.fetch_nodes") as fetch:
            fetch._get_nodes_for_uid.return_value = nodes
            result = await get_node_weights_from_tournament_audit_data(MagicMock(), 56, audit)
        return dict(zip(hotkeys, result.node_weights))

    async def test_the_json_round_trip_gives_the_same_weights(self):
        audit = self._audit()
        # As the validator uploads it (weights._upload_results_to_s3) and the auditor reads it back (ops/auditing/audit.py).
        uploaded = json.dumps({"tournament_audit_data": audit.model_dump()})
        rebuilt = TournamentAuditData(**json.loads(uploaded)["tournament_audit_data"])

        assert rebuilt == audit
        assert rebuilt.text_tournament_data.boss_head_to_heads == audit.text_tournament_data.boss_head_to_heads
        assert await self._node_weights(rebuilt) == await self._node_weights(audit)

    async def test_the_weights_carry_the_bonuses(self):
        weights = await self._node_weights(self._audit())

        text = {CHAMPION: 0.85 - 0.20 - 0.05, SECOND: 0.10 + 0.20, THIRD: 0.05 + 0.05}
        quant = {SECOND: 0.85 - 0.075, CHAMPION: 0.10, THIRD: 0.05 + 0.075}
        image = {CHAMPION: 0.85 - 0.05, SECOND: 0.10 + 0.05, THIRD: 0.05}
        for hotkey in (CHAMPION, SECOND, THIRD):
            assert weights[hotkey] == pytest.approx(0.4 * text[hotkey] + 0.3 * quant[hotkey] + 0.3 * image[hotkey])
        assert sum(weights.values()) == pytest.approx(1.0)

    async def test_audit_data_without_the_field_pays_the_base_shares(self):
        payload = self._audit().model_dump(mode="json")
        for key in ("text_tournament_data", "quant_tournament_data", "image_tournament_data"):
            del payload[key]["boss_head_to_heads"]

        weights = await self._node_weights(TournamentAuditData.model_validate(payload))

        assert weights[CHAMPION] == pytest.approx(0.4 * 0.85 + 0.3 * 0.10 + 0.3 * 0.85)
        assert weights[SECOND] == pytest.approx(0.4 * 0.10 + 0.3 * 0.85 + 0.3 * 0.10)
        assert weights[THIRD] == pytest.approx(0.05)

"""The switch from the participation-driven split to the fixed split with a burn, and the place shares by creation date.

The switch is decided by the tournaments, never by the clock: the fixed split is paid once the latest completed text and
compression tournaments were both created at or after EMISSION_SPLIT_EFFECTIVE_FROM. Until then every pool, the image pool
and the balancer are as before. A tournament's place shares follow its own creation date.
"""

import json
import logging
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from itertools import product
from unittest.mock import AsyncMock
from unittest.mock import MagicMock
from unittest.mock import patch

import pytest

import validator.scoring.constants as cts
from core.models.tournament_models import TournamentType
from validator.scoring import emission_balance
from validator.scoring import weights as weights_module
from validator.scoring.emission_balance import burn_share
from validator.scoring.emission_balance import compute_dynamic_base_weights
from validator.scoring.emission_balance import fixed_split
from validator.scoring.emission_balance import fixed_split_active
from validator.scoring.emission_balance import max_weight_by_type
from validator.scoring.tournaments import LEGACY_PLACE_SHARES
from validator.scoring.tournaments import PLACE_SHARES
from validator.scoring.tournaments import PLACE_SHARES_BEFORE_AFFINE_PRIZE_RAISE
from validator.scoring.tournaments import created_under_fixed_split
from validator.scoring.tournaments import get_boss_round_pair_weights
from validator.scoring.tournaments import paid_place_shares
from validator.scoring.tournaments import place_share
from validator.scoring.tournaments import place_share_rule
from validator.scoring.weights import build_tournament_audit_data
from validator.scoring.weights import get_node_weights_from_tournament_audit_data
from validator.scoring.weights import get_tournament_burn_details
from validator.tournament.models import BossHeadToHeadRecord
from validator.tournament.models import HeadToHeadOutcome
from validator.tournament.models import PlaceBonusWins
from validator.tournament.models import TournamentAuditData
from validator.tournament.models import TournamentData
from validator.tournament.models import TournamentParticipant
from validator.tournament.models import TournamentResults
from validator.tournament.models import TournamentResultsWithWinners
from validator.tournament.models import TournamentStatus


TEXT = TournamentType.TEXT
QUANT = TournamentType.QUANT
IMAGE = TournamentType.IMAGE
BURN = "burn_hotkey"

EFFECTIVE = cts.EMISSION_SPLIT_EFFECTIVE_FROM
OLD = datetime(2026, 12, 14, 8, 0, tzinfo=timezone.utc)
NEW = datetime(2026, 12, 21, 8, 0, tzinfo=timezone.utc)

# Rolling contender counts of the participation split, as the weight setter logged them on 2026-12-15.
LIVE_COUNTS = {TEXT: [5], QUANT: [16], IMAGE: [8]}
PARTICIPATION_SPLIT = compute_dynamic_base_weights({TEXT: 5, QUANT: 16, IMAGE: 8})


def _completed(tournament_type: TournamentType, created_at: datetime | None, winner: str, base_winner: str):
    return TournamentData(
        tournament_id=f"{tournament_type.value}_{'new' if created_at and created_at >= EFFECTIVE else 'old'}",
        tournament_type=tournament_type,
        status=TournamentStatus.COMPLETED,
        base_winner_hotkey=base_winner,
        winner_hotkey=winner,
        created_at=created_at,
    )


def _latest(created: dict[TournamentType, datetime | None]) -> dict[TournamentType, TournamentData]:
    """The latest completed tournament of each type in ``created``. Text was kept by its boss (paid to "champ"); the
    challenger took the compression crown; image has two finishers."""
    winners = {TEXT: (BURN, "champ"), QUANT: ("q1", "q_champ"), IMAGE: ("i1", "i1")}
    return {t: _completed(t, created_at, *winners[t]) for t, created_at in created.items()}


PLACES = {
    TEXT: {BURN: 1, "t2": 2, "t3": 3, "t4": 4},
    QUANT: {"q1": 1, "q2": 2, "q3": 3},
    IMAGE: {"i1": 1, "i2": 2},
}
HOTKEYS = ["champ", "t2", "t3", "t4", "q1", "q2", "q3", "i1", "i2", BURN]


def _patched(latest: dict[TournamentType, TournamentData], contenders: AsyncMock, participants: list[str] | None = None):
    by_id = {tournament.tournament_id: tournament for tournament in latest.values()}

    async def latest_completed(psql_db, tournament_type, exclude_tournament_id=None):
        return latest.get(tournament_type)

    async def results(tournament_id, psql_db):
        return TournamentResults(tournament_id=tournament_id, rounds=[])

    async def placed(tournament_id, psql_db):
        return [
            TournamentParticipant(tournament_id=tournament_id, hotkey=hotkey, final_position=position)
            for hotkey, position in PLACES[by_id[tournament_id].tournament_type].items()
        ]

    return (
        patch("validator.scoring.weights.get_latest_completed_tournament", latest_completed),
        patch("validator.scoring.emission_balance.get_latest_completed_tournament", latest_completed),
        patch("validator.scoring.weights.get_tournament_full_results", results),
        patch("validator.scoring.weights.get_tournament_participants", placed),
        patch("validator.scoring.weights.get_boss_rank_comparisons", AsyncMock(return_value=[])),
        patch("validator.scoring.weights.get_boss_head_to_heads", AsyncMock(return_value=[])),
        patch("validator.scoring.weights.get_active_tournament_participants", AsyncMock(return_value=participants or [])),
        patch("validator.scoring.weights.get_weekly_task_participation_data", AsyncMock(return_value=[])),
        patch("validator.scoring.emission_balance.get_recent_contender_counts", contenders),
    )


def _live_contenders() -> AsyncMock:
    async def counts(psql_db, tournament_type):
        return LIVE_COUNTS[tournament_type]

    return AsyncMock(side_effect=counts)


async def _audit(created: dict[TournamentType, datetime | None], participants: list[str] | None = None, contenders=None):
    contenders = contenders or _live_contenders()
    patches = _patched(_latest(created), contenders, participants)
    for item in patches:
        item.start()
    try:
        return await build_tournament_audit_data(MagicMock())
    finally:
        for item in patches:
            item.stop()


async def _node_weights(audit: TournamentAuditData, hotkeys: list[str] = HOTKEYS) -> dict[str, float]:
    nodes = [MagicMock(hotkey=hotkey, node_id=index) for index, hotkey in enumerate(hotkeys)]
    with (
        patch("validator.scoring.weights.fetch_nodes") as fetch,
        patch("validator.scoring.weights.cts.EMISSION_BURN_HOTKEY", BURN),
    ):
        fetch._get_nodes_for_uid.return_value = nodes
        result = await get_node_weights_from_tournament_audit_data(MagicMock(), 1, audit)
    return dict(zip(hotkeys, result.node_weights))


ALL_OLD = {TEXT: OLD, QUANT: OLD, IMAGE: OLD}
ALL_SWITCHED = {TEXT: NEW, QUANT: NEW, IMAGE: OLD}
ONLY_TEXT_NEW = {TEXT: NEW, QUANT: OLD, IMAGE: OLD}
ONLY_QUANT_NEW = {TEXT: OLD, QUANT: NEW, IMAGE: OLD}
EVERY_STATE = [ALL_OLD, ONLY_TEXT_NEW, ONLY_QUANT_NEW, ALL_SWITCHED]
EVERY_STATE_IDS = ["old", "text", "quant", "new"]


class TestTheConstants:
    def test_the_fixed_split(self):
        assert cts.EMISSION_TEXT_SHARE == 0.375
        assert cts.EMISSION_QUANT_SHARE == 0.325
        assert cts.EMISSION_IMAGE_SHARE == 0.0
        assert cts.EMISSION_BURN_SHARE == pytest.approx(0.30, abs=1e-12)
        assert fixed_split() == {TEXT: 0.375, QUANT: 0.325, IMAGE: 0.0}
        assert burn_share(fixed_split()) == pytest.approx(0.30, abs=1e-12)
        assert max_weight_by_type(fixed=True) == fixed_split()

    def test_the_effective_date_is_monday_21_december_2026_utc(self):
        assert EFFECTIVE == datetime(2026, 12, 21, tzinfo=timezone.utc)
        assert EFFECTIVE.weekday() == 0

    def test_the_participation_split_is_untouched(self):
        assert (cts.TOURNAMENT_TEXT_WEIGHT, cts.TOURNAMENT_QUANT_WEIGHT, cts.TOURNAMENT_IMAGE_WEIGHT) == (0.225, 0.175, 0.155)
        assert cts.EMISSION_FLEX_POOL == pytest.approx(0.445)
        assert max_weight_by_type() == {
            TEXT: cts.MAX_TEXT_TOURNAMENT_WEIGHT,
            QUANT: cts.MAX_QUANT_TOURNAMENT_WEIGHT,
            IMAGE: cts.MAX_IMAGE_TOURNAMENT_WEIGHT,
        }

    def test_burn_share_is_never_negative(self):
        assert burn_share({TEXT: 0.6, QUANT: 0.5, IMAGE: 0.2}) == 0.0
        assert burn_share(PARTICIPATION_SPLIT) == pytest.approx(0.0, abs=1e-12)


class TestCreatedUnderFixedSplit:
    def test_the_instant_itself_counts(self):
        assert created_under_fixed_split(EFFECTIVE)
        assert not created_under_fixed_split(EFFECTIVE - timedelta(microseconds=1))

    def test_a_naive_timestamp_is_utc(self):
        assert created_under_fixed_split(datetime(2026, 12, 21, 0, 0))
        assert not created_under_fixed_split(datetime(2026, 12, 20, 23, 59, 59))

    def test_another_timezone_is_compared_as_an_instant(self):
        plus_two = timezone(timedelta(hours=2))
        assert not created_under_fixed_split(datetime(2026, 12, 21, 1, 0, tzinfo=plus_two))
        assert created_under_fixed_split(datetime(2026, 12, 21, 2, 0, tzinfo=plus_two))

    def test_an_unknown_creation_time_does_not(self):
        assert not created_under_fixed_split(None)


class TestTheSwitch:
    @pytest.mark.parametrize(
        ("created", "active"),
        [
            (ALL_OLD, False),
            (ONLY_TEXT_NEW, False),
            (ONLY_QUANT_NEW, False),
            (ALL_SWITCHED, True),
            ({TEXT: NEW, QUANT: NEW}, True),
            ({TEXT: EFFECTIVE, QUANT: EFFECTIVE, IMAGE: OLD}, True),
            ({TEXT: NEW, IMAGE: OLD}, False),
            ({QUANT: NEW, IMAGE: OLD}, False),
            ({TEXT: NEW, QUANT: None, IMAGE: OLD}, False),
            ({}, False),
            # An image tournament never decides it.
            ({TEXT: OLD, QUANT: OLD, IMAGE: NEW}, False),
            ({TEXT: NEW, QUANT: OLD, IMAGE: NEW}, False),
        ],
    )
    async def test_it_needs_both_text_and_compression_created_from_the_effective_date(self, created, active):
        latest = _latest(created)

        async def latest_completed(psql_db, tournament_type, exclude_tournament_id=None):
            return latest.get(tournament_type)

        with patch("validator.scoring.emission_balance.get_latest_completed_tournament", latest_completed):
            assert await fixed_split_active(MagicMock()) is active

    @pytest.mark.parametrize("now", [OLD, datetime(2026, 12, 18, 15, 0, tzinfo=timezone.utc), NEW, datetime(2027, 6, 1)])
    async def test_the_clock_does_not_decide_it(self, monkeypatch, now):
        """Deployed before or after any date, old tournaments keep the old split and new ones get the fixed split."""

        class FrozenDatetime(datetime):
            @classmethod
            def now(cls, tz=None):
                return now

        monkeypatch.setattr("validator.scoring.tournaments.datetime", FrozenDatetime)

        before = await _audit(ALL_OLD)
        after = await _audit(ALL_SWITCHED)

        assert before.burn_weight == 0.0
        assert before.image_tournament_weight == pytest.approx(PARTICIPATION_SPLIT[IMAGE])
        assert after.burn_weight == pytest.approx(0.30)
        assert after.image_tournament_weight == 0.0


class TestBeforeTheSwitch:
    @pytest.mark.parametrize("created", [ALL_OLD, ONLY_TEXT_NEW, ONLY_QUANT_NEW], ids=["all_old", "text_new", "quant_new"])
    async def test_the_pools_are_the_participation_split_with_no_burn(self, created):
        audit = await _audit(created)

        assert audit.text_tournament_weight == PARTICIPATION_SPLIT[TEXT]
        assert audit.quant_tournament_weight == PARTICIPATION_SPLIT[QUANT]
        assert audit.image_tournament_weight == PARTICIPATION_SPLIT[IMAGE]
        assert audit.burn_weight == 0.0
        # The logged split of 2026-12-15.
        assert audit.text_tournament_weight == pytest.approx(0.4737, abs=5e-5)
        assert audit.quant_tournament_weight == pytest.approx(0.2331, abs=5e-5)
        assert audit.image_tournament_weight == pytest.approx(0.2932, abs=5e-5)

    async def test_the_balancer_still_moves_the_pools(self):
        async def counts(psql_db, tournament_type):
            return {TEXT: [20], QUANT: [3], IMAGE: [8]}[tournament_type]

        audit = await _audit(ALL_OLD, contenders=AsyncMock(side_effect=counts))

        expected = compute_dynamic_base_weights({TEXT: 20, QUANT: 3, IMAGE: 8})
        assert audit.text_tournament_weight == expected[TEXT]
        assert audit.quant_tournament_weight == expected[QUANT] > PARTICIPATION_SPLIT[QUANT]

    async def test_every_place_is_paid_as_before_the_image_champion_included(self):
        audit = await _audit(ALL_OLD)
        weights = await _node_weights(audit)

        text, quant, image = PARTICIPATION_SPLIT[TEXT], PARTICIPATION_SPLIT[QUANT], PARTICIPATION_SPLIT[IMAGE]
        assert weights["champ"] == pytest.approx(0.85 * text)
        assert weights["t2"] == pytest.approx(0.10 * text)
        assert weights["t3"] == pytest.approx(0.05 * text)
        assert weights["t4"] == 0.0
        assert weights["q1"] == pytest.approx(0.85 * quant)
        assert weights["q2"] == pytest.approx(0.10 * quant)
        assert weights["q3"] == pytest.approx(0.05 * quant)
        assert weights["i1"] == pytest.approx(0.90 * image)
        assert weights["i2"] == pytest.approx(0.10 * image)
        assert weights[BURN] == pytest.approx(0.0, abs=1e-12)
        assert sum(weights.values()) == pytest.approx(1.0, abs=1e-12)

    async def test_the_payload_of_a_tournament_without_a_creation_time_pays_exactly_the_same(self):
        """What a validator on the previous code uploads: no created_at. It is paid the three places."""
        with_dates = await _audit(ALL_OLD)
        without = with_dates.model_copy(deep=True)
        for data in (without.text_tournament_data, without.quant_tournament_data, without.image_tournament_data):
            data.created_at = None

        assert await _node_weights(without) == await _node_weights(with_dates)

    async def test_burn_details_report_the_participation_split(self):
        patches = _patched(_latest(ALL_OLD), _live_contenders())
        for item in patches:
            item.start()
        try:
            burn = await get_tournament_burn_details(MagicMock())
        finally:
            for item in patches:
                item.stop()

        assert burn.burn_weight == 0.0
        assert burn.image_tournament_weight == PARTICIPATION_SPLIT[IMAGE]
        cap = cts.MAX_TEXT_TOURNAMENT_WEIGHT
        assert burn.text_burn_proportion == pytest.approx((cap - PARTICIPATION_SPLIT[TEXT]) / cap)


class TestMixedState:
    """One type's new tournament is complete, the other's is not: the pools stay the participation split."""

    async def test_text_complete_first(self):
        audit = await _audit(ONLY_TEXT_NEW)
        weights = await _node_weights(audit)

        text, quant, image = PARTICIPATION_SPLIT[TEXT], PARTICIPATION_SPLIT[QUANT], PARTICIPATION_SPLIT[IMAGE]
        assert audit.burn_weight == 0.0
        # The new text tournament pays its own place shares from the old pool; 3rd is not paid.
        assert weights["champ"] == pytest.approx(0.95 * text)
        assert weights["t2"] == pytest.approx(0.05 * text)
        assert weights["t3"] == 0.0
        # The older compression and image tournaments are paid as before.
        assert weights["q1"] == pytest.approx(0.85 * quant)
        assert weights["q2"] == pytest.approx(0.10 * quant)
        assert weights["q3"] == pytest.approx(0.05 * quant)
        assert weights["i1"] == pytest.approx(0.90 * image)
        assert weights["i2"] == pytest.approx(0.10 * image)
        assert weights[BURN] == pytest.approx(0.0, abs=1e-12)
        assert sum(weights.values()) == pytest.approx(1.0, abs=1e-12)

    async def test_compression_complete_first(self):
        audit = await _audit(ONLY_QUANT_NEW)
        weights = await _node_weights(audit)

        text, quant, image = PARTICIPATION_SPLIT[TEXT], PARTICIPATION_SPLIT[QUANT], PARTICIPATION_SPLIT[IMAGE]
        assert audit.burn_weight == 0.0
        assert weights["champ"] == pytest.approx(0.85 * text)
        assert weights["t3"] == pytest.approx(0.05 * text)
        assert weights["q1"] == pytest.approx(0.95 * quant)
        assert weights["q2"] == pytest.approx(0.05 * quant)
        assert weights["q3"] == 0.0
        assert weights["i1"] == pytest.approx(0.90 * image)
        assert sum(weights.values()) == pytest.approx(1.0, abs=1e-12)


class TestAfterTheSwitch:
    async def test_the_pools_are_the_fixed_split_and_the_rest_is_burned(self):
        audit = await _audit(ALL_SWITCHED)

        assert audit.text_tournament_weight == 0.375
        assert audit.quant_tournament_weight == 0.325
        assert audit.image_tournament_weight == 0.0
        assert audit.burn_weight == pytest.approx(0.30, abs=1e-12)

    async def test_the_balancer_moves_nothing_and_is_not_read(self):
        contenders = AsyncMock(return_value=[1000])

        audit = await _audit(ALL_SWITCHED, contenders=contenders)

        contenders.assert_not_awaited()
        assert (audit.text_tournament_weight, audit.quant_tournament_weight, audit.image_tournament_weight) == (0.375, 0.325, 0.0)

    async def test_two_places_are_paid_the_image_champion_nothing_and_the_burn_node_the_rest(self):
        audit = await _audit(ALL_SWITCHED)
        weights = await _node_weights(audit)

        assert weights["champ"] == pytest.approx(0.95 * 0.375)
        assert weights["t2"] == pytest.approx(0.05 * 0.375)
        assert weights["t3"] == 0.0
        assert weights["q1"] == pytest.approx(0.95 * 0.325)
        assert weights["q2"] == pytest.approx(0.05 * 0.325)
        assert weights["q3"] == 0.0
        # The last completed image tournament is still in the payload; its pool is 0.
        assert audit.image_tournament_data is not None
        assert weights["i1"] == 0.0
        assert weights["i2"] == 0.0
        assert weights[BURN] == pytest.approx(0.30)
        assert sum(weights.values()) == pytest.approx(1.0, abs=1e-12)

    async def test_participants_scale_the_pools_and_the_burn_alike(self):
        participants = ["champ", "t2", "t3", "q1"]
        audit = await _audit(ALL_SWITCHED, participants=participants)
        weights = await _node_weights(audit)

        scale = 1.0 - len(participants) * cts.TOURNAMENT_PARTICIPATION_WEIGHT
        assert weights["champ"] == pytest.approx(0.95 * 0.375 * scale + cts.TOURNAMENT_PARTICIPATION_WEIGHT)
        assert weights["t3"] == pytest.approx(cts.TOURNAMENT_PARTICIPATION_WEIGHT)
        assert weights[BURN] == pytest.approx(0.30 * scale)
        assert sum(weights.values()) == pytest.approx(1.0, abs=1e-12)

    async def test_an_unregistered_winner_leaves_its_share_to_the_burn_node(self):
        audit = await _audit(ALL_SWITCHED)
        weights = await _node_weights(audit, [hotkey for hotkey in HOTKEYS if hotkey != "q1"])

        assert weights[BURN] == pytest.approx(0.30 + 0.95 * 0.325)
        assert sum(weights.values()) == pytest.approx(1.0, abs=1e-12)

    async def test_burn_details_report_no_unused_pool(self):
        patches = _patched(_latest(ALL_SWITCHED), _live_contenders())
        for item in patches:
            item.start()
        try:
            burn = await get_tournament_burn_details(MagicMock())
        finally:
            for item in patches:
                item.stop()

        assert burn.burn_weight == pytest.approx(0.30, abs=1e-12)
        assert (burn.text_burn_proportion, burn.quant_burn_proportion, burn.image_burn_proportion) == (0.0, 0.0, 0.0)


class TestSumsNeverExceedOne:
    @pytest.mark.parametrize("created", EVERY_STATE, ids=EVERY_STATE_IDS)
    @pytest.mark.parametrize("counts", list(product([None, 3, 16, 1000], repeat=3)))
    @pytest.mark.parametrize("participant_count", [0, 40])
    async def test_pools_burn_and_node_weights(self, created, counts, participant_count):
        by_type = dict(zip((TEXT, QUANT, IMAGE), counts))

        async def contenders(psql_db, tournament_type):
            return [by_type[tournament_type]] if by_type[tournament_type] else []

        participants = HOTKEYS[:4] + [f"extra_{index}" for index in range(participant_count)]
        audit = await _audit(created, participants=participants[:participant_count], contenders=AsyncMock(side_effect=contenders))

        pools = (audit.text_tournament_weight, audit.quant_tournament_weight, audit.image_tournament_weight)
        assert all(pool >= 0.0 for pool in pools)
        assert audit.burn_weight >= 0.0
        assert sum(pools) <= 1.0 + 1e-12
        assert sum(pools) + audit.burn_weight == pytest.approx(1.0, abs=1e-12)

        weights = await _node_weights(audit, HOTKEYS + participants[4:participant_count])
        # The burn node is paid what the places leave, which can be float noise below zero when they take a whole pool.
        assert all(weight >= -1e-12 for weight in weights.values())
        assert sum(weights.values()) <= 1.0 + 1e-9
        assert sum(weights.values()) == pytest.approx(1.0, abs=1e-9)

    async def test_pools_that_overfill_the_pie_are_refused(self):
        overfull = ({TEXT: 0.6, QUANT: 0.5, IMAGE: 0.2}, False)
        with patch("validator.scoring.weights.get_emission_base_weights", AsyncMock(return_value=overfull)):
            with pytest.raises(ValueError):
                await get_tournament_burn_details(MagicMock())

    async def test_a_negative_pool_is_refused(self):
        negative = ({TEXT: 1.2, QUANT: -0.2, IMAGE: 0.0}, False)
        with patch("validator.scoring.weights.get_emission_base_weights", AsyncMock(return_value=negative)):
            with pytest.raises(ValueError):
                await get_tournament_burn_details(MagicMock())


def _data(created_at: datetime | None, second_wins: int = 0, third_wins: int = 0, places: int = 4):
    """A tournament the boss kept, with ``second_wins`` and ``third_wins`` stored wins against the boss."""
    positions = {BURN: 1, "second": 2, "third": 3, "fourth": 4}
    records = [
        BossHeadToHeadRecord(
            hotkey=hotkey, final_position=position, task_id=f"{hotkey}_{index}", round_number=1, outcome=HeadToHeadOutcome.WIN
        )
        for hotkey, position, wins in (("second", 2, second_wins), ("third", 3, third_wins))
        for index in range(wins)
    ]
    return TournamentResultsWithWinners(
        tournament_id="tourn",
        rounds=[],
        winner_hotkey=BURN,
        base_winner_hotkey="champ",
        final_positions={hotkey: position for hotkey, position in positions.items() if position <= places},
        created_at=created_at,
        boss_head_to_heads=records,
    )


@pytest.fixture
def burn_hotkey():
    with patch("validator.scoring.tournaments.cts.EMISSION_BURN_HOTKEY", BURN):
        yield


class TestPlaceSharesByCreationDate:
    def test_the_rule_follows_the_creation_date(self):
        # From EFFECTIVE the fixed-split place shares; until the 4 January 2027 tournaments with the 10-point Affine prize.
        assert place_share_rule(NEW) is PLACE_SHARES_BEFORE_AFFINE_PRIZE_RAISE
        assert place_share_rule(EFFECTIVE) is PLACE_SHARES_BEFORE_AFFINE_PRIZE_RAISE
        assert place_share_rule(cts.AFFINE_TASK_IFEVAL_AND_PRIZE_EFFECTIVE_FROM) is PLACE_SHARES
        assert place_share_rule(OLD) is LEGACY_PLACE_SHARES
        assert place_share_rule(None) is LEGACY_PLACE_SHARES
        assert PLACE_SHARES.paid_ranks == 2
        assert LEGACY_PLACE_SHARES.paid_ranks == 3

    @pytest.mark.parametrize(
        ("wins", "second"),
        [(0, 0.05), (1, 0.10), (2, 0.15), (3, 0.20), (4, 0.25), (5, 0.25), (9, 0.25)],
    )
    def test_second_starts_at_five_percent_gains_five_points_a_win_and_stops_at_a_quarter(self, wins, second):
        bonus = PlaceBonusWins(second=wins, third=3)

        shares = [place_share(3, position, bonus, PLACE_SHARES) for position in (1, 2, 3, 4)]

        assert shares[1] == pytest.approx(second)
        assert shares[0] == pytest.approx(1.0 - second)
        assert shares[2] == 0.0
        assert shares[3] == 0.0
        assert sum(shares) == pytest.approx(1.0, abs=1e-12)

    def test_first_is_paid_ninety_five_percent_at_the_start(self):
        assert place_share(2, 1, rule=PLACE_SHARES) == pytest.approx(0.95)
        assert place_share(3, 1, rule=PLACE_SHARES) == pytest.approx(0.95)

    def test_a_lone_finisher_takes_the_pool(self):
        assert place_share(1, 1, PlaceBonusWins(second=4), PLACE_SHARES) == 1.0

    def test_without_a_rule_the_legacy_shares_are_paid(self):
        assert [place_share(3, position) for position in (1, 2, 3)] == pytest.approx([0.85, 0.10, 0.05])
        assert [place_share(3, position, rule=LEGACY_PLACE_SHARES) for position in (1, 2, 3)] == pytest.approx(
            [0.85, 0.10, 0.05]
        )

    @pytest.mark.parametrize(("wins", "second"), [(0, 0.05), (2, 0.15), (4, 0.25), (6, 0.25)])
    def test_a_new_tournament_pays_two_places(self, burn_hotkey, wins, second):
        weights = get_boss_round_pair_weights(_data(NEW, second_wins=wins, third_wins=3))

        assert weights == {"champ": pytest.approx(1.0 - second), "second": pytest.approx(second)}
        assert sum(weights.values()) == pytest.approx(1.0, abs=1e-12)

    @pytest.mark.parametrize("created_at", [OLD, None])
    def test_an_old_tournament_still_pays_three_places_with_their_bonuses(self, burn_hotkey, created_at):
        weights = get_boss_round_pair_weights(_data(created_at, second_wins=6, third_wins=3))

        assert weights == {
            "champ": pytest.approx(0.475),
            "second": pytest.approx(0.40),
            "third": pytest.approx(0.125),
        }

    def test_a_new_tournament_with_two_finishers(self, burn_hotkey):
        weights = get_boss_round_pair_weights(_data(NEW, second_wins=1, places=2))

        assert weights == {"champ": pytest.approx(0.90), "second": pytest.approx(0.10)}

    def test_a_new_tournament_with_no_stored_positions_pays_the_champion_alone(self, burn_hotkey):
        data = _data(NEW).model_copy(update={"final_positions": {}})

        assert get_boss_round_pair_weights(data) == {"champ": 1.0}

    def test_the_displayed_places_match_what_is_paid(self, burn_hotkey):
        new = paid_place_shares(TEXT, _data(NEW, second_wins=2, third_wins=1))
        old = paid_place_shares(TEXT, _data(OLD, second_wins=2, third_wins=1))

        assert [(place.position, place.share) for place in new] == [(1, pytest.approx(0.85)), (2, pytest.approx(0.15))]
        assert [(place.position, place.share) for place in old] == [
            (1, pytest.approx(0.725)),
            (2, pytest.approx(0.20)),
            (3, pytest.approx(0.075)),
        ]


class TestTheAuditorRebuildsTheSameWeights:
    """The auditor recomputes the node weights from the uploaded JSON alone (ops/auditing/audit.py)."""

    @staticmethod
    def _uploaded(audit: TournamentAuditData) -> TournamentAuditData:
        payload = json.dumps({"tournament_audit_data": audit.model_dump()}, default=lambda value: value.isoformat())
        return TournamentAuditData(**json.loads(payload)["tournament_audit_data"])

    @pytest.mark.parametrize("created", EVERY_STATE, ids=EVERY_STATE_IDS)
    async def test_before_during_and_after_the_switch(self, created):
        audit = await _audit(created, participants=["champ", "q1"])
        rebuilt = self._uploaded(audit)

        assert rebuilt.text_tournament_data.created_at == created[TEXT]
        assert rebuilt.quant_tournament_data.created_at == created[QUANT]
        assert await _node_weights(rebuilt) == await _node_weights(audit)

    async def test_the_place_shares_come_from_the_payload_not_from_the_auditors_database(self):
        audit = await _audit(ALL_SWITCHED)
        rebuilt = self._uploaded(audit)

        # No database is patched here: the rebuilt payload alone decides the pools, the burn and the place shares.
        weights = await _node_weights(rebuilt)

        assert weights["champ"] == pytest.approx(0.95 * 0.375)
        assert weights["t3"] == 0.0
        assert weights[BURN] == pytest.approx(0.30)


class TestAVectorThatWouldLoseTheBurnIsRefused:
    """Submitted short, a vector is normalised by the chain and the missing weight is paid to every node pro rata."""

    async def test_a_burn_weight_with_no_registered_burn_hotkey_raises(self):
        audit = await _audit(ALL_SWITCHED)

        with pytest.raises(ValueError, match="Burn hotkey is not registered"):
            await _node_weights(audit, [hotkey for hotkey in HOTKEYS if hotkey != BURN])

    async def test_no_burn_weight_and_no_burn_hotkey_is_fine_while_every_share_is_paid(self):
        audit = await _audit(ALL_OLD)

        weights = await _node_weights(audit, [hotkey for hotkey in HOTKEYS if hotkey != BURN])

        assert sum(weights.values()) == pytest.approx(1.0, abs=1e-12)

    async def test_a_vector_that_does_not_sum_to_one_raises(self):
        """Before the switch, with no burn hotkey to take an unregistered winner's share."""
        audit = await _audit(ALL_OLD)

        with pytest.raises(ValueError, match="Node weights sum to"):
            await _node_weights(audit, [hotkey for hotkey in HOTKEYS if hotkey not in (BURN, "q1")])

    async def test_pools_that_overfill_the_vector_raise(self):
        audit = await _audit(ALL_SWITCHED)
        audit.text_tournament_weight = 0.5

        with pytest.raises(ValueError, match="Node weights sum to"):
            await _node_weights(audit)

    @pytest.mark.parametrize("created", [ALL_OLD, ALL_SWITCHED], ids=["old", "new"])
    @pytest.mark.parametrize("unpaid", [1, 9, 30])
    async def test_unpaid_participants_leave_their_participation_weight_to_the_burn_node(self, created, unpaid):
        """Deregistered participants and the burn hotkey itself: each would shorten the vector by one participation
        weight. With nine or more of them the vector still sums to 1.0 and is not refused."""
        gone = [BURN] + [f"deregistered_{index}" for index in range(unpaid - 1)]
        audit = await _audit(created, participants=["champ", "t2"] + gone)
        without = await _audit(created, participants=["champ", "t2"])
        without.participants = audit.participants

        weights = await _node_weights(audit)

        slice_ = cts.TOURNAMENT_PARTICIPATION_WEIGHT
        scale = 1.0 - (2 + unpaid) * slice_
        assert sum(weights.values()) == pytest.approx(1.0, abs=1e-12)
        assert weights[BURN] == pytest.approx(audit.burn_weight * scale + unpaid * slice_, abs=1e-12)
        # Every other node is paid exactly what it was paid before the slices moved to the burn node.
        pool = audit.text_tournament_weight * scale
        first = 0.95 if created is ALL_SWITCHED else 0.85
        assert weights["champ"] == pytest.approx(first * pool + slice_)
        assert weights["t2"] == pytest.approx((1.0 - first - (0.0 if created is ALL_SWITCHED else 0.05)) * pool + slice_)
        assert weights["q1"] == pytest.approx(first * audit.quant_tournament_weight * scale)

    async def test_with_no_burn_node_the_vector_is_short_by_the_unpaid_participation_weights_only(self):
        """Before the switch, with the burn hotkey unregistered: nine deregistered participants are not a refusal."""
        gone = [f"deregistered_{index}" for index in range(9)]
        audit = await _audit(ALL_OLD, participants=["champ"] + gone)
        registered = [hotkey for hotkey in HOTKEYS if hotkey != BURN]

        weights = await _node_weights(audit, registered)

        assert sum(weights.values()) == pytest.approx(1.0 - 9 * cts.TOURNAMENT_PARTICIPATION_WEIGHT, abs=1e-12)
        with pytest.raises(ValueError, match="Node weights sum to"):
            await _node_weights(audit, [hotkey for hotkey in registered if hotkey != "q1"])

    def test_the_tolerance_is_far_below_one_participation_weight(self):
        assert cts.WEIGHT_SUM_TOLERANCE <= cts.TOURNAMENT_PARTICIPATION_WEIGHT / 10

    async def test_the_weight_setter_submits_nothing_when_the_vector_is_refused(self):
        submit = AsyncMock(return_value=True)
        upload = AsyncMock()
        with (
            patch.object(weights_module, "build_tournament_audit_data", AsyncMock(return_value=TournamentAuditData())),
            patch.object(
                weights_module, "get_node_weights_from_tournament_audit_data", AsyncMock(side_effect=ValueError("refused"))
            ),
            patch.object(weights_module, "set_weights", submit),
            patch.object(weights_module, "_upload_results_to_s3", upload),
        ):
            with pytest.raises(ValueError):
                await weights_module._get_and_set_weights(MagicMock(), 1)

        submit.assert_not_awaited()
        upload.assert_not_awaited()


class TestTheMixedStateIsLogged:
    @pytest.fixture(autouse=True)
    def no_warning_logged_yet(self, monkeypatch):
        monkeypatch.setattr(emission_balance, "_mixed_state_warned_at", None)

    async def test_it_is_logged_once_an_hour_not_on_every_cycle(self, caplog, monkeypatch):
        clock = [1000.0]
        monkeypatch.setattr(emission_balance.time, "monotonic", lambda: clock[0])

        first = await self._warnings(ONLY_TEXT_NEW, caplog)
        caplog.clear()
        clock[0] += 300.0
        five_minutes_later = await self._warnings(ONLY_TEXT_NEW, caplog)
        caplog.clear()
        clock[0] += emission_balance._MIXED_STATE_WARNING_INTERVAL_SECONDS
        an_hour_later = await self._warnings(ONLY_TEXT_NEW, caplog)

        assert (len(first), len(five_minutes_later), len(an_hour_later)) == (1, 0, 1)

    async def _warnings(self, created, caplog) -> list[str]:
        latest = _latest(created)

        async def latest_completed(psql_db, tournament_type, exclude_tournament_id=None):
            return latest.get(tournament_type)

        with (
            caplog.at_level(logging.WARNING),
            patch("validator.scoring.emission_balance.get_latest_completed_tournament", latest_completed),
        ):
            await fixed_split_active(MagicMock())
        return [record.getMessage() for record in caplog.records if "Fixed emission split not on yet" in record.getMessage()]

    @pytest.mark.parametrize(
        ("created", "done", "waiting"),
        [(ONLY_TEXT_NEW, "text", "quant"), (ONLY_QUANT_NEW, "quant", "text"), ({TEXT: NEW, IMAGE: OLD}, "text", "quant")],
    )
    async def test_one_past_the_gate_and_the_other_not_warns(self, caplog, created, done, waiting):
        (message,) = await self._warnings(created, caplog)

        assert f"latest completed {done} tournament was created from" in message
        assert f"latest completed {waiting} tournament was not" in message

    @pytest.mark.parametrize("created", [ALL_OLD, ALL_SWITCHED, {}, {TEXT: OLD, QUANT: OLD, IMAGE: NEW}])
    async def test_neither_or_both_past_the_gate_does_not_warn(self, caplog, created):
        assert await self._warnings(created, caplog) == []

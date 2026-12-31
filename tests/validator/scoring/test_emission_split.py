"""The fixed emission split with a burn, and the place shares by creation date.

Every pool is its fixed share and the rest is burned, whatever the tournaments. A tournament's place shares follow its
own creation date: the place rules of the era it was created in.
"""

import json
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from unittest.mock import AsyncMock
from unittest.mock import MagicMock
from unittest.mock import patch

import pytest

import validator.scoring.constants as cts
from core.models.tournament_models import TournamentType
from validator.scoring import weights as weights_module
from validator.scoring.emission_balance import burn_share
from validator.scoring.emission_balance import fixed_split
from validator.scoring.emission_balance import max_weight_by_type
from validator.scoring.tournaments import LEGACY_PLACE_SHARES
from validator.scoring.tournaments import PLACE_SHARES
from validator.scoring.tournaments import PLACE_SHARES_BEFORE_AFFINE_PRIZE_RAISE
from validator.scoring.tournaments import created_under_place_shares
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

EFFECTIVE = cts.PLACE_SHARES_EFFECTIVE_FROM
OLD = datetime(2026, 12, 14, 8, 0, tzinfo=timezone.utc)
NEW = datetime(2026, 12, 21, 8, 0, tzinfo=timezone.utc)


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


def _patched(
    latest: dict[TournamentType, TournamentData],
    participants: list[str] | None = None,
    head_to_heads: dict[str, list[BossHeadToHeadRecord]] | None = None,
):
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

    async def stored_head_to_heads(tournament_id, psql_db):
        return (head_to_heads or {}).get(tournament_id, [])

    return (
        patch("validator.scoring.weights.get_latest_completed_tournament", latest_completed),
        patch("validator.scoring.weights.get_tournament_full_results", results),
        patch("validator.scoring.weights.get_tournament_participants", placed),
        patch("validator.scoring.weights.get_boss_rank_comparisons", AsyncMock(return_value=[])),
        patch("validator.scoring.weights.get_boss_head_to_heads", stored_head_to_heads),
        patch("validator.scoring.weights.get_active_tournament_participants", AsyncMock(return_value=participants or [])),
        patch("validator.scoring.weights.get_weekly_task_participation_data", AsyncMock(return_value=[])),
    )


async def _audit(
    created: dict[TournamentType, datetime | None],
    participants: list[str] | None = None,
    head_to_heads: dict[str, list[BossHeadToHeadRecord]] | None = None,
):
    patches = _patched(_latest(created), participants, head_to_heads)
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


def _uploaded(audit: TournamentAuditData) -> TournamentAuditData:
    """The payload as the auditor reads it back from the uploaded JSON (ops/auditing/audit.py)."""
    payload = json.dumps({"tournament_audit_data": audit.model_dump()}, default=lambda value: value.isoformat())
    return TournamentAuditData(**json.loads(payload)["tournament_audit_data"])


# Text and compression created under the current place shares; the last completed image tournament is older.
CURRENT = {TEXT: NEW, QUANT: NEW, IMAGE: OLD}
ALL_OLD = {TEXT: OLD, QUANT: OLD, IMAGE: OLD}


class TestTheConstants:
    def test_the_fixed_split(self):
        assert cts.EMISSION_TEXT_SHARE == 0.375
        assert cts.EMISSION_QUANT_SHARE == 0.325
        assert cts.EMISSION_IMAGE_SHARE == 0.0
        assert cts.EMISSION_BURN_SHARE == pytest.approx(0.30, abs=1e-12)
        assert fixed_split() == {TEXT: 0.375, QUANT: 0.325, IMAGE: 0.0}
        assert burn_share(fixed_split()) == pytest.approx(0.30, abs=1e-12)
        assert max_weight_by_type() == fixed_split()

    def test_the_place_shares_date_is_monday_21_december_2026_utc(self):
        assert EFFECTIVE == datetime(2026, 12, 21, tzinfo=timezone.utc)
        assert EFFECTIVE.weekday() == 0

    def test_burn_share_is_never_negative(self):
        assert burn_share({TEXT: 0.6, QUANT: 0.5, IMAGE: 0.2}) == 0.0


class TestCreatedUnderPlaceShares:
    def test_the_instant_itself_counts(self):
        assert created_under_place_shares(EFFECTIVE)
        assert not created_under_place_shares(EFFECTIVE - timedelta(microseconds=1))

    def test_a_naive_timestamp_is_utc(self):
        assert created_under_place_shares(datetime(2026, 12, 21, 0, 0))
        assert not created_under_place_shares(datetime(2026, 12, 20, 23, 59, 59))

    def test_another_timezone_is_compared_as_an_instant(self):
        plus_two = timezone(timedelta(hours=2))
        assert not created_under_place_shares(datetime(2026, 12, 21, 1, 0, tzinfo=plus_two))
        assert created_under_place_shares(datetime(2026, 12, 21, 2, 0, tzinfo=plus_two))

    def test_an_unknown_creation_time_does_not(self):
        assert not created_under_place_shares(None)


class TestProdOn25December:
    """Prod as the gates were removed: the latest completed text and compression tournaments were created on 21 December,
    the last completed image tournament before it. Text was kept by its boss with one boss-beating win for 2nd; the
    challenger took the compression crown. These are the weights the date-gated code paid for that state."""

    HEAD_TO_HEADS = {
        "text_new": [
            BossHeadToHeadRecord(hotkey="t2", final_position=2, task_id="t2_r1", round_number=1, outcome=HeadToHeadOutcome.WIN),
            BossHeadToHeadRecord(
                hotkey="t2", final_position=2, task_id="t2_r2", round_number=2, outcome=HeadToHeadOutcome.BEYOND
            ),
        ],
    }

    async def test_the_pools_are_the_fixed_split_and_the_rest_is_burned(self):
        audit = await _audit(CURRENT, head_to_heads=self.HEAD_TO_HEADS)

        assert audit.text_tournament_weight == 0.375
        assert audit.quant_tournament_weight == 0.325
        assert audit.image_tournament_weight == 0.0
        assert audit.burn_weight == pytest.approx(0.30, abs=1e-12)

    async def test_the_node_weights(self):
        audit = await _audit(CURRENT, head_to_heads=self.HEAD_TO_HEADS)
        weights = await _node_weights(audit)

        assert weights["champ"] == pytest.approx(0.90 * 0.375)
        assert weights["t2"] == pytest.approx(0.10 * 0.375)
        assert weights["t3"] == 0.0
        assert weights["t4"] == 0.0
        assert weights["q1"] == pytest.approx(0.95 * 0.325)
        assert weights["q2"] == pytest.approx(0.05 * 0.325)
        assert weights["q3"] == 0.0
        assert weights["i1"] == 0.0
        assert weights["i2"] == 0.0
        assert weights[BURN] == pytest.approx(0.30)
        assert sum(weights.values()) == pytest.approx(1.0, abs=1e-12)

    async def test_the_auditor_rebuilds_the_same_weights(self):
        audit = await _audit(CURRENT, participants=["champ", "q1"], head_to_heads=self.HEAD_TO_HEADS)

        assert await _node_weights(_uploaded(audit)) == await _node_weights(audit)


class TestTheFixedSplit:
    @pytest.mark.parametrize("created", [CURRENT, ALL_OLD, {TEXT: NEW, QUANT: OLD, IMAGE: OLD}, {}])
    async def test_the_pools_never_depend_on_the_tournaments(self, created):
        audit = await _audit(created)

        assert (audit.text_tournament_weight, audit.quant_tournament_weight, audit.image_tournament_weight) == (0.375, 0.325, 0.0)
        assert audit.burn_weight == pytest.approx(0.30, abs=1e-12)

    async def test_two_places_are_paid_the_image_champion_nothing_and_the_burn_node_the_rest(self):
        audit = await _audit(CURRENT)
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
        audit = await _audit(CURRENT, participants=participants)
        weights = await _node_weights(audit)

        scale = 1.0 - len(participants) * cts.TOURNAMENT_PARTICIPATION_WEIGHT
        assert weights["champ"] == pytest.approx(0.95 * 0.375 * scale + cts.TOURNAMENT_PARTICIPATION_WEIGHT)
        assert weights["t3"] == pytest.approx(cts.TOURNAMENT_PARTICIPATION_WEIGHT)
        assert weights[BURN] == pytest.approx(0.30 * scale)
        assert sum(weights.values()) == pytest.approx(1.0, abs=1e-12)

    async def test_an_unregistered_winner_leaves_its_share_to_the_burn_node(self):
        audit = await _audit(CURRENT)
        weights = await _node_weights(audit, [hotkey for hotkey in HOTKEYS if hotkey != "q1"])

        assert weights[BURN] == pytest.approx(0.30 + 0.95 * 0.325)
        assert sum(weights.values()) == pytest.approx(1.0, abs=1e-12)

    async def test_burn_details_report_no_unused_pool(self):
        burn = await get_tournament_burn_details(MagicMock())

        assert burn.burn_weight == pytest.approx(0.30, abs=1e-12)
        assert (burn.text_burn_proportion, burn.quant_burn_proportion, burn.image_burn_proportion) == (0.0, 0.0, 0.0)

    async def test_a_payload_without_creation_times_is_paid_the_legacy_places(self):
        """What a validator on older code uploads: no created_at. Its places are paid the LEGACY_ shares."""
        audit = await _audit(CURRENT)
        for data in (audit.text_tournament_data, audit.quant_tournament_data, audit.image_tournament_data):
            data.created_at = None

        weights = await _node_weights(audit)

        assert weights["champ"] == pytest.approx(0.85 * 0.375)
        assert weights["t3"] == pytest.approx(0.05 * 0.375)
        assert sum(weights.values()) == pytest.approx(1.0, abs=1e-12)


class TestSumsNeverExceedOne:
    @pytest.mark.parametrize("created", [CURRENT, ALL_OLD], ids=["current", "old"])
    @pytest.mark.parametrize("participant_count", [0, 40])
    async def test_pools_burn_and_node_weights(self, created, participant_count):
        participants = HOTKEYS[:4] + [f"extra_{index}" for index in range(participant_count)]
        audit = await _audit(created, participants=participants[:participant_count])

        pools = (audit.text_tournament_weight, audit.quant_tournament_weight, audit.image_tournament_weight)
        assert all(pool >= 0.0 for pool in pools)
        assert audit.burn_weight >= 0.0
        assert sum(pools) + audit.burn_weight == pytest.approx(1.0, abs=1e-12)

        weights = await _node_weights(audit, HOTKEYS + participants[4:participant_count])
        assert all(weight >= -1e-12 for weight in weights.values())
        assert sum(weights.values()) == pytest.approx(1.0, abs=1e-9)

    async def test_pools_that_overfill_the_pie_are_refused(self):
        with patch("validator.scoring.weights.fixed_split", return_value={TEXT: 0.6, QUANT: 0.5, IMAGE: 0.2}):
            with pytest.raises(ValueError):
                await get_tournament_burn_details(MagicMock())

    async def test_a_negative_pool_is_refused(self):
        with patch("validator.scoring.weights.fixed_split", return_value={TEXT: 1.2, QUANT: -0.2, IMAGE: 0.0}):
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
        assert [place_share(3, position, rule=LEGACY_PLACE_SHARES) for position in (1, 2, 3)] == pytest.approx([0.85, 0.10, 0.05])

    @pytest.mark.parametrize(("wins", "second"), [(0, 0.05), (2, 0.15), (4, 0.25), (6, 0.25)])
    def test_a_new_tournament_pays_two_places(self, burn_hotkey, wins, second):
        weights = get_boss_round_pair_weights(_data(NEW, second_wins=wins, third_wins=3))

        assert weights == {"champ": pytest.approx(1.0 - second), "second": pytest.approx(second)}
        assert sum(weights.values()) == pytest.approx(1.0, abs=1e-12)

    @pytest.mark.parametrize("created_at", [OLD, None])
    def test_an_old_tournament_pays_three_places_with_their_bonuses(self, burn_hotkey, created_at):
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

    def test_a_past_tournament_is_shown_with_the_places_it_was_paid(self, burn_hotkey):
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

    @pytest.mark.parametrize("created", [CURRENT, ALL_OLD], ids=["current", "old"])
    async def test_from_the_uploaded_payload(self, created):
        audit = await _audit(created, participants=["champ", "q1"])
        rebuilt = _uploaded(audit)

        assert rebuilt.text_tournament_data.created_at == created[TEXT]
        assert rebuilt.quant_tournament_data.created_at == created[QUANT]
        assert await _node_weights(rebuilt) == await _node_weights(audit)

    async def test_the_place_shares_come_from_the_payload_not_from_the_auditors_database(self):
        rebuilt = _uploaded(await _audit(CURRENT))

        # No database is patched here: the rebuilt payload alone decides the pools, the burn and the place shares.
        weights = await _node_weights(rebuilt)

        assert weights["champ"] == pytest.approx(0.95 * 0.375)
        assert weights["t3"] == 0.0
        assert weights[BURN] == pytest.approx(0.30)


class TestAVectorThatWouldLoseTheBurnIsRefused:
    """Submitted short, a vector is normalised by the chain and the missing weight is paid to every node pro rata."""

    async def test_a_burn_weight_with_no_registered_burn_hotkey_raises(self):
        audit = await _audit(CURRENT)

        with pytest.raises(ValueError, match="Burn hotkey is not registered"):
            await _node_weights(audit, [hotkey for hotkey in HOTKEYS if hotkey != BURN])

    async def test_no_burn_weight_and_no_burn_hotkey_is_fine_while_every_share_is_paid(self):
        audit = await _audit(CURRENT)
        audit.burn_weight = 0.0
        audit.text_tournament_weight += 0.30

        weights = await _node_weights(audit, [hotkey for hotkey in HOTKEYS if hotkey != BURN])

        assert sum(weights.values()) == pytest.approx(1.0, abs=1e-12)

    async def test_a_vector_that_does_not_sum_to_one_raises(self):
        """With no burn weight and no burn hotkey to take an unregistered winner's share."""
        audit = await _audit(CURRENT)
        audit.burn_weight = 0.0
        audit.text_tournament_weight += 0.30

        with pytest.raises(ValueError, match="Node weights sum to"):
            await _node_weights(audit, [hotkey for hotkey in HOTKEYS if hotkey not in (BURN, "q1")])

    async def test_pools_that_overfill_the_vector_raise(self):
        audit = await _audit(CURRENT)
        audit.text_tournament_weight = 0.5

        with pytest.raises(ValueError, match="Node weights sum to"):
            await _node_weights(audit)

    @pytest.mark.parametrize("unpaid", [1, 9, 30])
    async def test_unpaid_participants_leave_their_participation_weight_to_the_burn_node(self, unpaid):
        """Deregistered participants and the burn hotkey itself: each would shorten the vector by one participation
        weight. With nine or more of them the vector still sums to 1.0 and is not refused."""
        gone = [BURN] + [f"deregistered_{index}" for index in range(unpaid - 1)]
        audit = await _audit(CURRENT, participants=["champ", "t2"] + gone)

        weights = await _node_weights(audit)

        slice_ = cts.TOURNAMENT_PARTICIPATION_WEIGHT
        scale = 1.0 - (2 + unpaid) * slice_
        assert sum(weights.values()) == pytest.approx(1.0, abs=1e-12)
        assert weights[BURN] == pytest.approx(audit.burn_weight * scale + unpaid * slice_, abs=1e-12)
        # Every other node is paid exactly what it was paid before the slices moved to the burn node.
        pool = audit.text_tournament_weight * scale
        assert weights["champ"] == pytest.approx(0.95 * pool + slice_)
        assert weights["t2"] == pytest.approx(0.05 * pool + slice_)
        assert weights["q1"] == pytest.approx(0.95 * audit.quant_tournament_weight * scale)

    async def test_with_no_burn_node_the_vector_is_short_by_the_unpaid_participation_weights_only(self):
        """No burn weight and the burn hotkey unregistered: nine deregistered participants are not a refusal."""
        gone = [f"deregistered_{index}" for index in range(9)]
        audit = await _audit(CURRENT, participants=["champ"] + gone)
        audit.burn_weight = 0.0
        audit.text_tournament_weight += 0.30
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

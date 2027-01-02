"""The Cascade split (decision of 2027-01-02): text 0.325, compression 0.25, image 0, Cascade 0.225, burn 0.20.

It is switched on by the tournaments, like the fixed split before it: once the latest completed text and compression
tournaments were both created from EMISSION_CASCADE_SPLIT_EFFECTIVE_FROM (Monday 18 January 2027). Until then the fixed
split of 2026-12-21 is paid and the Cascade pays nothing. Under it, the Cascade pool pays the payout rows of the latest
completed Cascade tournament (95/5 between 1st and 2nd, plus 2nd's bonus per task won against the boss); with no
verdict the pool is burned.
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
from validator.scoring.emission_balance import burn_share
from validator.scoring.emission_balance import cascade_split
from validator.scoring.emission_balance import cascade_split_active
from validator.scoring.emission_balance import fixed_split
from validator.scoring.emission_balance import fixed_split_for_created_at
from validator.scoring.tournaments import created_under_cascade_split
from validator.scoring.tournaments import get_cascade_tournament_weights_from_data
from validator.scoring.weights import build_tournament_audit_data
from validator.scoring.weights import get_node_weights_from_tournament_audit_data
from validator.scoring.weights import get_tournament_burn_details
from validator.side_tournament import final
from validator.tournament.models import CascadePayout
from validator.tournament.models import CascadeTournamentData
from validator.tournament.models import TournamentAuditData
from validator.tournament.models import TournamentData
from validator.tournament.models import TournamentParticipant
from validator.tournament.models import TournamentResults
from validator.tournament.models import TournamentStatus


TEXT = TournamentType.TEXT
QUANT = TournamentType.QUANT
IMAGE = TournamentType.IMAGE
CASCADE = TournamentType.CASCADE
BURN = "burn_hotkey"

EFFECTIVE = cts.EMISSION_CASCADE_SPLIT_EFFECTIVE_FROM
BEFORE = datetime(2027, 1, 11, 8, 0, tzinfo=timezone.utc)  # under the fixed split of 2026-12-21
AFTER = datetime(2027, 1, 18, 8, 0, tzinfo=timezone.utc)

PLACES = {TEXT: {"t1": 1, "t2": 2}, QUANT: {"q1": 1, "q2": 2}}
HOTKEYS = ["t1", "t2", "q1", "q2", "c1", "c2", "c_champ", BURN]


def _completed(tournament_type: TournamentType, created_at: datetime) -> TournamentData:
    return TournamentData(
        tournament_id=f"{tournament_type.value}_{created_at:%Y%m%d}",
        tournament_type=tournament_type,
        status=TournamentStatus.COMPLETED,
        winner_hotkey=f"{tournament_type.value[0]}1",
        base_winner_hotkey=f"{tournament_type.value[0]}1",
        created_at=created_at,
    )


def _rows(payouts: list[tuple[int, str, float]]) -> list[dict]:
    return [{"place": place, "hotkey": hotkey, "amount": amount} for place, hotkey, amount in payouts]


async def _audit(
    created: dict[TournamentType, datetime], payouts: list[tuple[int, str, float]] | None = None
) -> TournamentAuditData:
    """The audit payload with the latest completed text, compression and (when in ``created``) Cascade tournaments.
    ``payouts`` are the Cascade verdict's rows; None or empty: no verdict."""
    latest = {t: _completed(t, at) for t, at in created.items()}

    async def latest_completed(psql_db, tournament_type, exclude_tournament_id=None):
        return latest.get(tournament_type)

    async def results(tournament_id, psql_db):
        return TournamentResults(tournament_id=tournament_id, rounds=[])

    async def placed(tournament_id, psql_db):
        kind = TEXT if tournament_id.startswith("text") else QUANT
        return [
            TournamentParticipant(tournament_id=tournament_id, hotkey=hotkey, final_position=position)
            for hotkey, position in PLACES[kind].items()
        ]

    side_payouts = AsyncMock(return_value=_rows(payouts or []))
    with (
        patch("validator.scoring.weights.get_latest_completed_tournament", latest_completed),
        patch("validator.scoring.emission_balance.get_latest_completed_tournament", latest_completed),
        patch("validator.scoring.weights.get_tournament_full_results", results),
        patch("validator.scoring.weights.get_tournament_participants", placed),
        patch("validator.scoring.weights.get_boss_rank_comparisons", AsyncMock(return_value=[])),
        patch("validator.scoring.weights.get_boss_head_to_heads", AsyncMock(return_value=[])),
        patch("validator.scoring.weights.get_active_tournament_participants", AsyncMock(return_value=[])),
        patch("validator.scoring.weights.get_weekly_task_participation_data", AsyncMock(return_value=[])),
        patch("validator.scoring.weights.get_side_payouts", side_payouts),
    ):
        return await build_tournament_audit_data(MagicMock())


async def _node_weights(audit: TournamentAuditData, hotkeys: list[str] = HOTKEYS) -> dict[str, float]:
    nodes = [MagicMock(hotkey=hotkey, node_id=index) for index, hotkey in enumerate(hotkeys)]
    with (
        patch("validator.scoring.weights.fetch_nodes") as fetch,
        patch("validator.scoring.weights.cts.EMISSION_BURN_HOTKEY", BURN),
    ):
        fetch._get_nodes_for_uid.return_value = nodes
        result = await get_node_weights_from_tournament_audit_data(MagicMock(), 1, audit)
    weights = dict(zip(hotkeys, result.node_weights))
    assert sum(weights.values()) == pytest.approx(1.0, abs=1e-12)
    return weights


ALL_AFTER = {TEXT: AFTER, QUANT: AFTER, CASCADE: AFTER}
WEEK_ONE = final.place_payouts("c1", "c2", week_one=True, challenger_won=False, boss_owner=None)


class TestTheShares:
    def test_the_new_split(self):
        assert cts.EMISSION_TEXT_SHARE == 0.325
        assert cts.EMISSION_QUANT_SHARE == 0.25
        assert cts.EMISSION_IMAGE_SHARE == 0.0
        assert cts.EMISSION_CASCADE_SHARE == 0.225
        assert cts.EMISSION_BURN_SHARE == pytest.approx(0.20, abs=1e-12)
        assert cascade_split() == {TEXT: 0.325, QUANT: 0.25, IMAGE: 0.0, CASCADE: 0.225}

    @pytest.mark.parametrize("split", [cascade_split, fixed_split], ids=["cascade", "pre_cascade"])
    def test_pools_and_burn_sum_to_one(self, split):
        pools = split()
        assert sum(pools.values()) + burn_share(pools) == pytest.approx(1.0, abs=1e-12)
        assert all(share >= 0 for share in pools.values())

    def test_the_cascade_prize_is_the_cascade_pool(self):
        assert final.SIDE_PRIZE_SHARE == cts.EMISSION_CASCADE_SHARE
        assert final.SIDE_PLACE_SHARES == (0.95, 0.05)

    def test_the_effective_date_is_monday_18_january_2027_utc(self):
        assert EFFECTIVE == datetime(2027, 1, 18, tzinfo=timezone.utc)
        assert EFFECTIVE.weekday() == 0
        assert created_under_cascade_split(EFFECTIVE)
        assert not created_under_cascade_split(EFFECTIVE - timedelta(microseconds=1))
        assert created_under_cascade_split(datetime(2027, 1, 18))  # naive is UTC
        assert not created_under_cascade_split(None)

    def test_projections_use_the_split_of_the_creation_date(self):
        assert fixed_split_for_created_at(BEFORE) == fixed_split()
        assert fixed_split_for_created_at(AFTER) == cascade_split()


class TestTheSwitch:
    @pytest.mark.parametrize(
        ("created", "active"),
        [
            ({TEXT: AFTER, QUANT: AFTER}, True),
            ({TEXT: EFFECTIVE, QUANT: EFFECTIVE}, True),
            ({TEXT: AFTER, QUANT: BEFORE}, False),
            ({TEXT: BEFORE, QUANT: AFTER}, False),
            ({TEXT: AFTER}, False),
            ({}, False),
            # A Cascade tournament never decides it.
            ({TEXT: BEFORE, QUANT: BEFORE, CASCADE: AFTER}, False),
        ],
    )
    async def test_it_needs_both_text_and_compression_created_from_the_effective_date(self, created, active):
        latest = {t: _completed(t, at) for t, at in created.items()}

        async def latest_completed(psql_db, tournament_type, exclude_tournament_id=None):
            return latest.get(tournament_type)

        with patch("validator.scoring.emission_balance.get_latest_completed_tournament", latest_completed):
            assert await cascade_split_active(MagicMock()) is active

    async def test_before_the_effective_date_the_old_split_is_paid_and_the_cascade_nothing(self):
        audit = await _audit({TEXT: BEFORE, QUANT: BEFORE, CASCADE: BEFORE}, WEEK_ONE)

        assert audit.text_tournament_weight == 0.375
        assert audit.quant_tournament_weight == 0.325
        assert audit.cascade_tournament_weight == 0.0
        assert audit.burn_weight == pytest.approx(0.30, abs=1e-12)
        assert audit.cascade_tournament_data is None
        weights = await _node_weights(audit)
        assert weights["c1"] == weights["c2"] == 0.0
        assert weights[BURN] == pytest.approx(0.30, abs=1e-12)

    async def test_after_the_effective_date_the_new_split_is_paid(self):
        audit = await _audit(ALL_AFTER, WEEK_ONE)

        assert audit.text_tournament_weight == 0.325
        assert audit.quant_tournament_weight == 0.25
        assert audit.image_tournament_weight == 0.0
        assert audit.cascade_tournament_weight == 0.225
        assert audit.burn_weight == pytest.approx(0.20, abs=1e-12)
        weights = await _node_weights(audit)
        assert weights["t1"] == pytest.approx(0.95 * 0.325)
        assert weights["q1"] == pytest.approx(0.95 * 0.25)

    async def test_burn_details_carry_the_cascade_pool(self):
        latest = {t: _completed(t, AFTER) for t in (TEXT, QUANT)}

        async def latest_completed(psql_db, tournament_type, exclude_tournament_id=None):
            return latest.get(tournament_type)

        with patch("validator.scoring.emission_balance.get_latest_completed_tournament", latest_completed):
            burn = await get_tournament_burn_details(MagicMock())

        assert burn.cascade_tournament_weight == 0.225
        assert burn.burn_weight == pytest.approx(0.20, abs=1e-12)
        assert burn.text_burn_proportion == burn.quant_burn_proportion == 0.0


class TestTheCascadePool:
    async def test_week_one_pays_the_winner_and_the_runner_up_95_5(self):
        weights = await _node_weights(await _audit(ALL_AFTER, WEEK_ONE))

        assert weights["c1"] == pytest.approx(0.95 * 0.225)
        assert weights["c2"] == pytest.approx(0.05 * 0.225)
        # Both places of every pool are paid: the burn node gets the burn share only.
        assert weights[BURN] == pytest.approx(0.20, abs=1e-12)

    async def test_the_boss_holds_and_the_challenger_gets_the_bonus_per_win(self):
        payouts = final.place_payouts(
            "c1", None, week_one=False, challenger_won=False, boss_owner="c_champ", challenger_boss_wins=2
        )
        weights = await _node_weights(await _audit(ALL_AFTER, payouts))

        assert weights["c_champ"] == pytest.approx(0.85 * 0.225)
        assert weights["c1"] == pytest.approx(0.15 * 0.225)

    async def test_the_challenger_takes_the_crown_and_the_old_champion_is_2nd(self):
        payouts = final.place_payouts("c1", "c2", week_one=False, challenger_won=True, boss_owner="c_champ")
        weights = await _node_weights(await _audit(ALL_AFTER, payouts))

        assert weights["c1"] == pytest.approx(0.95 * 0.225)
        assert weights["c_champ"] == pytest.approx(0.05 * 0.225)
        assert weights["c2"] == 0.0

    async def test_no_verdict_burns_the_pool(self):
        """A completed Cascade tournament with no payout rows (no entrant, nobody ready for round 1)."""
        audit = await _audit(ALL_AFTER, [])
        weights = await _node_weights(audit)

        assert audit.cascade_tournament_data.payouts == []
        assert weights["c1"] == weights["c2"] == weights["c_champ"] == 0.0
        assert weights[BURN] == pytest.approx(0.20 + 0.225, abs=1e-12)

    async def test_no_completed_cascade_tournament_burns_the_pool(self):
        audit = await _audit({TEXT: AFTER, QUANT: AFTER}, WEEK_ONE)
        weights = await _node_weights(audit)

        assert audit.cascade_tournament_data is None
        assert weights[BURN] == pytest.approx(0.425, abs=1e-12)

    async def test_a_cascade_tournament_created_before_the_split_burns_the_pool(self):
        """Its rows were recorded at another prize share; the pool is not paid on them."""
        weights = await _node_weights(await _audit({TEXT: AFTER, QUANT: AFTER, CASCADE: BEFORE}, WEEK_ONE))

        assert weights["c1"] == 0.0
        assert weights[BURN] == pytest.approx(0.425, abs=1e-12)

    async def test_an_unfilled_2nd_place_is_burned(self):
        payouts = final.place_payouts("c1", None, week_one=True, challenger_won=False, boss_owner=None)
        weights = await _node_weights(await _audit(ALL_AFTER, payouts))

        assert weights["c1"] == pytest.approx(0.95 * 0.225)
        assert weights[BURN] == pytest.approx(0.20 + 0.05 * 0.225, abs=1e-12)

    async def test_an_unregistered_cascade_winner_is_burned(self):
        weights = await _node_weights(await _audit(ALL_AFTER, WEEK_ONE), [hotkey for hotkey in HOTKEYS if hotkey != "c1"])

        assert weights["c2"] == pytest.approx(0.05 * 0.225)
        assert weights[BURN] == pytest.approx(0.20 + 0.95 * 0.225, abs=1e-12)

    async def test_the_auditor_rebuilds_the_same_weights_from_the_upload(self):
        audit = await _audit(ALL_AFTER, WEEK_ONE)
        payload = json.dumps({"tournament_audit_data": audit.model_dump()}, default=lambda value: value.isoformat())
        rebuilt = TournamentAuditData(**json.loads(payload)["tournament_audit_data"])

        assert await _node_weights(rebuilt) == await _node_weights(audit)

    def test_an_old_payload_without_cascade_fields_burns_nothing_extra(self):
        audit = TournamentAuditData(**{"text_tournament_weight": 0.7, "burn_weight": 0.3})
        assert audit.cascade_tournament_weight == 0.0
        assert audit.cascade_tournament_data is None


class TestCascadeWeightsFromRows:
    def _data(self, payouts, created_at=AFTER):
        return CascadeTournamentData(
            tournament_id="cascade_1",
            created_at=created_at,
            payouts=[CascadePayout(place=p, hotkey=h, amount=a) for p, h, a in payouts],
        )

    def test_rows_are_fractions_of_the_pool(self):
        assert get_cascade_tournament_weights_from_data(self._data(WEEK_ONE)) == pytest.approx({"c1": 0.95, "c2": 0.05})

    @pytest.mark.parametrize(
        "payouts",
        [[(1, "c1", -0.01)], [(1, "c1", 0.20), (2, "c2", 0.05)], [(1, "c1", float("nan"))]],
        ids=["negative", "over_the_pool", "nan"],
    )
    def test_an_invalid_split_burns_the_pool(self, payouts):
        assert get_cascade_tournament_weights_from_data(self._data(payouts)) == {}

    def test_none_burns_the_pool(self):
        assert get_cascade_tournament_weights_from_data(None) == {}

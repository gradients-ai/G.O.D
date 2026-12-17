"""The fees a tournament reports in the weekly cost roll-up are the stored fee events, not the current fee constants."""

from datetime import datetime
from datetime import timezone

import pytest

from validator.tournament import constants as t_cst
from validator.tournament.cost_calculator import calculate_weekly_costs


START = datetime(2026, 12, 14, 9, tzinfo=timezone.utc)
END = datetime(2026, 12, 21, 9, tzinfo=timezone.utc)


def _tournament(tournament_id: str, tournament_type: str) -> dict:
    return {
        "tournament_id": tournament_id,
        "tournament_type": tournament_type,
        "status": "completed",
        "created_at": START,
        "updated_at": END,
    }


def _costs(tournaments: list[dict], participants: dict[str, int], fees: dict[str, int] | None, tao_price_usd=None):
    rows = {
        "tournaments": tournaments,
        "tasks": [],
        "runs": [],
        "hotkeys": [],
        "participants": [{"tournament_id": tid, "participant_count": count} for tid, count in participants.items()],
        "capacity": [],
    }
    if fees is not None:
        rows["fees"] = [{"tournament_id": tid, "fee_collected_rao": rao} for tid, rao in fees.items()]
    response = calculate_weekly_costs(
        rows=rows, window_start=START, window_end=END, week_offset=-1, tao_price_usd=tao_price_usd
    )
    return {tournament.tournament_id: tournament for tournament in response.tournaments}, response


def test_a_tournament_reports_the_fees_it_was_charged_whatever_the_constants_are_now():
    """Nine text entries at 0.6 TAO and nineteen compression entries at 0.5 TAO, charged before the fees were halved."""
    tournaments = [_tournament("text_old", "text"), _tournament("quant_old", "quant")]
    by_id, response = _costs(
        tournaments,
        participants={"text_old": 9, "quant_old": 19},
        fees={"text_old": 9 * 600_000_000, "quant_old": 19 * 500_000_000},
        tao_price_usd=200.0,
    )

    assert t_cst.TOURNAMENT_TEXT_PARTICIPATION_FEE_RAO == 300_000_000
    assert by_id["text_old"].fee_collected_tao == pytest.approx(5.4)
    assert by_id["quant_old"].fee_collected_tao == pytest.approx(9.5)
    assert by_id["text_old"].fee_collected_usd == pytest.approx(5.4 * 200.0)
    assert by_id["text_old"].participant_count == 9
    assert sum(tournament.fee_collected_tao for tournament in response.tournaments) == pytest.approx(14.9)


def test_fewer_fees_than_participants_are_reported_as_charged():
    """A coldkey is charged once per tournament, so two hotkeys under one coldkey are one fee."""
    by_id, _ = _costs([_tournament("text_new", "text")], participants={"text_new": 5}, fees={"text_new": 4 * 300_000_000})

    assert by_id["text_new"].fee_collected_tao == pytest.approx(1.2)


@pytest.mark.parametrize("fees", [None, {}, {"text_new": None}, {"text_new": 0}])
def test_a_tournament_with_no_stored_fee_reports_zero(fees):
    by_id, _ = _costs([_tournament("text_new", "text")], participants={"text_new": 5}, fees=fees)

    assert by_id["text_new"].fee_collected_tao == 0.0


def test_a_refunded_tournament_never_reports_a_negative_fee():
    by_id, _ = _costs([_tournament("text_new", "text")], participants={"text_new": 5}, fees={"text_new": -300_000_000})

    assert by_id["text_new"].fee_collected_tao == 0.0

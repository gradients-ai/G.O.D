"""get_next_tournament_dates advertises a start date for text and quant; a paused type advertises none."""

from datetime import datetime
from datetime import timezone
from unittest.mock import AsyncMock
from unittest.mock import MagicMock

import pytest

import validator.endpoints.tournament_analytics as analytics


@pytest.fixture
def config(monkeypatch):
    sql = MagicMock()
    sql.get_active_tournament = AsyncMock(return_value=None)
    sql.get_tournaments_with_status = AsyncMock(return_value=[])
    sql.get_latest_tournament_with_created_at = AsyncMock(return_value=(None, datetime.now(timezone.utc)))
    monkeypatch.setattr(analytics, "tournament_sql", sql)
    return MagicMock()


@pytest.mark.asyncio
async def test_text_and_quant_are_advertised_and_paused_image_is_not(config):
    result = await analytics.get_next_tournament_dates(config)

    assert result.quant is not None and result.quant.tournament_type.value == "quant"
    assert result.quant.next_start_date is not None
    assert result.text is not None and result.text.next_start_date is not None
    assert result.image is not None and result.image.tournament_type.value == "image"
    assert result.image.tournament_status == "paused"
    assert result.image.next_start_date is None


@pytest.mark.asyncio
async def test_a_running_tournament_of_a_paused_type_is_still_reported(config, monkeypatch):
    running = MagicMock(tournament_id="tourn_image")
    analytics.tournament_sql.get_active_tournament = AsyncMock(return_value=running)
    analytics.tournament_sql.get_tournament_rounds = AsyncMock(return_value=[MagicMock(), MagicMock()])

    result = await analytics.get_next_tournament_dates(config)

    assert result.image.tournament_status == "active"
    assert result.image.current_round_number == 2


@pytest.mark.asyncio
async def test_all_three_types_are_advertised_when_none_is_paused(config, monkeypatch):
    monkeypatch.setattr(analytics.tourn_cst, "PAUSED_TOURNAMENT_TYPES", frozenset())

    result = await analytics.get_next_tournament_dates(config)

    assert result.image.tournament_status == "waiting"
    assert result.image.next_start_date is not None

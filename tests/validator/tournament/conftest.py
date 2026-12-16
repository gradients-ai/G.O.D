from datetime import datetime
from datetime import timezone
from unittest.mock import AsyncMock

import pytest

from validator.tournament import boss_head_to_heads
from validator.tournament import orchestrator
from validator.tournament import quant_kind_draw
from validator.tournament.image_builds import ImageGate


PREBUILT_IMAGE = "registry.example:5000/god/trainers@sha256:abc"


@pytest.fixture(autouse=True)
def every_training_image_is_ready(monkeypatch: pytest.MonkeyPatch):
    """Scheduler tests run without an image build box: every row's image is ready (validator/tournament/image_builds.py)."""
    monkeypatch.setattr(orchestrator, "image_for_training", AsyncMock(return_value=(ImageGate.READY, PREBUILT_IMAGE)))


@pytest.fixture(autouse=True)
def no_pause_between_affine_prize_attempts(monkeypatch: pytest.MonkeyPatch):
    """Completion without a database retries the deciding call of the boss head-to-heads; tests do not wait between tries."""
    monkeypatch.setattr(boss_head_to_heads, "AFFINE_PRIZE_RETRY_SECONDS", 0)


# Before QUANT_KIND_DRAW_EFFECTIVE_FROM: the slot layout the older tests are written against.
TOURNAMENT_CREATED_BEFORE_THE_KIND_DRAW = datetime(2026, 12, 21, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def tournaments_predate_the_kind_draw(monkeypatch: pytest.MonkeyPatch):
    """A quant tournament's slot kinds depend on when it was created, read from the database. These tests have none, so
    every tournament was created before the kind draw; a test of the draw sets its own creation time."""
    created_at = AsyncMock(return_value=TOURNAMENT_CREATED_BEFORE_THE_KIND_DRAW)
    monkeypatch.setattr(quant_kind_draw, "_tournament_created_at", created_at)
    return created_at

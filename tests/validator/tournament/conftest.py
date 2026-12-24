from unittest.mock import AsyncMock

import pytest

from validator.tournament import boss_head_to_heads
from validator.tournament import affine_quant
from validator.tournament import orchestrator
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


@pytest.fixture(autouse=True)
def no_affine_slot(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch):
    """Compression tests that are not about the Affine task run without one: no slot is the Affine slot
    (validator/tournament/affine_quant.py). The Affine test files keep the real seeded pick."""
    if request.node.path.name.startswith("test_affine_"):
        return
    monkeypatch.setattr(affine_quant, "tournament_affine_slot", AsyncMock(return_value=None))

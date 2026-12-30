from unittest.mock import AsyncMock

import pytest

from validator.tasks import quant_shapes
from validator.tournament import boss_head_to_heads
from validator.tournament import orchestrator
from validator.tournament import quant_general
from validator.tournament import seed_tasks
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


@pytest.fixture
def affine_slot_on():
    """Opt-in for tests about the Affine task: the tournament's Affine slot is the real one (round 3,
    validator/tournament/affine_quant.py). Request it, or mark a module with pytest.mark.usefixtures("affine_slot_on")."""


@pytest.fixture(autouse=True)
def quant_kind_fit_check(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """Tournament tests run without the hub: the kind-fit check of chained compression tasks finds nothing to log."""
    check = AsyncMock(return_value=None)
    monkeypatch.setattr(quant_shapes, "check_quant_kind_fit", check)
    return check


@pytest.fixture(autouse=True)
def no_affine_slot(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch):
    """Compression tests that are not about the Affine task run without one: no slot draws an Affine task
    (seed_tasks.affine_slot_in_play), unless the test asks for affine_slot_on."""
    if "affine_slot_on" in request.fixturenames:
        return
    monkeypatch.setattr(seed_tasks, "affine_slot_in_play", lambda slot, tournament_id, live: False)


@pytest.fixture(autouse=True)
def no_general_slots(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch):
    """Compression tests that are not about general tasks run without them: no slot is a general slot
    (validator/tournament/quant_general.py). The general test files keep the real rule."""
    if "general" in request.node.path.name:
        return
    monkeypatch.setattr(quant_general, "tournament_slot_is_general", AsyncMock(return_value=False))

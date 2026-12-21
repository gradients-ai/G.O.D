import pytest

from tests.validator.tournament.image_store_fakes import CONFIG
from tests.validator.tournament.image_store_fakes import FakeImageStore
from validator.scoring.constants import EMISSION_BURN_HOTKEY
from validator.tournament import image_builds
from validator.tournament.image_builds import wanted_image
from validator.tournament.models import TournamentImageStatus
from validator.tournament.models import TrainerImageVariant


TEXT = TrainerImageVariant.TEXT


@pytest.fixture
def store(monkeypatch) -> FakeImageStore:
    return FakeImageStore().install(monkeypatch)


@pytest.fixture
def started(monkeypatch) -> list[tuple[str, str | None]]:
    """(scope, hotkey) of each source handed to _start_source, in order; the start marks its rows building."""
    seen = []

    async def start_source(rows, settings, config):
        seen.append((rows[0].scope, rows[0].hotkey))

    monkeypatch.setattr(image_builds, "_start_source", start_source)
    return seen


def _pending(store, scope, hotkey, commit, variants=(TEXT,)):
    for variant in variants:
        store.put(wanted_image(scope, "https://github.com/example/trainer", commit, None, hotkey, variant))


def _building(store, n):
    for i in range(n):
        image = wanted_image("tourn_old", "https://github.com/example/trainer", f"{i:040x}", None, f"b{i}", TEXT)
        store.put(image.model_copy(update={"status": TournamentImageStatus.BUILDING, "build_number": i}))


async def test_boss_first_then_tournament_then_prebuild(store, started, monkeypatch):
    monkeypatch.setenv("IMAGE_BUILD_MAX_OUTSTANDING", "10")
    _pending(store, "pre-text-20261228", "miner_pre", "11" * 20)
    _pending(store, "tourn_a", "miner_a", "22" * 20)
    _pending(store, "pre-text-20261228", EMISSION_BURN_HOTKEY, "33" * 20)
    _pending(store, "untracked", "bench", "44" * 20)
    _pending(store, "tourn_a", EMISSION_BURN_HOTKEY, "55" * 20)

    await image_builds.start_pending_builds(None, CONFIG)

    assert started == [
        ("tourn_a", EMISSION_BURN_HOTKEY),
        ("pre-text-20261228", EMISSION_BURN_HOTKEY),
        ("tourn_a", "miner_a"),
        ("untracked", "bench"),
        ("pre-text-20261228", "miner_pre"),
    ]


async def test_only_starts_up_to_the_outstanding_limit(store, started, monkeypatch):
    monkeypatch.delenv("IMAGE_BUILD_MAX_OUTSTANDING", raising=False)  # default 3
    _building(store, 1)
    for i in range(5):
        _pending(store, "tourn_a", f"miner_{i}", f"{i + 1:02d}" * 20)
    _pending(store, "tourn_a", EMISSION_BURN_HOTKEY, "aa" * 20)

    await image_builds.start_pending_builds(None, CONFIG)

    assert started == [("tourn_a", EMISSION_BURN_HOTKEY), ("tourn_a", "miner_0")]


async def test_nothing_starts_while_the_limit_is_reached(store, started, monkeypatch):
    monkeypatch.setenv("IMAGE_BUILD_MAX_OUTSTANDING", "2")
    _building(store, 2)
    _pending(store, "tourn_a", EMISSION_BURN_HOTKEY, "aa" * 20)

    await image_builds.start_pending_builds(None, CONFIG)

    assert started == []


async def test_each_variant_counts_as_one_build(store, started, monkeypatch):
    monkeypatch.setenv("IMAGE_BUILD_MAX_OUTSTANDING", "2")
    variants = (TrainerImageVariant.IMAGE, TrainerImageVariant.IMAGE_TOOLKIT)
    _pending(store, "tourn_img", "miner_a", "aa" * 20, variants)
    _pending(store, "tourn_img", "miner_b", "bb" * 20, variants)

    await image_builds.start_pending_builds(None, CONFIG)

    assert started == [("tourn_img", "miner_a")]


@pytest.mark.parametrize(("value", "expected"), [(None, 3), ("5", 5), ("0", 1), ("x", 3)])
def test_max_outstanding_setting(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("IMAGE_BUILD_MAX_OUTSTANDING", raising=False)
    else:
        monkeypatch.setenv("IMAGE_BUILD_MAX_OUTSTANDING", value)
    assert image_builds.max_outstanding_builds() == expected

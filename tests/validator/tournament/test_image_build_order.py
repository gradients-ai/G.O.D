from types import SimpleNamespace

import pytest

from core.models.tournament_models import TournamentType
from tests.validator.tournament.image_store_fakes import CONFIG
from tests.validator.tournament.image_store_fakes import FakeImageStore
from validator.db.sql import tournaments as tournament_sql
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


async def test_a_prebuild_row_a_tournament_waits_on_builds_with_tournament_rows(store, started, monkeypatch):
    monkeypatch.setenv("IMAGE_BUILD_MAX_OUTSTANDING", "2")
    _pending(store, "pre-text-20261228", "miner_other", "11" * 20)
    _pending(store, "pre-text-20261228", "miner_waited", "22" * 20)
    _pending(store, "tourn_a", "miner_a", "33" * 20)
    awaited = frozenset({(image_builds.source_key("https://github.com/example/trainer", "22" * 20), TEXT)})

    await image_builds.start_pending_builds(None, CONFIG, awaited)

    assert started == [("pre-text-20261228", "miner_waited"), ("tourn_a", "miner_a")]


async def test_the_cycle_passes_the_sources_tournaments_wait_on(store, started, monkeypatch):
    monkeypatch.setenv("IMAGE_BUILD_MAX_OUTSTANDING", "1")
    _pending(store, "pre-text-20261228", "miner_other", "11" * 20)
    _pending(store, "pre-text-20261228", "miner_a", "22" * 20)

    async def active(_status, _db):
        return [SimpleNamespace(tournament_id="tourn_a", tournament_type=TournamentType.TEXT)]

    async def participants(_tid, _db):
        return [SimpleNamespace(hotkey="miner_a")]

    async def repo_and_commit(_hotkey, _tid, _db):
        return SimpleNamespace(
            training_repo="https://github.com/example/trainer", training_commit_hash="22" * 20, github_token=None
        )

    async def no_refresh(_settings, _config):
        pass

    monkeypatch.setattr(tournament_sql, "get_tournaments_with_status", active)
    monkeypatch.setattr(tournament_sql, "get_tournament_participants", participants)
    monkeypatch.setattr(tournament_sql, "get_tournament_training_repo_and_commit", repo_and_commit)
    monkeypatch.setattr(image_builds, "refresh_building_images", no_refresh)

    await image_builds.run_image_builds_cycle(None, CONFIG)

    assert store.scope_rows("tourn_a") == []  # waits on the prebuild row
    assert started == [("pre-text-20261228", "miner_a")]


@pytest.mark.parametrize(("value", "expected"), [(None, 3), ("5", 5), ("0", 1), ("x", 3)])
def test_max_outstanding_setting(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("IMAGE_BUILD_MAX_OUTSTANDING", raising=False)
    else:
        monkeypatch.setenv("IMAGE_BUILD_MAX_OUTSTANDING", value)
    assert image_builds.max_outstanding_builds() == expected


class _Refresh:
    """build_state and image_digest of the build service: each either a value or an exception."""

    def __init__(self, monkeypatch, state, digest="sha256:abc"):
        async def build_state(_settings, _number):
            if isinstance(state, Exception):
                raise state
            return state

        async def image_digest(_settings, _tag):
            if isinstance(digest, Exception):
                raise digest
            return digest

        async def drop(_image, _settings, _config):
            pass

        monkeypatch.setattr(image_builds, "build_state", build_state)
        monkeypatch.setattr(image_builds, "image_digest", image_digest)
        monkeypatch.setattr(image_builds, "image_ref", lambda _settings, d: f"registry/god/trainers@{d}")
        monkeypatch.setattr(image_builds, "_drop_snapshot_if_done", drop)


def _one_building(store, age_hours):
    image = wanted_image("tourn_a", "https://github.com/example/trainer", "aa" * 20, None, "miner_a", TEXT)
    store.put(image.model_copy(update={"status": TournamentImageStatus.BUILDING, "build_number": 7}), age_hours=age_hours)
    return store.rows[("tourn_a", image.source, TEXT.value)]


@pytest.mark.parametrize(
    "state, digest",
    [
        (RuntimeError("woodpecker down"), "sha256:abc"),
        (("success", None), RuntimeError("registry HEAD failed")),
        (("running", None), "sha256:abc"),
    ],
)
async def test_a_build_past_the_deadline_fails_whatever_the_refresh_does(store, monkeypatch, state, digest):
    deadline_hours = image_builds.BUILD_DEADLINE_SECONDS / 3600
    old = _one_building(store, deadline_hours + 0.1)
    _Refresh(monkeypatch, state, digest)

    await image_builds.refresh_building_images(None, CONFIG)

    row = store.rows[("tourn_a", old.source, TEXT.value)]
    assert row.status == TournamentImageStatus.FAILED
    assert "after the deadline" in row.error


@pytest.mark.parametrize("state", [RuntimeError("woodpecker down"), ("running", None)])
async def test_a_build_within_the_deadline_keeps_building(store, monkeypatch, state):
    row = _one_building(store, 1.0)
    _Refresh(monkeypatch, state)

    await image_builds.refresh_building_images(None, CONFIG)

    assert store.rows[("tourn_a", row.source, TEXT.value)].status == TournamentImageStatus.BUILDING


async def test_a_build_past_the_deadline_that_is_done_is_ready(store, monkeypatch):
    deadline_hours = image_builds.BUILD_DEADLINE_SECONDS / 3600
    row = _one_building(store, deadline_hours + 0.1)
    _Refresh(monkeypatch, ("success", None))

    await image_builds.refresh_building_images(None, CONFIG)

    assert store.rows[("tourn_a", row.source, TEXT.value)].status == TournamentImageStatus.READY

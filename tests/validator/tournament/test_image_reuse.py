import logging
from types import SimpleNamespace

import pytest

from core.models.task_models import TaskType
from core.models.tournament_models import TournamentType
from tests.validator.tournament.image_store_fakes import CONFIG
from tests.validator.tournament.image_store_fakes import FakeImageStore
from validator.db.sql import tournaments as tournament_sql
from validator.tournament import image_builds
from validator.tournament.image_builds import ImageGate
from validator.tournament.image_builds import Placement
from validator.tournament.image_builds import place_image
from validator.tournament.image_builds import wanted_image
from validator.tournament.models import TournamentImageStatus
from validator.tournament.models import TrainerImageVariant


REPO = "https://github.com/example/trainer"
COMMIT = "ab" * 20
OTHER_COMMIT = "cd" * 20
TEXT = TrainerImageVariant.TEXT
REF = "registry.example:5000/god/trainers@sha256:donor"
PREBUILD = "pre-text-20261228"
TOURNAMENT = "tourn_abc"


@pytest.fixture
def store(monkeypatch) -> FakeImageStore:
    return FakeImageStore().install(monkeypatch)


def _donor(store, status, commit=COMMIT, age_hours=1.0, scope=PREBUILD, hotkey="hk1"):
    image = wanted_image(scope, REPO, commit, None, hotkey, TEXT).model_copy(
        update={"status": status, "image_ref": REF if status == TournamentImageStatus.READY else None}
    )
    return store.put(image, age_hours=age_hours)


async def test_ready_donor_gives_a_ready_row_with_the_same_image(store):
    _donor(store, TournamentImageStatus.READY)
    wanted = wanted_image(TOURNAMENT, REPO, COMMIT, "token", "hk1", TEXT)

    assert await place_image(wanted, CONFIG) == Placement.REUSED

    row = store.rows[(TOURNAMENT, wanted.source, TEXT.value)]
    assert row.status == TournamentImageStatus.READY
    assert row.image_ref == REF
    assert row.reused_from_scope == PREBUILD
    assert row.github_token is None


@pytest.mark.parametrize("status", [TournamentImageStatus.PENDING, TournamentImageStatus.BUILDING])
async def test_unfinished_donor_adds_nothing_and_waits(store, status):
    _donor(store, status)
    wanted = wanted_image(TOURNAMENT, REPO, COMMIT, None, "hk1", TEXT)

    assert await place_image(wanted, CONFIG) == Placement.WAIT
    assert store.scope_rows(TOURNAMENT) == []


async def test_a_donor_being_rebuilt_is_not_waited_on(store):
    donor = _donor(store, TournamentImageStatus.BUILDING)
    store.put(donor.model_copy(update={"rebuild_attempts": 1}), age_hours=1.0)
    wanted = wanted_image(TOURNAMENT, REPO, COMMIT, None, "hk1", TEXT)

    assert await place_image(wanted, CONFIG) == Placement.QUEUED
    assert store.rows[(TOURNAMENT, wanted.source, TEXT.value)].status == TournamentImageStatus.PENDING


@pytest.mark.parametrize(
    "donor_kwargs",
    [
        {"status": TournamentImageStatus.FAILED},
        {"status": TournamentImageStatus.READY, "age_hours": image_builds.REUSE_MAX_AGE_HOURS + 1},
    ],
    ids=["failed", "too-old"],
)
async def test_failed_or_old_donor_builds_for_this_scope(store, donor_kwargs):
    _donor(store, **donor_kwargs)
    wanted = wanted_image(TOURNAMENT, REPO, COMMIT, None, "hk1", TEXT)

    assert await place_image(wanted, CONFIG) == Placement.QUEUED
    assert store.rows[(TOURNAMENT, wanted.source, TEXT.value)].status == TournamentImageStatus.PENDING


async def test_no_donor_builds_for_this_scope(store):
    wanted = wanted_image(TOURNAMENT, REPO, COMMIT, None, "hk1", TEXT)

    assert await place_image(wanted, CONFIG) == Placement.QUEUED
    assert await place_image(wanted, CONFIG) == Placement.EXISTS


async def test_default_branch_code_is_never_reused(store):
    """Commit None means the default branch when the snapshot is taken: the same source can hold other code."""
    _donor(store, TournamentImageStatus.READY, commit=None)
    wanted = wanted_image(TOURNAMENT, REPO, None, None, "hk1", TEXT)

    assert await place_image(wanted, CONFIG) == Placement.QUEUED
    row = store.rows[(TOURNAMENT, wanted.source, TEXT.value)]
    assert row.status == TournamentImageStatus.PENDING
    assert row.reused_from_scope is None


async def test_a_reused_row_is_not_a_donor(store):
    _donor(store, TournamentImageStatus.READY)
    store.put(
        wanted_image("tourn_other", REPO, COMMIT, None, "hk1", TEXT).model_copy(
            update={"status": TournamentImageStatus.READY, "image_ref": REF, "reused_from_scope": PREBUILD}
        )
    )
    donor = await store.get_reusable_image(image_builds.source_key(REPO, COMMIT), TEXT, 24, None)
    assert donor.scope == PREBUILD


@pytest.mark.parametrize(
    "donor_type, wanted_type",
    [
        (TournamentType.TEXT, TournamentType.CASCADE),
        (TournamentType.CASCADE, TournamentType.TEXT),
        (None, TournamentType.CASCADE),
    ],
    ids=["text-to-cascade", "cascade-to-text", "prebuild-to-cascade"],
)
async def test_an_image_is_never_reused_between_a_cascade_and_another_scope(store, donor_type, wanted_type):
    """A text image holds the raw answers/ files, a Cascade image does not: neither serves the other."""
    _donor(store, TournamentImageStatus.READY, scope="tourn_donor")
    if donor_type is not None:
        store.tournament_types["tourn_donor"] = donor_type
    store.tournament_types[TOURNAMENT] = wanted_type
    wanted = wanted_image(TOURNAMENT, REPO, COMMIT, None, "hk1", TEXT)

    assert await place_image(wanted, CONFIG) == Placement.QUEUED
    row = store.rows[(TOURNAMENT, wanted.source, TEXT.value)]
    assert row.status == TournamentImageStatus.PENDING and row.reused_from_scope is None


async def test_one_cascade_scope_reuses_another(store):
    _donor(store, TournamentImageStatus.READY, scope="tourn_cascade_old")
    store.tournament_types.update({"tourn_cascade_old": TournamentType.CASCADE, TOURNAMENT: TournamentType.CASCADE})
    wanted = wanted_image(TOURNAMENT, REPO, COMMIT, None, "hk1", TEXT)

    assert await place_image(wanted, CONFIG) == Placement.REUSED


async def test_scheduler_gate_reuses_a_ready_donor(store, monkeypatch):
    monkeypatch.setattr(image_builds, "load_image_build_settings", lambda: object())
    _donor(store, TournamentImageStatus.READY, scope="tourn_text")

    gate, detail = await image_builds.image_for_training(
        "tourn_quant", "hk1", REPO, COMMIT, None, TaskType.INSTRUCTTEXTTASK, None, CONFIG
    )

    assert (gate, detail) == (ImageGate.READY, REF)


async def test_scheduler_gate_waits_on_a_building_donor(store, monkeypatch):
    monkeypatch.setattr(image_builds, "load_image_build_settings", lambda: object())
    _donor(store, TournamentImageStatus.BUILDING)

    gate, _ = await image_builds.image_for_training(
        TOURNAMENT, "hk1", REPO, COMMIT, None, TaskType.INSTRUCTTEXTTASK, None, CONFIG
    )

    assert gate == ImageGate.WAIT
    assert store.scope_rows(TOURNAMENT) == []


def _participants(monkeypatch, repos: dict[str, tuple[str, str | None]]):
    async def participants(_tid, _db):
        return [SimpleNamespace(hotkey=hotkey) for hotkey in repos]

    async def repo_and_commit(hotkey, _tid, _db):
        repo, commit = repos[hotkey]
        return SimpleNamespace(training_repo=repo, training_commit_hash=commit, github_token=None)

    monkeypatch.setattr(tournament_sql, "get_tournament_participants", participants)
    monkeypatch.setattr(tournament_sql, "get_tournament_training_repo_and_commit", repo_and_commit)


async def test_tournament_start_reuses_prebuilt_and_builds_a_changed_commit(store, monkeypatch, caplog):
    _donor(store, TournamentImageStatus.READY, hotkey="hk1")
    _donor(store, TournamentImageStatus.READY, hotkey="hk2", commit="ef" * 20)
    _participants(monkeypatch, {"hk1": (REPO, COMMIT), "hk2": (REPO, OTHER_COMMIT)})

    with caplog.at_level(logging.INFO):
        await image_builds.add_tournament_images(TOURNAMENT, TournamentType.TEXT, CONFIG)

    rows = {row.hotkey: row for row in store.scope_rows(TOURNAMENT)}
    assert rows["hk1"].status == TournamentImageStatus.READY
    assert rows["hk1"].reused_from_scope == PREBUILD
    assert rows["hk2"].status == TournamentImageStatus.PENDING
    assert rows["hk2"].commit_hash == OTHER_COMMIT
    assert f"Prebuilt image not used for hk2: commit changed {'ef' * 20}->{OTHER_COMMIT}" in caplog.text
    assert "Prebuilt image not used for hk1" not in caplog.text


async def test_tournament_start_skips_a_participant_whose_donor_is_building(store, monkeypatch):
    _donor(store, TournamentImageStatus.BUILDING, hotkey="hk1")
    _participants(monkeypatch, {"hk1": (REPO, COMMIT)})

    await image_builds.add_tournament_images(TOURNAMENT, TournamentType.TEXT, CONFIG)
    assert store.scope_rows(TOURNAMENT) == []

    donor = store.rows[(PREBUILD, image_builds.source_key(REPO, COMMIT), TEXT.value)]
    store.put(donor.model_copy(update={"status": TournamentImageStatus.READY, "image_ref": REF}), age_hours=1.0)
    await image_builds.add_tournament_images(TOURNAMENT, TournamentType.TEXT, CONFIG)
    assert [row.status for row in store.scope_rows(TOURNAMENT)] == [TournamentImageStatus.READY]


def test_registry_tag_stays_scope_prefixed():
    prebuilt = wanted_image(PREBUILD, REPO, COMMIT, None, "hk1", TEXT)
    tournament = wanted_image(TOURNAMENT, REPO, COMMIT, None, "hk1", TEXT)
    assert prebuilt.source == tournament.source
    assert image_builds.image_tag(prebuilt).startswith(f"{PREBUILD}-")
    assert image_builds.image_tag(tournament).startswith(f"{TOURNAMENT}-")

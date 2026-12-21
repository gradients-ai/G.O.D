from datetime import datetime
from datetime import timedelta
from datetime import timezone
from types import SimpleNamespace

import pytest

from core.models.tournament_models import TournamentType
from tests.validator.tournament.image_store_fakes import CONFIG
from tests.validator.tournament.image_store_fakes import FakeImageStore
from validator.db.sql import tournaments as tournament_sql
from validator.scoring.constants import EMISSION_BURN_HOTKEY
from validator.tournament import image_builds
from validator.tournament import image_prebuild
from validator.tournament import tournament_manager as tm
from validator.tournament.models import TournamentImageStatus
from validator.tournament.models import TournamentStatus


# Monday 2026-12-28: text starts at 08:00 UTC, compression at 10:00.
TEXT_START = datetime(2026, 12, 28, 8, 0, tzinfo=timezone.utc)
SCOPE = "pre-text-20261228"
BOSS_REPO = "https://github.com/gradients/boss"
BOSS_COMMIT = "b0" * 20


def _repo(hotkey: str, commit: str):
    return SimpleNamespace(github_repo=f"https://github.com/{hotkey}/trainer", commit_hash=commit, github_token=None)


class Env:
    def __init__(self, monkeypatch, store: FakeImageStore):
        self.store = store
        self.active: dict[TournamentType, object] = {}
        self.pending: list = []
        self.latest_status = TournamentStatus.COMPLETED
        self.entrants = ["hk1", "hk2"]
        self.repos = {"hk1": _repo("hk1", "a1" * 20), "hk2": _repo("hk2", "a2" * 20)}
        self.boss_commit: str | None = BOSS_COMMIT
        self.pinged: list[str] = []

        async def active(_db, tournament_type):
            return self.active.get(tournament_type)

        async def with_status(status, _db):
            return self.pending if status == TournamentStatus.PENDING else []

        async def latest(_db, tournament_type):
            tournament = SimpleNamespace(
                tournament_id=f"last_{tournament_type.value}", tournament_type=tournament_type, status=self.latest_status
            )
            return tournament, datetime(2026, 12, 21, 8, tzinfo=timezone.utc)

        async def completion(_tid, _db):
            return datetime(2026, 12, 25, 14, tzinfo=timezone.utc)

        async def participants(_tid, _db):
            return [SimpleNamespace(hotkey=h) for h in [EMISSION_BURN_HOTKEY, *self.entrants]]

        async def node(hotkey, _db):
            return SimpleNamespace(hotkey=hotkey)

        async def ping(node, _config, _type):
            self.pinged.append(node.hotkey)
            return self.repos.get(node.hotkey)

        async def base(_db, _type, _config):
            return SimpleNamespace(training_repo=BOSS_REPO, training_commit_hash=self.boss_commit)

        monkeypatch.setattr(tournament_sql, "get_active_tournament", active)
        monkeypatch.setattr(tournament_sql, "get_tournaments_with_status", with_status)
        monkeypatch.setattr(tournament_sql, "get_latest_tournament_with_created_at", latest)
        monkeypatch.setattr(tournament_sql, "get_tournament_participants", participants)
        monkeypatch.setattr(tm, "get_tournament_completion_time", completion)
        monkeypatch.setattr(tm, "_get_miner_training_repo", ping)
        monkeypatch.setattr(image_prebuild, "get_node_by_hotkey", node)
        monkeypatch.setattr(image_prebuild, "get_base_contestant", base)
        monkeypatch.setattr(image_prebuild, "_miners_done", set())
        monkeypatch.setattr(image_prebuild, "_boss_checked_at", {})

    def hotkeys(self, scope: str = SCOPE) -> list[str]:
        return [row.hotkey for row in self.store.scope_rows(scope)]


@pytest.fixture
def env(monkeypatch) -> Env:
    return Env(monkeypatch, FakeImageStore().install(monkeypatch))


async def _text(env, hours_before: float):
    await image_prebuild.prebuild_tournament_type(TournamentType.TEXT, TEXT_START - timedelta(hours=hours_before), CONFIG)


async def test_scope_name_is_a_valid_snapshot_branch_segment():
    scope = image_prebuild.prebuild_scope(TournamentType.QUANT, datetime(2026, 12, 28, 10, tzinfo=timezone.utc))
    assert scope == "pre-quant-20261228"
    image_builds._check_snapshot_branch(image_builds.snapshot_branch(scope, "0123456789abcdef"))


async def test_next_start_is_the_scheduler_start(env):
    now = TEXT_START - timedelta(hours=5)
    assert await image_prebuild.next_tournament_start(TournamentType.TEXT, now, CONFIG) == TEXT_START
    assert await image_prebuild.next_tournament_start(TournamentType.QUANT, now, CONFIG) == TEXT_START + timedelta(hours=2)


async def test_nothing_before_the_boss_window(env):
    await _text(env, image_prebuild.PREBUILD_BOSS_LEAD_HOURS + 0.5)
    assert env.store.rows == {}


async def test_boss_only_until_the_miner_window(env):
    await _text(env, 11)
    await _text(env, 3)

    assert env.hotkeys() == [EMISSION_BURN_HOTKEY]
    assert env.pinged == []
    boss = env.store.scope_rows(SCOPE)[0]
    assert (boss.repo, boss.commit_hash, boss.status) == (BOSS_REPO, BOSS_COMMIT, TournamentImageStatus.PENDING)


async def test_boss_without_a_commit_is_retried(env):
    env.boss_commit = None
    await _text(env, 11)
    assert env.store.rows == {}

    env.boss_commit = BOSS_COMMIT
    await _text(env, 10.9)
    assert env.hotkeys() == [EMISSION_BURN_HOTKEY]


async def test_miners_are_asked_once_from_an_hour_before(env):
    await _text(env, 0.9)
    await _text(env, 0.5)

    assert env.pinged == ["hk1", "hk2"]
    assert env.hotkeys() == [EMISSION_BURN_HOTKEY, "hk1", "hk2"]


async def test_only_the_last_tournaments_entrants_are_asked(env):
    env.entrants = ["hk1"]
    await _text(env, 0.5)
    assert env.pinged == ["hk1"]


@pytest.mark.parametrize("guard", ["active", "pending", "latest_pending", "paused"])
async def test_guards_mirror_the_scheduler(env, monkeypatch, guard):
    if guard == "active":
        env.active[TournamentType.TEXT] = SimpleNamespace(tournament_id="t")
    elif guard == "pending":
        env.pending = [SimpleNamespace(tournament_type=TournamentType.TEXT)]
    elif guard == "latest_pending":
        env.latest_status = TournamentStatus.PENDING
    else:
        monkeypatch.setattr(image_prebuild.t_cst, "PAUSED_TOURNAMENT_TYPES", frozenset({TournamentType.TEXT}))

    await _text(env, 0.5)

    assert env.store.rows == {}
    assert env.pinged == []


async def test_only_40_hex_commits_are_taken(env):
    env.repos["hk1"] = _repo("hk1", "main")
    env.repos["hk2"] = _repo("hk2", "abc123")
    await _text(env, 0.5)
    assert env.hotkeys() == [EMISSION_BURN_HOTKEY]


async def test_same_source_is_queued_once(env):
    env.repos["hk2"] = env.repos["hk1"]
    await _text(env, 0.5)
    assert env.hotkeys() == [EMISSION_BURN_HOTKEY, "hk1"]


async def test_per_hotkey_cap_counts_rows_already_there(env, monkeypatch):
    await _text(env, 0.5)
    for commit in ("c1" * 20, "c2" * 20):
        env.repos["hk1"] = _repo("hk1", commit)
        monkeypatch.setattr(image_prebuild, "_miners_done", set())  # as after a restart
        await _text(env, 0.4)

    hk1_commits = [row.commit_hash for row in env.store.scope_rows(SCOPE) if row.hotkey == "hk1"]
    assert hk1_commits == ["a1" * 20, "c1" * 20]


async def test_scope_cap(env, monkeypatch):
    monkeypatch.setattr(image_prebuild, "PREBUILD_MAX_SOURCES_PER_SCOPE", 3)
    env.entrants = [f"hk{i}" for i in range(5)]
    env.repos = {hotkey: _repo(hotkey, f"{i + 1:02d}" * 20) for i, hotkey in enumerate(env.entrants)}

    await _text(env, 0.5)

    assert env.hotkeys() == [EMISSION_BURN_HOTKEY, "hk0", "hk1"]


async def test_a_restart_adds_nothing_twice(env, monkeypatch):
    await _text(env, 0.5)
    before = dict(env.store.rows)
    monkeypatch.setattr(image_prebuild, "_miners_done", set())
    monkeypatch.setattr(image_prebuild, "_boss_checked_at", {})

    await _text(env, 0.4)

    assert env.store.rows == before


async def test_quant_prebuild_reuses_the_text_prebuild_of_the_same_code(env):
    await _text(env, 0.5)
    for row in env.store.scope_rows(SCOPE):
        env.store.put(row.model_copy(update={"status": TournamentImageStatus.READY, "image_ref": f"ref-{row.source}"}))

    quant_start = TEXT_START + timedelta(hours=2)
    await image_prebuild.prebuild_tournament_type(TournamentType.QUANT, quant_start - timedelta(hours=0.5), CONFIG)

    quant = env.store.scope_rows("pre-quant-20261228")
    assert {row.hotkey for row in quant} == {EMISSION_BURN_HOTKEY, "hk1", "hk2"}
    assert all(row.reused_from_scope == SCOPE and row.status == TournamentImageStatus.READY for row in quant)

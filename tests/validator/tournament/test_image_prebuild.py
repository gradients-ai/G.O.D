import logging
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from types import SimpleNamespace

import httpx
import pytest

from core.models.payload_models import TRAINER_PREPULL_MAX_IMAGES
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
        self.older_entrants: list[list[str]] = []  # entrants of the earlier completed tournaments, newest first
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

        async def recent_completed(_db, tournament_type, limit):
            older = [f"old{i}_{tournament_type.value}" for i in range(len(self.older_entrants))]
            return [f"last_{tournament_type.value}", *older][:limit]

        async def participants(tid, _db):
            entrants = self.older_entrants[int(tid[3])] if tid.startswith("old") else self.entrants
            return [SimpleNamespace(hotkey=h) for h in [EMISSION_BURN_HOTKEY, *entrants]]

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
        monkeypatch.setattr(tournament_sql, "get_recent_completed_tournament_ids", recent_completed)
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


async def test_entrants_of_the_last_four_tournaments_are_asked_once_each(env):
    assert image_prebuild.PREBUILD_LOOKBACK_TOURNAMENTS == 4
    env.older_entrants = [["hk2", "hk3"], ["hk4"], ["hk1", "hk5"], ["hk6"]]  # hk6 entered only the fifth newest

    await _text(env, 0.5)

    assert env.pinged == ["hk1", "hk2", "hk3", "hk4", "hk5"]


@pytest.mark.parametrize(
    "repo", ["https://gitlab.com/hk1/trainer", "file:///etc/passwd", "https://github.com/hk1", "--upload-pack=x"]
)
async def test_an_invalid_repository_url_is_skipped(env, caplog, repo):
    env.repos["hk1"] = SimpleNamespace(github_repo=repo, commit_hash="a1" * 20, github_token=None)

    await _text(env, 0.5)

    assert env.hotkeys() == [EMISSION_BURN_HOTKEY, "hk2"]
    assert repo not in caplog.text


async def test_the_loop_survives_an_error(monkeypatch):
    class Stop(Exception):
        pass

    calls = []

    def settings():
        calls.append("settings")
        if len(calls) == 1:
            raise RuntimeError("bad IMAGE_BUILD_WOODPECKER_REPO_ID")
        return object()

    async def cycle(_config):
        calls.append("cycle")

    async def sleep(_seconds):
        if calls.count("cycle") == 1:
            raise Stop

    monkeypatch.setattr(image_prebuild, "load_image_build_settings", settings)
    monkeypatch.setattr(image_prebuild, "run_prebuild_cycle", cycle)
    monkeypatch.setattr(image_prebuild.asyncio, "sleep", sleep)

    with pytest.raises(Stop):
        await image_prebuild.process_image_prebuilds(CONFIG)

    assert calls == ["settings", "settings", "cycle"]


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


# ---------------------------------------------------------------------------------------------------------- pre-pull


def _digest_ref(i: int) -> str:
    return f"registry.example:5000/god/trainers@sha256:{i:064x}"


class FakeTrainers:
    """Trainers answering the pre-pull request each with a status code, a status for every ref (str), a raw
    (status code, body), or an exception raised instead."""

    def __init__(self, monkeypatch, answers: dict[str, object]):
        self.answers = answers
        self.posts: list[tuple[str, list[str]]] = []

        async def trainers(_db):
            return [SimpleNamespace(trainer_ip=ip) for ip in self.answers]

        async def post(url, payload):
            ip = url.removeprefix("http://").split("/", 1)[0]
            self.posts.append((ip, payload["image_refs"]))
            answer = self.answers[ip]
            if isinstance(answer, Exception):
                raise answer
            request = httpx.Request("POST", url)
            if isinstance(answer, tuple):  # (status code, raw body)
                return httpx.Response(answer[0], content=answer[1], request=request)
            if isinstance(answer, str):  # 200, every ref in this state
                return httpx.Response(200, json={"statuses": dict.fromkeys(payload["image_refs"], answer)}, request=request)
            body = {"statuses": {ref: "queued" for ref in payload["image_refs"]}} if answer == 200 else {}
            return httpx.Response(answer, json=body, request=request)

        monkeypatch.setattr(tournament_sql, "get_trainers", trainers)
        monkeypatch.setattr(image_prebuild, "_prepull_post", post)
        monkeypatch.setattr(image_prebuild, "_prepull_warned", set())


def _ready(env, scope: str = SCOPE) -> list[str]:
    """Mark every row of the scope ready, each with its own digest. Returns the refs."""
    refs = []
    for i, key in enumerate(k for k in env.store.order if k[0] == scope):
        ref = _digest_ref(i)
        env.store.rows[key] = env.store.rows[key].model_copy(update={"status": TournamentImageStatus.READY, "image_ref": ref})
        refs.append(ref)
    return refs


async def test_ready_images_are_sent_to_every_trainer_each_cycle(env, monkeypatch):
    fake = FakeTrainers(monkeypatch, {"10.0.0.1:8001": 200, "10.0.0.2:9000": 200})
    await _text(env, 0.5)
    assert fake.posts == []  # nothing ready yet

    refs = _ready(env)
    await _text(env, 0.4)
    await _text(env, 0.3)

    assert len(refs) == 3
    assert sorted(fake.posts) == sorted([("10.0.0.1:8001", refs), ("10.0.0.2:9000", refs)] * 2)


async def test_only_ready_rows_of_the_scope_are_sent(env, monkeypatch):
    fake = FakeTrainers(monkeypatch, {"10.0.0.1:8001": 200})
    await _text(env, 0.5)
    first, *_ = env.store.order
    env.store.rows[first] = env.store.rows[first].model_copy(
        update={"status": TournamentImageStatus.READY, "image_ref": _digest_ref(7)}
    )

    await _text(env, 0.4)
    assert fake.posts == [("10.0.0.1:8001", [_digest_ref(7)])]


async def test_an_old_trainer_is_warned_about_once_per_scope_and_the_others_still_get_the_list(env, monkeypatch, caplog):
    fake = FakeTrainers(
        monkeypatch,
        {"10.0.0.1:8001": 404, "10.0.0.2:8001": 405, "10.0.0.3:8001": httpx.ConnectError("refused"), "10.0.0.4:8001": 200},
    )
    await _text(env, 0.5)
    refs = _ready(env)
    await _text(env, 0.4)
    await _text(env, 0.3)

    assert len(fake.posts) == 8  # every trainer is asked every cycle
    assert caplog.text.count("10.0.0.1:8001 has no pre-pull endpoint") == 1
    assert caplog.text.count("10.0.0.2:8001 has no pre-pull endpoint") == 1
    assert "10.0.0.3:8001 failed" in caplog.text
    assert ("10.0.0.4:8001", refs) in fake.posts


async def test_nothing_is_sent_outside_the_window(env, monkeypatch):
    fake = FakeTrainers(monkeypatch, {"10.0.0.1:8001": 200})
    await _text(env, 0.5)
    _ready(env)
    await _text(env, image_prebuild.PREBUILD_BOSS_LEAD_HOURS + 1)
    assert fake.posts == []


async def test_more_refs_than_one_request_holds_are_sent_in_chunks(monkeypatch):
    fake = FakeTrainers(monkeypatch, {"10.0.0.1:8001": 200})
    refs = [_digest_ref(i) for i in range(TRAINER_PREPULL_MAX_IMAGES * 2 + 1)]
    await image_prebuild.send_prepull("10.0.0.1:8001", SCOPE, refs)
    assert [len(chunk) for _, chunk in fake.posts] == [TRAINER_PREPULL_MAX_IMAGES, TRAINER_PREPULL_MAX_IMAGES, 1]
    assert [ref for _, chunk in fake.posts for ref in chunk] == refs


async def test_a_ref_that_is_not_a_prebuilt_digest_is_not_sent(env, monkeypatch, caplog):
    fake = FakeTrainers(monkeypatch, {"10.0.0.1:8001": 200})
    await _text(env, 0.5)
    first, second, *_ = env.store.order
    env.store.rows[first] = env.store.rows[first].model_copy(
        update={"status": TournamentImageStatus.READY, "image_ref": "ubuntu:latest"}
    )
    env.store.rows[second] = env.store.rows[second].model_copy(
        update={"status": TournamentImageStatus.READY, "image_ref": _digest_ref(3)}
    )

    await _text(env, 0.4)
    assert fake.posts == [("10.0.0.1:8001", [_digest_ref(3)])]
    assert "not sending ['ubuntu:latest']" in caplog.text


@pytest.mark.parametrize(
    "answer",
    [500, (200, b"not json"), (200, b'{"statuses": {"x": "nonsense"}}'), httpx.ConnectError("refused")],
    ids=["server-error", "not-json", "bad-body", "unreachable"],
)
async def test_a_failing_trainer_is_warned_about_once_per_scope_and_never_raises(monkeypatch, caplog, answer):
    fake = FakeTrainers(monkeypatch, {"10.0.0.1:8001": answer})
    caplog.set_level(logging.DEBUG, logger=image_prebuild.logger.name)
    for _ in range(3):
        await image_prebuild.send_prepull("10.0.0.1:8001", SCOPE, [_digest_ref(1)])
    await image_prebuild.send_prepull("10.0.0.1:8001", "pre-quant-20261228", [_digest_ref(1)])

    assert len(fake.posts) == 4
    failures = [r for r in caplog.records if "pre-pull request to trainer 10.0.0.1:8001 failed" in r.getMessage()]
    assert [r.levelno for r in failures] == [logging.WARNING, logging.DEBUG, logging.DEBUG, logging.WARNING]


async def test_a_disk_skip_is_warned_about_once_per_trainer_per_scope(monkeypatch, caplog):
    FakeTrainers(monkeypatch, {"10.0.0.1:8001": "skipped_disk", "10.0.0.2:8001": "pulled"})
    for _ in range(2):
        for ip in ("10.0.0.1:8001", "10.0.0.2:8001"):
            await image_prebuild.send_prepull(ip, SCOPE, [_digest_ref(1), _digest_ref(2)])

    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "trainer 10.0.0.1:8001 skipped pre-pull of 2 image(s) for too little free disk" in warnings[0]

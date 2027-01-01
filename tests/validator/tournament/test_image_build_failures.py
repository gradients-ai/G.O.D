"""Failed image builds: classified from the pipeline and its log, rebuilt from the same snapshot when the failure may be
ours, and held at the scheduler for a while instead of failing the training row (no network, no database)."""

import base64
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from unittest.mock import AsyncMock
from unittest.mock import MagicMock

import httpx
import pytest

import validator.db.constants as cst
from core.models.task_models import TaskType
from validator.db.sql import tournament_images as images_sql
from validator.scoring.constants import EMISSION_BURN_HOTKEY
from validator.tournament import image_builds
from validator.tournament.image_builds import BuildState
from validator.tournament.image_builds import BuildStep
from validator.tournament.image_builds import ImageBuildSettings
from validator.tournament.image_builds import ImageGate
from validator.tournament.image_builds import classify_build_failure
from validator.tournament.models import ImageFailureClass
from validator.tournament.models import TournamentImage
from validator.tournament.models import TournamentImageStatus
from validator.tournament.models import TrainerImageVariant


SETTINGS = ImageBuildSettings(
    woodpecker_url="https://woodpecker.example",
    woodpecker_token="wp-token",
    woodpecker_repo_id=1,
    snapshot_repo="https://github.com/example/snapshot.git",
    snapshot_token="snap-token",
    registry="registry.example",
    registry_username="user",
    registry_password="password",
)
CONFIG = MagicMock(psql_db=None)
DOCKERFILE = "ops/docker/standalone-text-trainer.dockerfile"
STEP = BuildStep(id=7, name="build-and-push", state="failure", exit_code=1, started=100, finished=400)
NOW = datetime.now(timezone.utc)

# A Woodpecker v3.21.0 GET /api/repos/{id}/pipelines/{number} response (trimmed to the fields read).
PIPELINE_V3_21 = {
    "id": 900,
    "number": 358,
    "status": "failure",
    "errors": [{"type": "linter", "message": "deprecated key", "is_warning": True}],
    "created": 1000,
    "started": 1010,
    "finished": 2000,
    "workflows": [
        {
            "id": 11,
            "name": "woodpecker",
            "state": "failure",
            "error": "",
            "agent_id": 1,
            "children": [
                {"id": 41, "pid": 1, "name": "clone", "state": "skipped", "exit_code": 0, "started": 0, "finished": 0},
                {
                    "id": 42,
                    "pid": 2,
                    "name": "build-and-push",
                    "state": "failure",
                    "error": "",
                    "exit_code": 1,
                    "started": 1012,
                    "finished": 1990,
                },
            ],
        }
    ],
}

RUN_FAILED = [
    "#1 [internal] load build definition from Dockerfile",
    "#9 [5/9] RUN pip install -r requirements.txt",
    "#9 ERROR: process \"/bin/sh -c pip install -r requirements.txt\" did not complete successfully: exit code: 1",
]


def _image(**fields) -> TournamentImage:
    values = dict(
        scope="tourn",
        source="0123456789abcdef",
        variant=TrainerImageVariant.TEXT,
        repo="https://github.com/example/trainer",
        hotkey="5Miner",
        status=TournamentImageStatus.BUILDING,
        build_number=358,
        dockerfile=DOCKERFILE,
        updated_at=NOW,
    )
    values.update(fields)
    return TournamentImage(**values)


def _attempts(*attempts: list[str]) -> list[str]:
    lines = ["cloning snapshot"]
    for number, attempt in enumerate(attempts, start=1):
        lines += attempt + [f"attempt {number} failed"]
    return lines


# ------------------------------------------------------------------------------------------------------------ classifier


@pytest.mark.parametrize(
    ("status", "step", "lines", "expected"),
    [
        ("failure", STEP, _attempts(["#12 pushing layers", "#12 ERROR: dial tcp 10.0.0.1:5000: i/o timeout"]), "infra"),
        ("failure", STEP, _attempts(RUN_FAILED), "code"),
        ("failure", STEP, _attempts(RUN_FAILED + ["Could not resolve host: pypi.org"]), "infra"),
        ("failure", STEP, _attempts(["#1 ERROR: failed to read dockerfile: open Dockerfile: no such file"]), "code"),
        ("failure", STEP, _attempts(["#3 ERROR: unexpected status from HEAD request: 503 Service Unavailable"]), "infra"),
        ("killed", STEP, [], "infra"),
        ("canceled", STEP, [], "infra"),
        ("missing", None, [], "infra"),
        ("deadline", STEP, [], "infra"),
        ("failure", STEP, [], "unknown"),
        ("failure", STEP, _attempts(["#5 something odd happened"]), "unknown"),
        ("failure", None, [], "infra"),
        ("failure", BuildStep(id=7, name="build-and-push", state="failure", exit_code=1), [], "infra"),
        ("failure", BuildStep(id=7, name="build-and-push", state="failure", exit_code=2, started=1), [], "infra"),
        ("failure", STEP, ["fatal: could not read Username for 'https://github.com'"], "infra"),
    ],
)
def test_classifier_table(status, step, lines, expected):
    failure_class, reason = classify_build_failure(status, step, lines)
    assert failure_class == ImageFailureClass(expected), reason


RUN_EXIT_100 = '#9 ERROR: process "/bin/sh -c apt-get update" did not complete successfully: exit code: 100'


@pytest.mark.parametrize(
    "line",
    [
        "Err:1 http://archive.ubuntu.com/ubuntu jammy InRelease Temporary failure resolving 'archive.ubuntu.com'",
        "E: Failed to fetch http://archive.ubuntu.com/ubuntu/pool/main/x.deb  Connection timed out",
        "pip._vendor.urllib3.exceptions.ReadTimeoutError: HTTPSConnectionPool(host='pypi.org'): Read timed out.",
        "curl: (28) Operation timed out after 30001 milliseconds",
        "dial tcp: lookup proxy.golang.org on 10.0.0.2:53: no such host",
        "connect: network is unreachable",
        "connect: no route to host",
        "failed to resolve source metadata: context deadline exceeded",
        "#4 ERROR: failed to compute cache key: failed to copy: httpReadSeeker: failed open: unexpected status code "
        "https://registry-1.docker.io/v2/x: 500 Internal Server Error",
    ],
)
def test_network_failures_inside_a_run_step_are_ours(line):
    failure_class, reason = classify_build_failure("failure", STEP, _attempts([f"#9 {line}", RUN_EXIT_100]))
    assert failure_class == ImageFailureClass.INFRA, reason


def test_a_run_killed_with_137_is_unknown():
    line = '#9 ERROR: process "/bin/sh -c python train_prep.py" did not complete successfully: exit code: 137'
    failure_class, reason = classify_build_failure("failure", STEP, _attempts([line]))
    assert failure_class == ImageFailureClass.UNKNOWN, reason


def test_a_copy_of_a_missing_path_is_code():
    line = '#7 ERROR: failed to compute cache key: failed to calculate checksum of ref x::y: "/requirements.txt": not found'
    assert classify_build_failure("failure", STEP, _attempts([line]))[0] == ImageFailureClass.CODE



def test_pipeline_errors_are_ours():
    failure_class, reason = classify_build_failure("failure", STEP, _attempts(RUN_FAILED), ("no agent available",))
    assert failure_class == ImageFailureClass.INFRA
    assert "no agent available" in reason


def test_only_the_last_attempt_is_searched():
    # A network error in attempt 1, a RUN failure alone in attempt 2: the submission's.
    lines = _attempts(["#12 ERROR: connection reset by peer"], RUN_FAILED)
    assert classify_build_failure("failure", STEP, lines)[0] == ImageFailureClass.CODE


def test_a_log_ending_mid_attempt_uses_the_lines_after_the_last_marker():
    lines = _attempts(RUN_FAILED) + ["#12 ERROR: no space left on device"]
    assert classify_build_failure("failure", STEP, lines)[0] == ImageFailureClass.INFRA


# --------------------------------------------------------------------------------------------------------- Woodpecker API


def _patch_http(monkeypatch, handler):
    real = httpx.AsyncClient
    def client(**kwargs):
        return real(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(image_builds.httpx, "AsyncClient", client)


def _log_entry(text: bytes, kind: int = 0) -> dict:
    return {"id": 1, "step_id": 42, "time": 0, "line": 0, "data": base64.b64encode(text).decode(), "type": kind}


async def test_step_log_tail_decodes_output_lines_only(monkeypatch):
    entries = [
        _log_entry(b"first line\n"),
        _log_entry(b"to stderr\n", kind=1),
        _log_entry(b"1", kind=2),
        _log_entry(b"meta", kind=3),
        _log_entry(b"progress", kind=4),
        _log_entry(b"bad \xff byte"),
    ]
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        return httpx.Response(200, json=entries)

    _patch_http(monkeypatch, handler)
    lines = await image_builds.step_log_tail(SETTINGS, 358, 42)
    assert seen == ["/api/repos/1/logs/358/42"]
    assert lines == ["first line", "to stderr", "bad � byte"]


async def test_step_log_tail_drops_control_characters(monkeypatch):
    _patch_http(monkeypatch, lambda request: httpx.Response(200, json=[_log_entry(b"nul\x00 bell\x07 tab\tend\r\n")]))
    assert await image_builds.step_log_tail(SETTINGS, 358, 42) == ["nul bell tab\tend"]


async def test_cancel_build_posts_to_the_v3_cancel_route(monkeypatch):
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path, request.headers["Authorization"]))
        return httpx.Response(204)

    _patch_http(monkeypatch, handler)
    await image_builds.cancel_build(SETTINGS, 358)
    assert seen == [("POST", "/api/repos/1/pipelines/358/cancel", "Bearer wp-token")]


async def test_cancel_build_raises_when_refused(monkeypatch):
    _patch_http(monkeypatch, lambda request: httpx.Response(403, text="forbidden"))
    with pytest.raises(image_builds.BuildServiceError):
        await image_builds.cancel_build(SETTINGS, 358)


async def test_step_log_tail_is_empty_on_an_http_error(monkeypatch):
    _patch_http(monkeypatch, lambda request: httpx.Response(500))
    assert await image_builds.step_log_tail(SETTINGS, 358, 42) == []


async def test_build_state_reads_a_v3_21_pipeline(monkeypatch):
    _patch_http(monkeypatch, lambda request: httpx.Response(200, json=PIPELINE_V3_21))
    state = await image_builds.build_state(SETTINGS, 358)
    assert state.status == "failure"
    assert state.errors == ()  # the linter warning is left out
    assert (state.started, state.finished) == (1010, 2000)
    step = state.failing_step()
    assert (step.id, step.name, step.exit_code) == (42, "build-and-push", 1)


async def test_build_state_of_an_unknown_pipeline_is_missing(monkeypatch):
    _patch_http(monkeypatch, lambda request: httpx.Response(404))
    assert (await image_builds.build_state(SETTINGS, 358)).status == "missing"


# ------------------------------------------------------------------------------------------------------- rebuild policy


@pytest.fixture(autouse=True)
def _no_remembered_failures(monkeypatch):
    monkeypatch.setattr(image_builds, "_failures", {})


class Builds:
    """refresh_building_images with Woodpecker and the SQL module mocked. `calls` records the order of the side effects."""

    def __init__(
        self,
        monkeypatch,
        row: TournamentImage,
        status: str = "failure",
        log: list[str] | None = None,
        created: int | None = None,
        finished: int | None = None,
    ) -> None:
        self.row = row
        self.calls: list[str] = []
        created = created if created is not None else int(datetime.now().timestamp())
        state = BuildState(status=status, created=created, finished=finished, steps=(STEP,))
        monkeypatch.setattr(images_sql, "get_images_with_status", AsyncMock(return_value=[row]))
        monkeypatch.setattr(images_sql, "get_stale_building_images", AsyncMock(return_value=[]))
        monkeypatch.setattr(image_builds, "build_state", AsyncMock(return_value=state))
        self.step_log_tail = AsyncMock(return_value=log if log is not None else [])
        monkeypatch.setattr(image_builds, "step_log_tail", self.step_log_tail)
        self.cancel_build = self._mock(monkeypatch, image_builds, "cancel_build", None)
        self.start_build = self._mock(monkeypatch, image_builds, "start_build", 359)
        self.claim_rebuild = self._mock(monkeypatch, images_sql, "claim_rebuild", True)
        self.release_rebuild = self._mock(monkeypatch, images_sql, "release_rebuild", True)
        self.record_rebuild = self._mock(monkeypatch, images_sql, "record_rebuild", True)
        self.mark_image_failed = self._mock(monkeypatch, images_sql, "mark_image_failed", True)
        self.mark_image_ready = self._mock(monkeypatch, images_sql, "mark_image_ready", True)
        monkeypatch.setattr(images_sql, "count_unfinished", AsyncMock(return_value=0))
        self.delete_snapshot = MagicMock()
        monkeypatch.setattr(image_builds, "delete_snapshot_branch", self.delete_snapshot)

    def _mock(self, monkeypatch, module, name: str, value) -> AsyncMock:
        mock = AsyncMock(return_value=value)

        async def recorded(*args, **kwargs):
            self.calls.append(name)
            return await mock(*args, **kwargs)

        monkeypatch.setattr(module, name, recorded)
        return mock

    async def refresh(self) -> None:
        await image_builds.refresh_building_images(SETTINGS, CONFIG)

    def failed_with(self) -> tuple[str, ImageFailureClass]:
        self.mark_image_failed.assert_awaited_once()
        _row, error, failure_class, _db = self.mark_image_failed.await_args.args
        return error, failure_class


INFRA_LOG = _attempts(["#12 ERROR: failed to push registry.example/god/trainers:tag: i/o timeout"])


async def test_an_infra_failure_is_rebuilt_from_the_same_snapshot(monkeypatch):
    builds = Builds(monkeypatch, _image(), log=INFRA_LOG)
    await builds.refresh()
    builds.start_build.assert_awaited_once_with(
        SETTINGS, "t/tourn/0123456789abcdef", DOCKERFILE, "tourn-0123456789abcdef-text"
    )
    assert builds.calls == ["claim_rebuild", "start_build", "record_rebuild"]
    _row, number, _db = builds.record_rebuild.await_args.args
    assert number == 359
    _row, error, _db = builds.claim_rebuild.await_args.args
    assert error.startswith('[infra] build #358 ended: failure (step build-and-push, exit 1); matched "i/o timeout"')
    assert "--- last lines of build #358 ---" in error
    builds.mark_image_failed.assert_not_awaited()
    builds.delete_snapshot.assert_not_called()


async def test_an_unknown_failure_is_rebuilt(monkeypatch):
    builds = Builds(monkeypatch, _image(), log=[])
    await builds.refresh()
    builds.record_rebuild.assert_awaited_once()


async def test_a_cancelled_pipeline_is_rebuilt(monkeypatch):
    builds = Builds(monkeypatch, _image(), status="canceled")
    await builds.refresh()
    builds.record_rebuild.assert_awaited_once()


async def test_rebuilds_stop_at_the_limit(monkeypatch):
    builds = Builds(monkeypatch, _image(rebuild_attempts=image_builds.MAX_REBUILDS), log=INFRA_LOG)
    await builds.refresh()
    builds.start_build.assert_not_awaited()
    error, failure_class = builds.failed_with()
    assert failure_class == ImageFailureClass.INFRA
    assert error.splitlines()[0].endswith("; rebuilt 2 times")
    builds.delete_snapshot.assert_called_once()


async def test_a_code_failure_is_not_rebuilt(monkeypatch):
    builds = Builds(monkeypatch, _image(), log=_attempts(RUN_FAILED))
    await builds.refresh()
    builds.start_build.assert_not_awaited()
    error, failure_class = builds.failed_with()
    assert failure_class == ImageFailureClass.CODE
    assert error.startswith("[code] build #358 ended: failure")
    assert "did not complete successfully: exit code: 1" in error


async def test_a_rebuild_that_cannot_start_leaves_the_row_for_the_next_cycle(monkeypatch):
    builds = Builds(monkeypatch, _image(), log=[])
    builds.start_build.side_effect = image_builds.BuildServiceError("Woodpecker refused the build (502)")
    await builds.refresh()
    builds.record_rebuild.assert_not_awaited()
    builds.mark_image_failed.assert_not_awaited()
    assert builds.calls == ["claim_rebuild", "start_build", "release_rebuild"]
    # The next cycle tries again without reading the log again.
    await builds.refresh()
    builds.step_log_tail.assert_awaited_once()
    assert builds.start_build.await_count == 2


async def test_a_rebuild_that_cannot_start_past_the_deadline_fails_as_infra(monkeypatch):
    stale = NOW - timedelta(seconds=image_builds.BUILD_DEADLINE_SECONDS + 60)
    builds = Builds(monkeypatch, _image(updated_at=stale), log=_attempts(["#5 something odd happened"]))
    builds.start_build.side_effect = image_builds.BuildServiceError("Woodpecker refused the build (502)")
    await builds.refresh()
    error, failure_class = builds.failed_with()
    assert failure_class == ImageFailureClass.INFRA
    assert "rebuild did not start: BuildServiceError" in error.splitlines()[0]


async def test_a_row_without_a_stored_dockerfile_fails_with_its_class(monkeypatch):
    builds = Builds(monkeypatch, _image(dockerfile=None), log=INFRA_LOG)
    await builds.refresh()
    builds.start_build.assert_not_awaited()
    error, failure_class = builds.failed_with()
    assert failure_class == ImageFailureClass.INFRA
    assert "no Dockerfile stored, not rebuilt" in error


async def test_the_log_tail_is_bounded_and_sanitised(monkeypatch):
    log = [f"line {i} snap-token" for i in range(500)] + RUN_FAILED + ["attempt 1 failed"]
    builds = Builds(monkeypatch, _image(), log=log)
    await builds.refresh()
    error, _class = builds.failed_with()
    tail = error.split("---\n", 1)[1]
    assert len(tail.splitlines()) <= image_builds.ERROR_TAIL_LINES
    assert len(tail) <= image_builds.ERROR_TAIL_CHARS
    assert "snap-token" not in error


async def test_the_log_tail_keeps_its_lines_when_it_holds_urls(monkeypatch):
    log = ["Collecting torch@https://download.example/torch.whl", "Downloading https://user:secret@pypi.example/x"]
    builds = Builds(monkeypatch, _image(), log=_attempts(log + RUN_FAILED))
    await builds.refresh()
    error, _class = builds.failed_with()
    tail = error.split("---\n", 1)[1].splitlines()
    assert tail[1:3] == ["Collecting torch@https://download.example/torch.whl", "Downloading https://pypi.example/x"]
    assert "secret" not in error


async def test_a_nul_byte_in_the_log_is_not_written(monkeypatch):
    builds = Builds(monkeypatch, _image(), log=_attempts(["#9 printing \x00 here", RUN_FAILED[-1]]))
    await builds.refresh()
    error, failure_class = builds.failed_with()
    assert failure_class == ImageFailureClass.CODE
    assert "\x00" not in error
    assert "#9 printing  here" in error


async def test_a_failed_write_is_retried_without_the_log_tail(monkeypatch):
    builds = Builds(monkeypatch, _image(), log=_attempts(RUN_FAILED))
    builds.mark_image_failed.side_effect = [ValueError("invalid byte sequence"), True]
    await builds.refresh()
    first, second = (call.args[1] for call in builds.mark_image_failed.await_args_list)
    assert "--- last lines" in first
    assert second == first.split("\n", 1)[0]
    builds.delete_snapshot.assert_called_once()


async def test_a_claim_that_cannot_store_the_tail_stores_the_summary_and_rebuilds(monkeypatch):
    builds = Builds(monkeypatch, _image(), log=INFRA_LOG)
    builds.claim_rebuild.side_effect = [ValueError("invalid byte sequence"), True]
    await builds.refresh()
    assert "--- last lines" not in builds.claim_rebuild.await_args.args[1]
    builds.start_build.assert_awaited_once()


async def test_a_write_failing_after_the_rebuild_started_cannot_start_more_than_the_limit(monkeypatch):
    # record_rebuild fails every time: the row keeps the old build number, but each claim counts a rebuild first.
    row = _image()
    builds = Builds(monkeypatch, row, log=INFRA_LOG)
    builds.record_rebuild.side_effect = RuntimeError("database gone")
    for attempts in range(image_builds.MAX_REBUILDS + 2):
        row = _image(rebuild_attempts=min(attempts, image_builds.MAX_REBUILDS))
        monkeypatch.setattr(images_sql, "get_images_with_status", AsyncMock(return_value=[row]))
        await builds.refresh()
    assert builds.start_build.await_count == image_builds.MAX_REBUILDS
    assert builds.calls[:2] == ["claim_rebuild", "start_build"]


async def test_a_row_changed_meanwhile_is_not_rebuilt(monkeypatch):
    builds = Builds(monkeypatch, _image(), log=INFRA_LOG)
    builds.claim_rebuild.return_value = False
    await builds.refresh()
    builds.start_build.assert_not_awaited()
    builds.mark_image_failed.assert_not_awaited()


async def test_a_row_changed_meanwhile_is_not_failed_or_its_snapshot_dropped(monkeypatch):
    builds = Builds(monkeypatch, _image(), log=_attempts(RUN_FAILED))
    builds.mark_image_failed.return_value = False
    await builds.refresh()
    builds.delete_snapshot.assert_not_called()


OLD = int(datetime.now().timestamp()) - image_builds.BUILD_DEADLINE_SECONDS - 60


async def test_a_build_past_the_deadline_is_cancelled_before_its_rebuild(monkeypatch):
    builds = Builds(monkeypatch, _image(), status="running", created=OLD)
    await builds.refresh()
    assert builds.calls == ["cancel_build", "claim_rebuild", "start_build", "record_rebuild"]
    assert builds.cancel_build.await_args.args == (SETTINGS, 358)
    assert builds.claim_rebuild.await_args.args[1].startswith("[infra] build #358 still running after the deadline")


async def test_a_cancel_that_fails_does_not_stop_the_rebuild(monkeypatch):
    builds = Builds(monkeypatch, _image(), status="pending", created=OLD)
    builds.cancel_build.side_effect = image_builds.BuildServiceError("Woodpecker refused the cancel (500)")
    await builds.refresh()
    builds.start_build.assert_awaited_once()
    builds.record_rebuild.assert_awaited_once()


async def test_a_running_build_within_the_deadline_is_left_alone(monkeypatch):
    builds = Builds(monkeypatch, _image(), status="running")
    await builds.refresh()
    assert builds.calls == []


async def test_a_success_is_recorded_on_the_build_read(monkeypatch):
    builds = Builds(monkeypatch, _image(), status="success")
    monkeypatch.setattr(image_builds, "image_digest", AsyncMock(return_value="sha256:abc"))
    await builds.refresh()
    assert builds.mark_image_ready.await_args.args[1] == "registry.example/god/trainers@sha256:abc"
    builds.delete_snapshot.assert_called_once()


async def test_a_success_without_a_manifest_waits_then_is_rebuilt(monkeypatch):
    missing = AsyncMock(side_effect=image_builds.BuildServiceError("Registry has no manifest"))
    monkeypatch.setattr(image_builds, "image_digest", missing)
    now = int(datetime.now().timestamp())
    builds = Builds(monkeypatch, _image(), status="success", finished=now - 60)
    await builds.refresh()
    assert builds.calls == []
    builds = Builds(monkeypatch, _image(), status="success", finished=now - image_builds.MANIFEST_GRACE_SECONDS - 60)
    await builds.refresh()
    assert builds.calls == ["claim_rebuild", "start_build", "record_rebuild"]
    assert builds.claim_rebuild.await_args.args[1].startswith("[infra] build #358 succeeded, but the registry has no manifest")


# ---------------------------------------------------------------------------------------------------------- start path


async def test_a_missing_dockerfile_fails_as_code(monkeypatch):
    row = _image(status=TournamentImageStatus.PENDING, build_number=None, dockerfile=None)
    monkeypatch.setattr(image_builds, "snapshot_submission", lambda *args: {variant: None for variant in TrainerImageVariant})
    failed = AsyncMock()
    monkeypatch.setattr(images_sql, "mark_image_failed", failed)
    monkeypatch.setattr(images_sql, "count_unfinished", AsyncMock(return_value=1))
    await image_builds._start_source([row], SETTINGS, CONFIG)
    assert failed.await_args.args[2] == ImageFailureClass.CODE


async def test_the_dockerfile_is_stored_when_the_build_starts(monkeypatch):
    row = _image(status=TournamentImageStatus.PENDING, build_number=None, dockerfile=None)
    dockerfiles = {variant: None for variant in TrainerImageVariant} | {TrainerImageVariant.TEXT: DOCKERFILE}
    monkeypatch.setattr(image_builds, "snapshot_submission", lambda *args: dockerfiles)
    monkeypatch.setattr(image_builds, "start_build", AsyncMock(return_value=358))
    building = AsyncMock()
    monkeypatch.setattr(images_sql, "mark_image_building", building)
    monkeypatch.setattr(images_sql, "count_unfinished", AsyncMock(return_value=1))
    await image_builds._start_source([row], SETTINGS, CONFIG)
    assert building.await_args.args[1:3] == (358, DOCKERFILE)


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (image_builds.SourceFetchError("git fetch failed: not found"), ImageFailureClass.UNKNOWN),
        (image_builds.SnapshotError("git push failed: denied"), ImageFailureClass.INFRA),
    ],
)
async def test_snapshot_failures_are_classified(monkeypatch, error, expected):
    row = _image(status=TournamentImageStatus.PENDING, build_number=None, dockerfile=None)

    def snapshot(*args):
        raise error

    monkeypatch.setattr(image_builds, "snapshot_submission", snapshot)
    recorded = AsyncMock()
    monkeypatch.setattr(images_sql, "record_start_failure", recorded)
    await image_builds._start_source([row], SETTINGS, CONFIG)
    assert recorded.await_args.args[3] == expected


# ---------------------------------------------------------------------------------------------------------------- gate


async def _gate(monkeypatch, image: TournamentImage, hotkey: str = "5Miner") -> ImageGate:
    monkeypatch.setattr(image_builds, "load_image_build_settings", lambda: SETTINGS)
    monkeypatch.setattr(images_sql, "get_image", AsyncMock(return_value=image))
    gate, _detail = await image_builds.image_for_training(
        "tourn", hotkey, image.repo, None, None, TaskType.INSTRUCTTEXTTASK, None, CONFIG
    )
    return gate


EXPIRED = NOW - timedelta(seconds=image_builds.IMAGE_FAILURE_HOLD_SECONDS + 60)


@pytest.mark.parametrize(
    ("failure_class", "updated_at", "hotkey", "expected"),
    [
        (ImageFailureClass.INFRA, NOW, "5Miner", ImageGate.HELD),
        (ImageFailureClass.UNKNOWN, NOW, "5Miner", ImageGate.HELD),
        (ImageFailureClass.INFRA, EXPIRED, "5Miner", ImageGate.FAILED),
        (ImageFailureClass.CODE, NOW, "5Miner", ImageGate.HELD),
        (ImageFailureClass.CODE, EXPIRED, "5Miner", ImageGate.FAILED),
        (ImageFailureClass.CODE, NOW, EMISSION_BURN_HOTKEY, ImageGate.HELD),
        (ImageFailureClass.CODE, EXPIRED, EMISSION_BURN_HOTKEY, ImageGate.FAILED),
        (None, NOW, "5Miner", ImageGate.FAILED),
    ],
)
async def test_gate_holds_a_failure_that_may_be_ours(monkeypatch, failure_class, updated_at, hotkey, expected):
    image = _image(status=TournamentImageStatus.FAILED, failure_class=failure_class, updated_at=updated_at, error="[x] y")
    assert await _gate(monkeypatch, image, hotkey) == expected


# ----------------------------------------------------------------------------------------------------------------- SQL


def _mock_psql():
    conn = MagicMock()
    conn.execute = AsyncMock(return_value="UPDATE 1")
    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=conn)
    cm.__aexit__ = AsyncMock(return_value=False)
    psql = MagicMock()
    psql.connection = AsyncMock(return_value=cm)
    return psql, conn


async def test_claim_rebuild_counts_first_and_is_guarded():
    psql, conn = _mock_psql()
    assert await images_sql.claim_rebuild(_image(rebuild_attempts=1), "[infra] build #358 ended", psql)
    query, *args = conn.execute.await_args.args
    assert f"{cst.IMAGE_REBUILD_ATTEMPTS} = {cst.IMAGE_REBUILD_ATTEMPTS} + 1" in query
    assert f"{cst.UPDATED_AT}" not in query  # the deadline for starting the rebuild is not pushed back
    assert f"{cst.IMAGE_STATUS} = $5 AND {cst.IMAGE_BUILD_NUMBER} = $6 AND {cst.IMAGE_REBUILD_ATTEMPTS} = $7" in query
    assert args == ["tourn", "0123456789abcdef", "text", "[infra] build #358 ended", "building", 358, 1]


async def test_release_rebuild_undoes_the_claim():
    psql, conn = _mock_psql()
    await images_sql.release_rebuild(_image(rebuild_attempts=1), psql)
    query, *args = conn.execute.await_args.args
    assert f"{cst.UPDATED_AT}" not in query
    assert args == ["tourn", "0123456789abcdef", "text", 1, "building", 358, 2]


async def test_record_rebuild_keeps_the_row_building_on_the_new_pipeline():
    psql, conn = _mock_psql()
    await images_sql.record_rebuild(_image(rebuild_attempts=1), 359, psql)
    query, *args = conn.execute.await_args.args
    assert f"{cst.IMAGE_STATUS} = $5 AND {cst.IMAGE_BUILD_NUMBER} = $6 AND {cst.IMAGE_REBUILD_ATTEMPTS} = $7" in query
    assert f"SET {cst.IMAGE_STATUS}" not in query
    assert args == ["tourn", "0123456789abcdef", "text", 359, "building", 358, 2]


async def test_mark_image_failed_stores_the_class_on_the_build_read():
    psql, conn = _mock_psql()
    await images_sql.mark_image_failed(_image(), "[code] boom", ImageFailureClass.CODE, psql)
    query, *args = conn.execute.await_args.args
    assert f"{cst.IMAGE_FAILURE_CLASS} = $6" in query
    assert f"{cst.IMAGE_STATUS} = $7 AND {cst.IMAGE_BUILD_NUMBER} = $8" in query
    assert args == ["tourn", "0123456789abcdef", "text", "failed", "[code] boom", "code", "building", 358]


async def test_mark_image_failed_on_a_pending_row_is_guarded_on_pending():
    psql, conn = _mock_psql()
    row = _image(status=TournamentImageStatus.PENDING, build_number=None)
    await images_sql.mark_image_failed(row, "[code] no Dockerfile", ImageFailureClass.CODE, psql)
    query, *args = conn.execute.await_args.args
    assert query.rstrip().endswith(f"{cst.IMAGE_STATUS} = $7")
    assert args[-1] == "pending"


async def test_mark_image_ready_is_guarded_and_reports_a_changed_row():
    psql, conn = _mock_psql()
    conn.execute.return_value = "UPDATE 0"
    assert not await images_sql.mark_image_ready(_image(), "registry.example/god/trainers@sha256:abc", psql)
    query, *args = conn.execute.await_args.args
    assert f"{cst.IMAGE_STATUS} = $6 AND {cst.IMAGE_BUILD_NUMBER} = $7" in query
    assert args[-2:] == ["building", 358]


async def test_rows_read_back_with_their_failure_fields():
    row = {
        cst.IMAGE_SCOPE: "tourn",
        cst.IMAGE_SOURCE: "0123456789abcdef",
        cst.IMAGE_VARIANT: "text",
        cst.IMAGE_REPO: "https://github.com/example/trainer",
        cst.IMAGE_COMMIT_HASH: None,
        cst.IMAGE_GITHUB_TOKEN: None,
        cst.IMAGE_HOTKEY: "5Miner",
        cst.IMAGE_STATUS: "failed",
        cst.IMAGE_BUILD_NUMBER: 358,
        cst.IMAGE_BUILD_ATTEMPTS: 0,
        cst.IMAGE_REF: None,
        cst.IMAGE_ERROR: "[infra] x",
        cst.IMAGE_REUSED_FROM_SCOPE: None,
        cst.IMAGE_DOCKERFILE: DOCKERFILE,
        cst.IMAGE_REBUILD_ATTEMPTS: 2,
        cst.IMAGE_FAILURE_CLASS: "infra",
        cst.UPDATED_AT: NOW,
    }
    image = images_sql._row_to_image(row)
    assert (image.failure_class, image.rebuild_attempts, image.dockerfile) == (ImageFailureClass.INFRA, 2, DOCKERFILE)

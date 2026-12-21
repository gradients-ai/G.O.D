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


class Builds:
    """refresh_building_images with Woodpecker and the SQL module mocked."""

    def __init__(self, monkeypatch, row: TournamentImage, status: str = "failure", log: list[str] | None = None) -> None:
        self.row = row
        state = BuildState(status=status, created=int(datetime.now().timestamp()), steps=(STEP,))
        monkeypatch.setattr(images_sql, "get_images_with_status", AsyncMock(return_value=[row]))
        monkeypatch.setattr(image_builds, "build_state", AsyncMock(return_value=state))
        monkeypatch.setattr(image_builds, "step_log_tail", AsyncMock(return_value=log if log is not None else []))
        self.start_build = AsyncMock(return_value=359)
        monkeypatch.setattr(image_builds, "start_build", self.start_build)
        self.record_rebuild = AsyncMock()
        monkeypatch.setattr(images_sql, "record_rebuild", self.record_rebuild)
        self.mark_image_failed = AsyncMock()
        monkeypatch.setattr(images_sql, "mark_image_failed", self.mark_image_failed)
        monkeypatch.setattr(images_sql, "count_unfinished", AsyncMock(return_value=0))
        self.delete_snapshot = MagicMock()
        monkeypatch.setattr(image_builds, "delete_snapshot_branch", self.delete_snapshot)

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
    row, number, error, _db = builds.record_rebuild.await_args.args
    assert number == 359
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
        (ImageFailureClass.CODE, NOW, "5Miner", ImageGate.FAILED),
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


async def test_record_rebuild_keeps_the_row_building_on_the_new_pipeline():
    psql, conn = _mock_psql()
    await images_sql.record_rebuild(_image(), 359, "[infra] build #358 ended", psql)
    query, *args = conn.execute.await_args.args
    assert f"{cst.IMAGE_REBUILD_ATTEMPTS} = {cst.IMAGE_REBUILD_ATTEMPTS} + 1" in query
    assert f"{cst.IMAGE_STATUS} =" not in query
    assert args == ["tourn", "0123456789abcdef", "text", 359, "[infra] build #358 ended"]


async def test_mark_image_failed_stores_the_class():
    psql, conn = _mock_psql()
    await images_sql.mark_image_failed(_image(), "[code] boom", ImageFailureClass.CODE, psql)
    query, *args = conn.execute.await_args.args
    assert f"{cst.IMAGE_FAILURE_CLASS} = $6" in query
    assert args == ["tourn", "0123456789abcdef", "text", "failed", "[code] boom", "code"]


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
        cst.IMAGE_DOCKERFILE: DOCKERFILE,
        cst.IMAGE_REBUILD_ATTEMPTS: 2,
        cst.IMAGE_FAILURE_CLASS: "infra",
        cst.UPDATED_AT: NOW,
    }
    image = images_sql._row_to_image(row)
    assert (image.failure_class, image.rebuild_attempts, image.dockerfile) == (ImageFailureClass.INFRA, 2, DOCKERFILE)

"""
Trainer images, built on the image build box before training. Trainers never build: every training job runs one of these.

An image is identified by (scope, source, variant): scope is the tournament id ('untracked' for a training row outside a
tournament, pre-<type>-<YYYYMMDD> for a prebuild), source the code (repo and commit) and variant the Dockerfile family.
When a tournament is active, its participants' images are queued at once. Any other training row (a benchmark, a hotkey
added later) queues its own image the first time the scheduler sees it. The same code is built once per scope, whoever
it is for.

Reuse: a scope that needs an image first looks for a donor, a row of the same source and variant in any other scope,
built from a pinned commit and created within REUSE_MAX_AGE_HOURS. A ready donor gives this scope a ready row at once
(same image_ref, reused_from_scope set); a pending one or one on its first build makes it wait (nothing is queued); with
no donor, a failed one or one being rebuilt after a failure, the image is built for this scope. Code without a pinned
commit (the default branch) is never reused.

Prebuild (image_prebuild.py): before each text and compression tournament starts, the images of the boss and of the
entrants of the last 4 tournaments of the type are built in the scope pre-<type>-<YYYYMMDD>, so at the start the
tournament reuses them. A miner whose commit changed since has a new source, so no donor: that image is built at the
start as usual.

For each source the validator copies the commit into a private snapshot repo (branch t/<scope>/<source>), then asks
Woodpecker to build each variant. The build runs on the image build box (ops/image_builder/) and pushes to its Zot
registry; the validator records the digest and the scheduler hands it to the trainer as TrainerProxyRequest.prebuilt_image.
All images share one registry repository, so the layers they have in common are uploaded and stored once.

Builds are started boss first, then tournament (and untracked) rows, then prebuild rows, each oldest first (a prebuild
row an active tournament's row waits on counts as a tournament row), and only while fewer than
IMAGE_BUILD_MAX_OUTSTANDING images are building, so Woodpecker never holds a queue the order cannot change.

Row states (table tournament_images): pending -> building -> ready | failed (a reused row starts ready). A pending row
whose snapshot or build start fails is retried each cycle up to MAX_START_ATTEMPTS; the build recipe retries the build
itself. A build that fails is classified from its pipeline and the tail of its log (classify_build_failure): infra (our
side), code (the submission) or unknown. An infra or unknown failure is rebuilt from the same snapshot and Dockerfile, up
to MAX_REBUILDS times; the row stays building on the new pipeline meanwhile. A row still building BUILD_DEADLINE_SECONDS
after its pipeline started (by updated_at, or the pipeline's created time) is handled as a failed build, even when its
state cannot be looked up, so it does not hold a build slot; its pipeline is cancelled before the rebuild. A successful
build whose tag the registry does not serve is handled as an infra failure. A code failure is not rebuilt. A failed row
keeps its class and, in error, a one-line summary followed by the log tail.

A failed image holds the training rows that need it (ImageGate.HELD, they stay pending) for IMAGE_FAILURE_HOLD_SECONDS
after the failure, whatever its class, so a person can look before the row fails (a code failure can still be ours, such
as a check that needs a GPU the build box lacks): deleting the image row in that window queues a fresh build. After the
window the rows fail. The snapshot branch is deleted once every variant of it is ready or failed.

Every IMAGE_BUILD_* setting but IMAGE_BUILD_MAX_OUTSTANDING is required. Without them no image is built and tournament
training rows wait.
"""

import asyncio
import base64
import hashlib
import os
import re
import subprocess
import tempfile
import time
from collections.abc import Awaitable
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from datetime import timezone
from enum import Enum

import httpx

from core.constants.docker import IMAGE_DOCKERFILE_PATHS
from core.constants.docker import IMAGE_TOOLKIT_DOCKERFILE_PATHS
from core.constants.docker import TEXT_DOCKERFILE_PATHS
from core.git import build_authenticated_git_url
from core.git import git_subprocess_env
from core.git import sanitize_git_text
from core.git import validate_commit_hash
from core.git import validate_github_repo_url
from core.logging import get_logger
from core.models.image_models import ImageModelType
from core.models.task_models import TaskType
from core.models.tournament_models import TournamentType
from validator.app.config import Config
from validator.db.sql import tournament_images as images_sql
from validator.db.sql import tournaments as tournament_sql
from validator.scoring.constants import EMISSION_BURN_HOTKEY
from validator.tournament.models import ImageFailureClass
from validator.tournament.models import TournamentImage
from validator.tournament.models import TournamentImageStatus
from validator.tournament.models import TournamentStatus
from validator.tournament.models import TrainerImageVariant


logger = get_logger(__name__)

CYCLE_INTERVAL_SECONDS = 30
MAX_START_ATTEMPTS = 3
# Sources snapshotted and handed to Woodpecker at once. Woodpecker queues the builds and runs them as the agent allows.
START_CONCURRENCY = 8
GIT_TIMEOUT_SECONDS = 600
HTTP_TIMEOUT_SECONDS = 30
# A build still not finished after this long is failed (the recipe's own limit is 60 minutes per run). A rebuild that
# Woodpecker does not accept is tried each cycle until the row's last update is this old.
BUILD_DEADLINE_SECONDS = 4 * 3600
# Pipelines started again after an infra or unknown failure, from the same snapshot. A code failure is never rebuilt.
MAX_REBUILDS = 2
# How long after any image failure its training rows are held, not failed.
IMAGE_FAILURE_HOLD_SECONDS = 2 * 3600
LOG_TIMEOUT_SECONDS = 60
# Log lines read to classify a failure, and the tail stored in the row's error.
LOG_CLASSIFY_LINES = 400
ERROR_TAIL_LINES = 40
ERROR_TAIL_CHARS = 3000
UNTRACKED_SCOPE = "untracked"
PREBUILD_SCOPE_PREFIX = "pre-"
# A row of another scope serves as a donor only while it is this recent (images stay in the registry for
# IMAGE_RETENTION_HOURS after push, ops/image_builder/env.example).
REUSE_MAX_AGE_HOURS = 24
# Builds Woodpecker holds at once (building rows); the rest wait here as pending, in priority order.
DEFAULT_MAX_OUTSTANDING_BUILDS = 3
SNAPSHOT_BRANCH_PREFIX = "t/"
# Scope and source are path segments of a git ref. Reject option-like names and anything git treats specially.
_SNAPSHOT_BRANCH_PATTERN = re.compile(r"t/[A-Za-z0-9._-]+/[A-Za-z0-9._-]+")
REGISTRY_REPOSITORY = "god/trainers"
WOODPECKER_CONFIG_PATHS = (".woodpecker.yml", ".woodpecker.yaml", ".woodpecker")
# CI config never copied into the snapshot repo: it would run submission code in our org (GitHub Actions), and
# pushing it needs a token with the GitHub `workflow` permission.
SNAPSHOT_EXCLUDED_PATHS = (*WOODPECKER_CONFIG_PATHS, ".github/workflows")
# A Cascade entry's raw answers files (validator/side_tournament/repo_answers.py) never reach the image: the job gets only
# its stage's cleaned file, at ANSWERS_PATH.
CASCADE_SNAPSHOT_EXCLUDED_PATHS = ("answers",)

DOCKERFILE_PATHS: dict[TrainerImageVariant, tuple[str, ...]] = {
    TrainerImageVariant.TEXT: TEXT_DOCKERFILE_PATHS,
    TrainerImageVariant.IMAGE: IMAGE_DOCKERFILE_PATHS,
    TrainerImageVariant.IMAGE_TOOLKIT: IMAGE_TOOLKIT_DOCKERFILE_PATHS,
}
# Compression jobs run the text Dockerfile, like text jobs.
TOURNAMENT_VARIANTS: dict[TournamentType, tuple[TrainerImageVariant, ...]] = {
    TournamentType.TEXT: (TrainerImageVariant.TEXT,),
    TournamentType.QUANT: (TrainerImageVariant.TEXT,),
    TournamentType.IMAGE: (TrainerImageVariant.IMAGE, TrainerImageVariant.IMAGE_TOOLKIT),
}
WOODPECKER_DONE = "success"
WOODPECKER_FAILED = frozenset({"failure", "error", "killed", "canceled", "declined", "skipped"})
# Status given to a build past BUILD_DEADLINE_SECONDS, and to a pipeline Woodpecker no longer knows.
DEADLINE_STATUS = "deadline"
MISSING_STATUS = "missing"
# Status given to a successful build whose tag the registry still does not serve MANIFEST_GRACE_SECONDS after it finished.
NO_MANIFEST_STATUS = "no manifest"
MANIFEST_GRACE_SECONDS = 600
# Woodpecker log line types holding the step's output (stdout, stderr); the others are exit code, metadata, progress.
LOG_OUTPUT_TYPES = frozenset({0, 1})
MANIFEST_ACCEPT = ", ".join(
    [
        "application/vnd.oci.image.manifest.v1+json",
        "application/vnd.oci.image.index.v1+json",
        "application/vnd.docker.distribution.manifest.v2+json",
    ]
)

# Failure classification (classify_build_failure), first match wins. Extend these lists when a new signature shows up in a
# stored log tail. A wrong infra costs a bounded rebuild; a wrong code fails a miner for our fault.
# Pipeline statuses that are never the submission's doing.
INFRA_STATUSES = frozenset(
    {"error", "killed", "canceled", "declined", "skipped", MISSING_STATUS, DEADLINE_STATUS, NO_MANIFEST_STATUS}
)
# The recipe exits 2 when a build variable is missing.
MISSING_VARIABLE_EXIT_CODE = 2
# Searched, lower-cased, in the last build attempt of the log.
INFRA_LOG_PATTERNS = (
    "i/o timeout",
    "tls handshake",
    "connection reset",
    "connection refused",
    "unexpected eof",
    "no space left on device",
    "temporary failure in name resolution",
    "temporary failure resolving",
    "could not resolve host",
    "no such host",
    "network is unreachable",
    "no route to host",
    "failed to fetch",
    "timed out",
    "context deadline exceeded",
    "httpreadseeker",
    "unexpected status code",
    "500 internal server error",
    "toomanyrequests",
    "429 too many requests",
    "failed to push",
    "failed to do request",
    "rpc error: code = unavailable",
    'no builder "god"',
    "cannot connect to the docker daemon",
)
INFRA_LOG_REGEXES = (re.compile(r"\b50[234] (bad gateway|service unavailable|gateway time-?out)\b"),)
# A RUN killed by SIGKILL: out of memory on the build box, or the submission's own doing. Cannot tell which.
UNKNOWN_LOG_REGEXES = (re.compile(r"exit code: 137\b"),)
CODE_LOG_REGEXES = (re.compile(r"failed to compute cache key:.*not found"),)  # a COPY of a path the repo does not have
CODE_LOG_PATTERNS = (
    "failed to read dockerfile",
    "dockerfile parse error",
    "pull access denied",
    "manifest unknown",
    "did not complete successfully: exit code",
)
# The recipe prints "attempt N failed" after each failed buildx run; buildx --progress=plain lines start with "#<n> ".
_ATTEMPT_FAILED = re.compile(r"^attempt \d+ failed")
# C0 control characters and DEL, except tab and newline: Postgres TEXT rejects NUL, and the log is the submission's output.
_CONTROL_CHARACTERS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
_BUILDX_LINE = re.compile(r"^#\d+ ")


@dataclass(frozen=True)
class ImageBuildSettings:
    woodpecker_url: str  # https://host, without /api
    woodpecker_token: str
    woodpecker_repo_id: int
    snapshot_repo: str  # https://github.com/<owner>/<repo>.git, private
    snapshot_token: str  # read and write on snapshot_repo
    registry: str  # host[:port] of the Zot registry
    registry_username: str  # read-only registry login, to look up digests
    registry_password: str


def load_image_build_settings() -> ImageBuildSettings | None:
    """The required IMAGE_BUILD_* settings, or None when any is missing."""
    values = {
        "woodpecker_url": (os.getenv("IMAGE_BUILD_WOODPECKER_URL") or "").rstrip("/"),
        "woodpecker_token": os.getenv("IMAGE_BUILD_WOODPECKER_TOKEN") or "",
        "woodpecker_repo_id": os.getenv("IMAGE_BUILD_WOODPECKER_REPO_ID") or "",
        "snapshot_repo": os.getenv("IMAGE_BUILD_SNAPSHOT_REPO") or "",
        "snapshot_token": os.getenv("IMAGE_BUILD_SNAPSHOT_TOKEN") or "",
        "registry": (os.getenv("IMAGE_BUILD_REGISTRY") or "").removeprefix("https://").rstrip("/"),
        "registry_username": os.getenv("IMAGE_BUILD_REGISTRY_USERNAME") or "",
        "registry_password": os.getenv("IMAGE_BUILD_REGISTRY_PASSWORD") or "",
    }
    if not all(values.values()):
        return None
    return ImageBuildSettings(**{**values, "woodpecker_repo_id": int(values["woodpecker_repo_id"])})


def max_outstanding_builds() -> int:
    """IMAGE_BUILD_MAX_OUTSTANDING (optional): images building at once; match the box's IMAGE_BUILD_CONCURRENCY."""
    value = os.getenv("IMAGE_BUILD_MAX_OUTSTANDING") or ""
    try:
        return max(1, int(value)) if value else DEFAULT_MAX_OUTSTANDING_BUILDS
    except ValueError:
        logger.warning(f"IMAGE_BUILD_MAX_OUTSTANDING={value!r} is not a number, using {DEFAULT_MAX_OUTSTANDING_BUILDS}")
        return DEFAULT_MAX_OUTSTANDING_BUILDS


def is_prebuild_scope(scope: str) -> bool:
    return scope.startswith(PREBUILD_SCOPE_PREFIX)


def prebuild_scope_prefix(tournament_type: TournamentType) -> str:
    return f"{PREBUILD_SCOPE_PREFIX}{tournament_type.value}-"


def source_key(repo: str, commit: str | None) -> str:
    return hashlib.sha256(f"{repo}\n{commit or ''}".encode()).hexdigest()[:16]


def snapshot_branch(scope: str, source: str) -> str:
    return f"{SNAPSHOT_BRANCH_PREFIX}{scope}/{source}"


def image_tag(image: TournamentImage) -> str:
    return f"{image.scope}-{image.source}-{image.variant.value}"


def variant_for_task(task_type: TaskType, model_type: ImageModelType | None = None) -> TrainerImageVariant | None:
    """The Dockerfile family a training job runs: FLUX image jobs the image one, other image jobs the toolkit one."""
    if task_type == TaskType.IMAGETASK:
        return TrainerImageVariant.IMAGE if model_type == ImageModelType.FLUX else TrainerImageVariant.IMAGE_TOOLKIT
    if task_type == TaskType.ENVIRONMENTTASK:
        return None
    return TrainerImageVariant.TEXT


def wanted_image(
    scope: str, repo: str, commit: str | None, github_token: str | None, hotkey: str | None, variant: TrainerImageVariant
) -> TournamentImage:
    return TournamentImage(
        scope=scope,
        source=source_key(repo, commit),
        variant=variant,
        repo=repo,
        commit_hash=commit,
        github_token=github_token,
        hotkey=hotkey,
    )


# ---------------------------------------------------------------------------------------------------------------- snapshot


class SnapshotError(RuntimeError):
    pass


class SourceFetchError(SnapshotError):
    """The submission's repository or commit could not be read (their repository or GitHub: cannot tell which)."""


def _git_env() -> dict[str, str]:
    """The few host variables git needs, with https as the only allowed remote protocol.

    The empty config is a normal file. Git rewrites its global config by replacing the file, so this must not be a device node.
    """
    empty = os.path.join(tempfile.gettempdir(), "god-empty-gitconfig")
    if not os.path.exists(empty):
        with open(empty, "a"):
            pass
    kept = {key: os.environ[key] for key in ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR") if key in os.environ}
    kept.update(GIT_TERMINAL_PROMPT="0", GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=empty)
    return git_subprocess_env(kept)


def _check_snapshot_branch(branch: str) -> None:
    if not _SNAPSHOT_BRANCH_PATTERN.fullmatch(branch) or ".." in branch or "@{" in branch:
        raise SnapshotError(f"refusing snapshot branch {branch!r}")


def _git(args: list[str], cwd: str, *secrets: str | None) -> str:
    proc = subprocess.run(
        ["git", "-c", "credential.helper=", *args],
        cwd=cwd,
        env=_git_env(),
        capture_output=True,
        text=True,
        timeout=GIT_TIMEOUT_SECONDS,
    )
    if proc.returncode != 0:
        raise SnapshotError(sanitize_git_text(f"git {args[0]} failed: {proc.stderr.strip()[-500:]}", *secrets))
    return proc.stdout


def snapshot_submission(
    repo: str,
    commit: str | None,
    github_token: str | None,
    branch: str,
    settings: ImageBuildSettings,
    excluded: tuple[str, ...] = (),
) -> dict[TrainerImageVariant, str | None]:
    """Copy the tree at `commit` (the default branch when None) to `branch` of the snapshot repo, as a single commit
    without history, without SNAPSHOT_EXCLUDED_PATHS and `excluded`. Returns the first Dockerfile found for each variant
    (None: the repository has none)."""
    try:
        repo = validate_github_repo_url(repo)
        if commit is not None:
            commit = validate_commit_hash(commit)
    except ValueError as e:
        raise SourceFetchError(str(e)) from e
    _check_snapshot_branch(branch)
    with tempfile.TemporaryDirectory(prefix="god-snapshot-") as work:
        secrets = (github_token, settings.snapshot_token)
        _git(["init", "-q"], work)
        try:
            _git(
                ["fetch", "-q", "--depth", "1", "--", build_authenticated_git_url(repo, github_token), commit or "HEAD"],
                work,
                *secrets,
            )
        except (SnapshotError, subprocess.TimeoutExpired) as e:
            raise SourceFetchError(sanitize_git_text(str(e), *secrets)) from e
        # Drop any CI config (Woodpecker, GitHub Actions): the snapshot repo runs only our recipe, never one from a
        # submission.
        _git(["read-tree", "FETCH_HEAD"], work)
        _git(["rm", "-r", "-q", "--cached", "--ignore-unmatch", "--", *SNAPSHOT_EXCLUDED_PATHS, *excluded], work)
        tree = _git(["write-tree"], work).strip()
        files = set(_git(["ls-tree", "-r", "--name-only", tree], work).splitlines())
        identity = ["-c", "user.name=god-validator", "-c", "user.email=validator@localhost"]
        snapshot = _git([*identity, "commit-tree", tree, "-m", f"snapshot of {repo} at {commit or 'HEAD'}"], work).strip()
        target = build_authenticated_git_url(settings.snapshot_repo, settings.snapshot_token)
        _git(["push", "-q", "--force", target, f"{snapshot}:refs/heads/{branch}"], work, *secrets)
    return {variant: next((p for p in paths if p in files), None) for variant, paths in DOCKERFILE_PATHS.items()}


def delete_snapshot_branch(branch: str, settings: ImageBuildSettings) -> None:
    _check_snapshot_branch(branch)
    with tempfile.TemporaryDirectory(prefix="god-snapshot-") as work:
        _git(["init", "-q"], work)  # git push needs a repository, even to only delete a remote branch
        target = build_authenticated_git_url(settings.snapshot_repo, settings.snapshot_token)
        _git(["push", "-q", target, f":refs/heads/{branch}"], work, settings.snapshot_token)


# --------------------------------------------------------------------------------------------------------- build service


class BuildServiceError(RuntimeError):
    pass


async def start_build(settings: ImageBuildSettings, branch: str, dockerfile: str, tag: str) -> int:
    """Start the Woodpecker build of one image; returns its pipeline number."""
    variables = {
        "SNAPSHOT": branch,
        "DOCKERFILE": dockerfile,
        "IMAGE": f"{REGISTRY_REPOSITORY}:{tag}",
        "REGISTRY": settings.registry,
        "SNAPSHOT_REPO": settings.snapshot_repo,
    }
    async with httpx.AsyncClient(timeout=HTTP_TIMEOUT_SECONDS) as client:
        response = await client.post(
            f"{settings.woodpecker_url}/api/repos/{settings.woodpecker_repo_id}/pipelines",
            headers={"Authorization": f"Bearer {settings.woodpecker_token}"},
            json={"branch": "main", "variables": variables},
        )
    if response.status_code >= 300:
        raise BuildServiceError(f"Woodpecker refused the build ({response.status_code}): {response.text[:300]}")
    return int(response.json()["number"])


async def cancel_build(settings: ImageBuildSettings, build_number: int) -> None:
    """Cancel a pending or running Woodpecker pipeline (POST /api/repos/{id}/pipelines/{number}/cancel)."""
    async with httpx.AsyncClient(timeout=HTTP_TIMEOUT_SECONDS) as client:
        response = await client.post(
            f"{settings.woodpecker_url}/api/repos/{settings.woodpecker_repo_id}/pipelines/{build_number}/cancel",
            headers={"Authorization": f"Bearer {settings.woodpecker_token}"},
        )
    if response.status_code >= 300:
        raise BuildServiceError(f"Woodpecker refused the cancel ({response.status_code}): {response.text[:300]}")


@dataclass(frozen=True)
class BuildStep:
    """One step of a Woodpecker pipeline. `id` (not `pid`) addresses its log."""

    id: int
    name: str
    state: str
    exit_code: int | None = None
    error: str = ""
    started: int | None = None
    finished: int | None = None


@dataclass(frozen=True)
class BuildState:
    """A Woodpecker pipeline (times in unix seconds; 0 or None: not yet). `errors`: the pipeline's and its workflows'
    errors, warnings left out. `steps`: every workflow's steps, in order."""

    status: str
    created: int | None = None
    started: int | None = None
    finished: int | None = None
    errors: tuple[str, ...] = ()
    steps: tuple[BuildStep, ...] = ()

    def failing_step(self) -> BuildStep | None:
        """The first step that failed (a skipped step did not), else the last step."""
        failed = WOODPECKER_FAILED - {"skipped"}
        return next((step for step in self.steps if step.state in failed), self.steps[-1] if self.steps else None)


def _parse_build_state(body: dict) -> BuildState:
    errors = [
        str(error.get("message", "")) if isinstance(error, dict) else str(error)
        for error in body.get("errors") or []
        if not (isinstance(error, dict) and error.get("is_warning"))
    ]
    steps = []
    for workflow in body.get("workflows") or []:
        if workflow.get("error"):
            errors.append(str(workflow["error"]))
        for child in workflow.get("children") or []:
            steps.append(
                BuildStep(
                    id=int(child.get("id", 0)),
                    name=str(child.get("name", "")),
                    state=str(child.get("state", "")),
                    exit_code=child.get("exit_code"),
                    error=str(child.get("error") or ""),
                    started=child.get("started") or None,
                    finished=child.get("finished") or None,
                )
            )
    return BuildState(
        status=str(body.get("status", "")),
        created=body.get("created"),
        started=body.get("started") or None,
        finished=body.get("finished") or None,
        errors=tuple(error for error in errors if error),
        steps=tuple(steps),
    )


async def build_state(settings: ImageBuildSettings, build_number: int) -> BuildState:
    """A Woodpecker pipeline; status 'missing' when Woodpecker no longer knows it."""
    async with httpx.AsyncClient(timeout=HTTP_TIMEOUT_SECONDS) as client:
        response = await client.get(
            f"{settings.woodpecker_url}/api/repos/{settings.woodpecker_repo_id}/pipelines/{build_number}",
            headers={"Authorization": f"Bearer {settings.woodpecker_token}"},
        )
    if response.status_code == 404:
        return BuildState(status=MISSING_STATUS)
    if response.status_code >= 300:
        raise BuildServiceError(f"Woodpecker status lookup failed ({response.status_code})")
    return _parse_build_state(response.json())


async def step_log_tail(settings: ImageBuildSettings, build_number: int, step_id: int) -> list[str]:
    """The last LOG_CLASSIFY_LINES output lines of a step; [] when the log cannot be read."""
    try:
        async with httpx.AsyncClient(timeout=LOG_TIMEOUT_SECONDS) as client:
            response = await client.get(
                f"{settings.woodpecker_url}/api/repos/{settings.woodpecker_repo_id}/logs/{build_number}/{step_id}",
                headers={"Authorization": f"Bearer {settings.woodpecker_token}"},
            )
        response.raise_for_status()
        lines = []
        for entry in response.json():
            if entry.get("type", 0) not in LOG_OUTPUT_TYPES:
                continue
            text = base64.b64decode(entry.get("data") or "").decode("utf-8", errors="replace")
            lines.extend(_CONTROL_CHARACTERS.sub("", line) for line in text.rstrip("\n").split("\n"))
        return lines[-LOG_CLASSIFY_LINES:]
    except Exception as e:
        logger.warning(f"Could not read the log of build #{build_number} step {step_id}: {type(e).__name__}: {e}")
        return []


async def image_digest(settings: ImageBuildSettings, tag: str) -> str:
    """The digest the registry serves for `tag` (what the build pushed)."""
    async with httpx.AsyncClient(timeout=HTTP_TIMEOUT_SECONDS) as client:
        response = await client.head(
            f"https://{settings.registry}/v2/{REGISTRY_REPOSITORY}/manifests/{tag}",
            headers={"Accept": MANIFEST_ACCEPT},
            auth=(settings.registry_username, settings.registry_password),
        )
    digest = response.headers.get("Docker-Content-Digest")
    if response.status_code != 200 or not digest:
        raise BuildServiceError(f"Registry has no manifest for {tag} ({response.status_code})")
    return digest


def image_ref(settings: ImageBuildSettings, digest: str) -> str:
    return f"{settings.registry}/{REGISTRY_REPOSITORY}@{digest}"


# ---------------------------------------------------------------------------------------------------------- failures


def _last_attempt(lines: list[str]) -> list[str]:
    """The lines of the last buildx attempt, when the recipe's "attempt N failed" lines allow the split; else all."""
    segments: list[list[str]] = [[]]
    for line in lines:
        segments[-1].append(line)
        if _ATTEMPT_FAILED.match(line.strip()):
            segments.append([])
    return next((segment for segment in reversed(segments) if any(line.strip() for line in segment)), [])


def _clone_failed(lines: list[str]) -> bool:
    """A git error before the first buildx line: the step could not clone the snapshot."""
    for line in lines:
        if _BUILDX_LINE.match(line):
            return False
        if "fatal:" in line:
            return True
    return False


def classify_build_failure(
    status: str, step: BuildStep | None, log_lines: list[str], errors: tuple[str, ...] = ()
) -> tuple[ImageFailureClass, str]:
    """(class, reason) of a failed build, from its pipeline status, failing step and log. First match wins: our side
    from the pipeline, our side from the log, the submission from the log, else unknown."""
    if status in INFRA_STATUSES:
        return ImageFailureClass.INFRA, f"pipeline {status}"
    if errors:
        return ImageFailureClass.INFRA, f"pipeline error: {errors[0][:200]}"
    if step is None or not step.started:
        return ImageFailureClass.INFRA, "no step started"
    if step.exit_code == MISSING_VARIABLE_EXIT_CODE:
        return ImageFailureClass.INFRA, "missing a build variable"
    if _clone_failed(log_lines):
        return ImageFailureClass.INFRA, "snapshot clone failed"
    text = "\n".join(_last_attempt(log_lines)).lower()
    for pattern in INFRA_LOG_PATTERNS:
        if pattern in text:
            return ImageFailureClass.INFRA, f'matched "{pattern}"'
    for regex in INFRA_LOG_REGEXES:
        match = regex.search(text)
        if match:
            return ImageFailureClass.INFRA, f'matched "{match.group(0)}"'
    for regex in UNKNOWN_LOG_REGEXES:
        match = regex.search(text)
        if match:
            return ImageFailureClass.UNKNOWN, f'matched "{match.group(0)}"'
    for regex in CODE_LOG_REGEXES:
        match = regex.search(text)
        if match:
            return ImageFailureClass.CODE, f'matched "{regex.pattern}"'
    for pattern in CODE_LOG_PATTERNS:
        if pattern in text:
            return ImageFailureClass.CODE, f'matched "{pattern}"'
    if not log_lines:
        return ImageFailureClass.UNKNOWN, "no log"
    return ImageFailureClass.UNKNOWN, "no known signature in the log"


@dataclass(frozen=True)
class BuildFailure:
    failure_class: ImageFailureClass
    summary: str  # "build #N ended: <status> (step <name>, exit <code>); <reason>", without the class
    build_number: int | None
    tail: str

    def error(self, failure_class: ImageFailureClass | None = None, note: str = "", tail: bool = True) -> str:
        """The row's error: '[class] summary; note', then the log tail (unless `tail` is False)."""
        text = f"[{(failure_class or self.failure_class).value}] {self.summary}{f'; {note}' if note else ''}"
        if tail and self.tail:
            text += f"\n--- last lines of build #{self.build_number} ---\n{self.tail}"
        return _CONTROL_CHARACTERS.sub("", text)


async def describe_failure(
    settings: ImageBuildSettings, build_number: int | None, state: BuildState, status: str
) -> BuildFailure:
    """Classify a failed (or timed out: status DEADLINE_STATUS) build and keep the tail of its failing step's log."""
    step = state.failing_step()
    lines = await step_log_tail(settings, build_number, step.id) if step is not None and step.id else []
    failure_class, reason = classify_build_failure(status, step, lines, state.errors)
    if status == DEADLINE_STATUS:
        ended = f"still {state.status} after the deadline"
    elif status == NO_MANIFEST_STATUS:
        ended = "succeeded, but the registry has no manifest for its tag"
    else:
        ended = f"ended: {status}"
    step_text = f" (step {step.name}, exit {step.exit_code})" if step is not None and step.started else ""
    # Line by line: sanitize_git_text joins a text that holds a URL with credentials into one line.
    secrets = (settings.snapshot_token, settings.woodpecker_token)
    tail = "\n".join(sanitize_git_text(line, *secrets) for line in lines[-ERROR_TAIL_LINES:])[-ERROR_TAIL_CHARS:]
    return BuildFailure(
        failure_class=failure_class,
        summary=f"build #{build_number} {ended}{step_text}; {reason}",
        build_number=build_number,
        tail=tail,
    )


# ----------------------------------------------------------------------------------------------------------------- cycle


class Placement(str, Enum):
    EXISTS = "exists"  # this scope has a row already
    REUSED = "reused"  # a ready row was added from a donor's image
    WAIT = "wait"  # a donor is still pending or on its first build: nothing added, ask again later
    QUEUED = "queued"  # a pending row was added, to be built for this scope


async def place_image(wanted: TournamentImage, config: Config, prebuild_prefix: str | None = None) -> Placement:
    """Give `wanted` a row in its scope: reuse a donor's ready image, wait for a donor still on its first build, otherwise
    queue a build (also when the donor is being rebuilt after a failure, which can take several BUILD_DEADLINE_SECONDS).

    prebuild_prefix: when set and a build is queued, log if this hotkey's prebuild (a scope with that prefix) had other
    code, so its prebuilt image went unused."""
    if await images_sql.get_image(wanted.scope, wanted.source, wanted.variant, config.psql_db) is not None:
        return Placement.EXISTS
    if wanted.commit_hash is not None:
        donor = await images_sql.get_reusable_image(wanted.source, wanted.variant, REUSE_MAX_AGE_HOURS, config.psql_db)
        # Never across scopes that snapshot different paths: a Cascade job must not get a text image with the raw
        # answers/ inside, and a text job must not get a Cascade image without them.
        if donor is not None and donor.scope != wanted.scope and not await _same_snapshot_paths(wanted, donor, config):
            logger.info(f"Image {image_tag(wanted)} not reusing scope {donor.scope}: it snapshots other paths")
            donor = None
        if donor is not None and donor.scope != wanted.scope:
            if donor.status == TournamentImageStatus.READY:
                if await images_sql.add_reused_image(wanted, donor, config.psql_db):
                    logger.info(f"Image {image_tag(wanted)} reuses the image built for scope {donor.scope}")
                return Placement.REUSED
            if donor.rebuild_attempts == 0:
                return Placement.WAIT
            # A donor already being rebuilt after a failure can take hours more: build for this scope instead.
            logger.info(f"Image {image_tag(wanted)} not waiting on scope {donor.scope}: its build is being rebuilt")
    await images_sql.add_pending_images([wanted], config.psql_db)
    if prebuild_prefix and wanted.hotkey:
        await _log_unused_prebuild(wanted, prebuild_prefix, config)
    return Placement.QUEUED


async def _log_unused_prebuild(wanted: TournamentImage, prebuild_prefix: str, config: Config) -> None:
    prebuilt = await images_sql.get_latest_hotkey_image(
        wanted.hotkey, prebuild_prefix, wanted.variant, REUSE_MAX_AGE_HOURS, config.psql_db
    )
    if prebuilt is not None and prebuilt.source != wanted.source:
        logger.info(f"Prebuilt image not used for {wanted.hotkey}: commit changed {prebuilt.commit_hash}->{wanted.commit_hash}")


async def add_tournament_images(
    tournament_id: str, tournament_type: TournamentType, config: Config
) -> set[tuple[str, TrainerImageVariant]]:
    """Give every participant's images a row when the tournament is active (existing rows are kept): reused from a
    donor, or queued. A participant whose donor is still pending or on its first build gets its row in a later cycle. Returns the
    (source, variant) pairs waiting on a donor."""
    awaited: set[tuple[str, TrainerImageVariant]] = set()
    variants = TOURNAMENT_VARIANTS.get(tournament_type, ())
    if not variants:
        return awaited
    prefix = prebuild_scope_prefix(tournament_type)
    for participant in await tournament_sql.get_tournament_participants(tournament_id, config.psql_db):
        repo = await tournament_sql.get_tournament_training_repo_and_commit(participant.hotkey, tournament_id, config.psql_db)
        if not repo.training_repo:
            continue
        for variant in variants:
            wanted = wanted_image(
                tournament_id, repo.training_repo, repo.training_commit_hash, repo.github_token, participant.hotkey, variant
            )
            if await place_image(wanted, config, prebuild_prefix=prefix) == Placement.WAIT:
                awaited.add((wanted.source, variant))
    return awaited


async def _scope_excluded_paths(scope: str, config: Config) -> tuple[str, ...]:
    """The paths left out of a snapshot beyond SNAPSHOT_EXCLUDED_PATHS: a Cascade tournament's raw answers files."""
    if scope == UNTRACKED_SCOPE:
        return ()
    tournament = await tournament_sql.get_tournament(scope, config.psql_db)
    if tournament is not None and tournament.tournament_type == TournamentType.CASCADE:
        return CASCADE_SNAPSHOT_EXCLUDED_PATHS
    return ()


async def _same_snapshot_paths(wanted: TournamentImage, donor: TournamentImage, config: Config) -> bool:
    return await _scope_excluded_paths(wanted.scope, config) == await _scope_excluded_paths(donor.scope, config)


async def _start_source(rows: list[TournamentImage], settings: ImageBuildSettings, config: Config) -> None:
    """Snapshot one source and start the build of each of its pending variants."""
    first = rows[0]
    branch = snapshot_branch(first.scope, first.source)
    try:
        excluded = await _scope_excluded_paths(first.scope, config)
        dockerfiles = await asyncio.to_thread(
            snapshot_submission, first.repo, first.commit_hash, first.github_token, branch, settings, excluded
        )
    except Exception as e:
        # The submission's repository or GitHub (cannot tell which): unknown. Anything else, e.g. the push to our
        # snapshot repo: our side.
        failure_class = ImageFailureClass.UNKNOWN if isinstance(e, SourceFetchError) else ImageFailureClass.INFRA
        error = f"[{failure_class.value}] snapshot failed: {type(e).__name__}: {e}"
        logger.warning(f"Image build for {first.repo} ({branch}): {error}")
        for row in rows:
            await images_sql.record_start_failure(row, error, MAX_START_ATTEMPTS, failure_class, config.psql_db)
        return

    for row in rows:
        dockerfile = dockerfiles[row.variant]
        if dockerfile is None:
            paths = ", ".join(DOCKERFILE_PATHS[row.variant])
            error = f"[{ImageFailureClass.CODE.value}] no Dockerfile at any of {paths}"
            await images_sql.mark_image_failed(row, error, ImageFailureClass.CODE, config.psql_db)
            logger.warning(f"Image build failed [code]: {image_tag(row)}: no Dockerfile at any of {paths}")
            continue
        try:
            number = await start_build(settings, branch, dockerfile, image_tag(row))
        except Exception as e:
            error = f"[{ImageFailureClass.INFRA.value}] build did not start: {type(e).__name__}: {e}"
            logger.warning(f"Image build for {branch} ({row.variant.value}) did not start: {type(e).__name__}: {e}")
            await images_sql.record_start_failure(row, error, MAX_START_ATTEMPTS, ImageFailureClass.INFRA, config.psql_db)
            continue
        await images_sql.mark_image_building(row, number, dockerfile, config.psql_db)
        logger.info(f"Image build #{number} started for {first.repo} ({branch}, {row.variant.value}, {dockerfile})")
    await _drop_snapshot_if_done(first, settings, config)


def build_priority(rows: list[TournamentImage], awaited: frozenset[tuple[str, TrainerImageVariant]] = frozenset()) -> int:
    """Start order of a source's pending rows (lower first): the boss, tournament before prebuild scope, then the other
    tournament (and untracked) rows, then the other prebuild rows. A prebuild row in `awaited` (source, variant: a
    tournament row is waiting on it, place_image returned WAIT) counts as a tournament row."""
    boss = any(row.hotkey == EMISSION_BURN_HOTKEY for row in rows)
    prebuild = is_prebuild_scope(rows[0].scope) and not any((row.source, row.variant) in awaited for row in rows)
    return (0 if boss else 2) + (1 if prebuild else 0)


async def start_pending_builds(
    settings: ImageBuildSettings, config: Config, awaited: frozenset[tuple[str, TrainerImageVariant]] = frozenset()
) -> None:
    """Start pending sources in build_priority order (oldest first within it) while fewer than max_outstanding_builds()
    images are building. awaited: the (source, variant) pairs active tournaments' rows wait on."""
    building = len(await images_sql.get_images_with_status(TournamentImageStatus.BUILDING, config.psql_db))
    free = max_outstanding_builds() - building
    if free <= 0:
        return
    pending = await images_sql.get_images_with_status(TournamentImageStatus.PENDING, config.psql_db)  # oldest first
    by_source: dict[tuple[str, str], list[TournamentImage]] = {}
    for row in pending:
        by_source.setdefault((row.scope, row.source), []).append(row)
    chosen = []
    # stable: oldest first within a priority
    for rows in sorted(by_source.values(), key=lambda rows: build_priority(rows, awaited)):
        if free <= 0:
            break
        chosen.append(rows)
        free -= len(rows)
    semaphore = asyncio.Semaphore(START_CONCURRENCY)

    async def start(rows: list[TournamentImage]) -> None:
        async with semaphore:
            await _start_source(rows, settings, config)

    await asyncio.gather(*(start(rows) for rows in chosen))


async def _drop_snapshot_if_done(image: TournamentImage, settings: ImageBuildSettings, config: Config) -> None:
    """Delete the snapshot branch once no variant of it is pending or building (a rebuild runs while the row is building;
    a row deleted to retry takes a new snapshot)."""
    if await images_sql.count_unfinished(image.scope, image.source, config.psql_db):
        return
    try:
        await asyncio.to_thread(delete_snapshot_branch, snapshot_branch(image.scope, image.source), settings)
    except Exception as e:
        logger.warning(f"Could not delete snapshot branch {snapshot_branch(image.scope, image.source)}: {e}")


def _seconds_since_update(row: TournamentImage) -> float:
    if row.updated_at is None:
        return 0.0
    updated_at = row.updated_at if row.updated_at.tzinfo else row.updated_at.replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - updated_at).total_seconds()


# The failure of each (scope, source, variant, build number) being handled, so a rebuild that does not start is tried again
# without reading the log again. Dropped once the row has moved on.
_failures: dict[tuple[str, str, str, int | None], BuildFailure] = {}


def _failure_key(row: TournamentImage) -> tuple[str, str, str, int | None]:
    return (row.scope, row.source, row.variant.value, row.build_number)


async def _failure_of(
    row: TournamentImage, state: BuildState, status: str, settings: ImageBuildSettings, label: str
) -> BuildFailure:
    """The row's failure, read once per build. A pipeline past the deadline is cancelled first, so it does not run (or
    push the same tag) beside its rebuild; when the cancel fails the rebuild goes ahead anyway."""
    key = _failure_key(row)
    if key not in _failures:
        if status == DEADLINE_STATUS:
            try:
                await cancel_build(settings, row.build_number)
                logger.info(f"Cancelled {label}: still {state.status} after the deadline")
            except Exception as e:
                logger.warning(f"Could not cancel {label} past the deadline, going on: {type(e).__name__}: {e}")
        _failures[key] = await describe_failure(settings, row.build_number, state, status)
    return _failures[key]


async def _write_error(write: Callable[[str], Awaitable[bool]], error: str, summary: str, label: str) -> bool:
    """`write(error)`; when that raises, once more with `summary` (the error without the log tail), so a log the
    database will not take cannot leave the row stuck."""
    try:
        return await write(error)
    except Exception as e:
        logger.warning(f"Could not store the failure of {label} with its log tail, storing the summary: {type(e).__name__}: {e}")
    return await write(summary)


async def _handle_failed_build(
    row: TournamentImage, state: BuildState, status: str, settings: ImageBuildSettings, config: Config
) -> None:
    """Rebuild a failed build from the same snapshot (infra or unknown, within MAX_REBUILDS), else fail the row.

    The rebuild is counted before it is started (claim_rebuild), so a write that fails afterwards can never start more
    than MAX_REBUILDS pipelines. Every write is guarded on the row still building on the build read here."""
    label = f"{image_tag(row)} build #{row.build_number}"
    failure = await _failure_of(row, state, status, settings, label)
    failure_class = failure.failure_class
    note = f"rebuilt {row.rebuild_attempts} times" if row.rebuild_attempts else ""
    if failure_class != ImageFailureClass.CODE and row.rebuild_attempts < MAX_REBUILDS:
        if row.dockerfile is None:
            note = "no Dockerfile stored, not rebuilt"
        else:
            claimed = await _write_error(
                lambda error: images_sql.claim_rebuild(row, error, config.psql_db),
                failure.error(),
                failure.error(tail=False),
                label,
            )
            if not claimed:
                logger.info(f"{label} changed while its failure was handled, left for the next cycle")
                _failures.pop(_failure_key(row), None)
                return
            try:
                number = await start_build(settings, snapshot_branch(row.scope, row.source), row.dockerfile, image_tag(row))
            except Exception as e:
                await images_sql.release_rebuild(row, config.psql_db)
                if _seconds_since_update(row) <= BUILD_DEADLINE_SECONDS:
                    logger.warning(f"Image rebuild of {label} did not start, tried again next cycle: {type(e).__name__}: {e}")
                    return
                failure_class = ImageFailureClass.INFRA
                note = "; ".join(filter(None, [note, f"rebuild did not start: {type(e).__name__}: {e}"]))
            else:
                _failures.pop(_failure_key(row), None)
                await images_sql.record_rebuild(row, number, config.psql_db)
                logger.warning(
                    f"Image rebuild {row.rebuild_attempts + 1}/{MAX_REBUILDS} started: {label} -> #{number}: "
                    f"[{failure_class.value}] {failure.summary}"
                )
                return
    stored = await _write_error(
        lambda error: images_sql.mark_image_failed(row, error, failure_class, config.psql_db),
        failure.error(failure_class, note),
        failure.error(failure_class, note, tail=False),
        label,
    )
    _failures.pop(_failure_key(row), None)
    if not stored:
        logger.info(f"{label} changed while its failure was handled, left as it is")
        return
    logger.warning(f"Image build failed [{failure_class.value}]: {label}: {failure.summary}{f'; {note}' if note else ''}")
    await _drop_snapshot_if_done(row, settings, config)


async def _handle_successful_build(
    row: TournamentImage, state: BuildState, settings: ImageBuildSettings, config: Config, past_deadline: bool = False
) -> None:
    """Record the digest the build pushed. A tag the registry still does not serve MANIFEST_GRACE_SECONDS after the build
    finished, or once the row is past its deadline (`past_deadline`), is handled as an infra failure (rebuilt)."""
    label = f"{image_tag(row)} build #{row.build_number}"
    try:
        digest = await image_digest(settings, image_tag(row))
    except Exception:
        if past_deadline or (state.finished and time.time() - state.finished > MANIFEST_GRACE_SECONDS):
            await _handle_failed_build(row, state, NO_MANIFEST_STATUS, settings, config)
            return
        raise
    if not await images_sql.mark_image_ready(row, image_ref(settings, digest), config.psql_db):
        logger.info(f"{label} changed before its digest was recorded, left as it is")
        return
    logger.info(f"Image ready: {label}: {digest}")
    await _drop_snapshot_if_done(row, settings, config)


async def refresh_building_images(settings: ImageBuildSettings, config: Config) -> None:
    """Record each building row's outcome. A row building for more than BUILD_DEADLINE_SECONDS (by updated_at, set when
    its pipeline started, or by the pipeline's created time) that is not ready by now is handled as a failed build
    (DEADLINE_STATUS: rebuilt or failed), even when its state cannot be looked up."""
    stale = {
        (row.scope, row.source, row.variant)
        for row in await images_sql.get_stale_building_images(BUILD_DEADLINE_SECONDS, config.psql_db)
    }
    for row in await images_sql.get_images_with_status(TournamentImageStatus.BUILDING, config.psql_db):
        label = f"{image_tag(row)} build #{row.build_number}"
        state: BuildState | None = None
        try:
            state = await build_state(settings, row.build_number)
        except Exception as e:
            logger.warning(f"Could not refresh {label}: {type(e).__name__}: {e}")
        try:
            past_deadline = (row.scope, row.source, row.variant) in stale or bool(
                state is not None and state.created and time.time() - state.created > BUILD_DEADLINE_SECONDS
            )
            if state is not None and state.status == WOODPECKER_DONE:
                await _handle_successful_build(row, state, settings, config, past_deadline)
            elif state is not None and (state.status in WOODPECKER_FAILED or state.status == MISSING_STATUS):
                await _handle_failed_build(row, state, state.status, settings, config)
            elif past_deadline:
                await _handle_failed_build(row, state or BuildState(status="unknown"), DEADLINE_STATUS, settings, config)
        except Exception as e:
            logger.warning(f"Could not settle {label}: {type(e).__name__}: {e}")


async def run_image_builds_cycle(settings: ImageBuildSettings, config: Config) -> None:
    awaited: set[tuple[str, TrainerImageVariant]] = set()
    for tournament in await tournament_sql.get_tournaments_with_status(TournamentStatus.ACTIVE, config.psql_db):
        awaited |= await add_tournament_images(tournament.tournament_id, tournament.tournament_type, config)
    await start_pending_builds(settings, config, frozenset(awaited))
    await refresh_building_images(settings, config)


async def process_tournament_image_builds(config: Config) -> None:
    while True:
        settings = load_image_build_settings()
        if settings is None:
            logger.error("Image builds are not configured (IMAGE_BUILD_* settings): no images, so no training starts")
        else:
            try:
                await run_image_builds_cycle(settings, config)
            except Exception as e:
                logger.error(f"Error in the image build cycle: {e}", exc_info=True)
        await asyncio.sleep(CYCLE_INTERVAL_SECONDS)


# ------------------------------------------------------------------------------------------------------- scheduler gate


class ImageGate(str, Enum):
    READY = "ready"
    WAIT = "wait"
    HELD = "held"  # failed, but within the hold window: the row waits as for WAIT
    FAILED = "failed"


def failure_held(image: TournamentImage, hotkey: str) -> bool:
    """Whether a failed image holds its training row instead of failing it: any failure younger than
    IMAGE_FAILURE_HOLD_SECONDS. A row failed before classes existed is not held."""
    if image.failure_class is None or image.updated_at is None:
        return False
    return _seconds_since_update(image) < IMAGE_FAILURE_HOLD_SECONDS


async def image_for_training(
    tournament_id: str | None,
    hotkey: str,
    training_repo: str,
    training_commit_hash: str | None,
    github_token: str | None,
    task_type: TaskType,
    model_type: ImageModelType | None,
    config: Config,
) -> tuple[ImageGate, str | None]:
    """The image a training row runs: (READY, image_ref), (WAIT, None) while it is queued or building (reusing a donor's
    image or queueing a build if this scope has no row), (HELD, error) while a failure may still be retried
    (failure_held), or (FAILED, error)."""
    variant = variant_for_task(task_type, model_type)
    if variant is None:
        return ImageGate.FAILED, f"no trainer image for task type {task_type}"
    if load_image_build_settings() is None:
        return ImageGate.WAIT, None
    wanted = wanted_image(tournament_id or UNTRACKED_SCOPE, training_repo, training_commit_hash, github_token, hotkey, variant)
    image = await images_sql.get_image(wanted.scope, wanted.source, variant, config.psql_db)
    if image is None:
        if await place_image(wanted, config) not in (Placement.REUSED, Placement.EXISTS):
            return ImageGate.WAIT, None
        image = await images_sql.get_image(wanted.scope, wanted.source, variant, config.psql_db)
        if image is None:
            return ImageGate.WAIT, None
    if image.status == TournamentImageStatus.READY:
        return ImageGate.READY, image.image_ref
    if image.status == TournamentImageStatus.FAILED:
        return (ImageGate.HELD if failure_held(image, hotkey) else ImageGate.FAILED), image.error
    return ImageGate.WAIT, None

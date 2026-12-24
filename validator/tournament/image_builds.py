"""
Trainer images, built on the image build box before training. Trainers never build: every training job runs one of these.

An image is identified by (scope, source, variant): scope is the tournament id ('untracked' for a training row outside a
tournament, pre-<type>-<YYYYMMDD> for a prebuild), source the code (repo and commit) and variant the Dockerfile family.
When a tournament is active, its participants' images are queued at once. Any other training row (a benchmark, a hotkey
added later) queues its own image the first time the scheduler sees it. The same code is built once per scope, whoever
it is for.

Reuse: a scope that needs an image first looks for a donor, a row of the same source and variant in any other scope,
built from a pinned commit and created within REUSE_MAX_AGE_HOURS. A ready donor gives this scope a ready row at once
(same image_ref, reused_from_scope set); a pending or building one makes it wait (nothing is queued); with no donor, or a
failed one, the image is built for this scope. Code without a pinned commit (the default branch) is never reused.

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
itself. A row still building BUILD_DEADLINE_SECONDS after it went building is failed, even when its state cannot be
looked up, so it does not hold a build slot. A failed image fails the training rows that need it. The snapshot branch
is deleted once every variant of it is ready or failed.

Every IMAGE_BUILD_* setting but IMAGE_BUILD_MAX_OUTSTANDING is required. Without them no image is built and tournament
training rows wait.
"""

import asyncio
import hashlib
import os
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass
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
# A build still not finished after this long is failed (the recipe's own limit is 60 minutes per run).
BUILD_DEADLINE_SECONDS = 4 * 3600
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
WOODPECKER_FAILED = frozenset({"failure", "error", "killed", "declined", "skipped"})
MANIFEST_ACCEPT = ", ".join(
    [
        "application/vnd.oci.image.manifest.v1+json",
        "application/vnd.oci.image.index.v1+json",
        "application/vnd.docker.distribution.manifest.v2+json",
    ]
)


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
    repo: str, commit: str | None, github_token: str | None, branch: str, settings: ImageBuildSettings
) -> dict[TrainerImageVariant, str | None]:
    """Copy the tree at `commit` (the default branch when None) to `branch` of the snapshot repo, as a single commit
    without history. Returns the first Dockerfile found for each variant (None: the repository has none)."""
    try:
        repo = validate_github_repo_url(repo)
        if commit is not None:
            commit = validate_commit_hash(commit)
    except ValueError as e:
        raise SnapshotError(str(e)) from e
    _check_snapshot_branch(branch)
    with tempfile.TemporaryDirectory(prefix="god-snapshot-") as work:
        secrets = (github_token, settings.snapshot_token)
        _git(["init", "-q"], work)
        _git(
            ["fetch", "-q", "--depth", "1", "--", build_authenticated_git_url(repo, github_token), commit or "HEAD"],
            work,
            *secrets,
        )
        # Drop any CI config (Woodpecker, GitHub Actions): the snapshot repo runs only our recipe, never one from a
        # submission.
        _git(["read-tree", "FETCH_HEAD"], work)
        _git(["rm", "-r", "-q", "--cached", "--ignore-unmatch", "--", *SNAPSHOT_EXCLUDED_PATHS], work)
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


async def build_state(settings: ImageBuildSettings, build_number: int) -> tuple[str, int | None]:
    """(status, created unix time) of a Woodpecker pipeline; status 'missing' when Woodpecker no longer knows it."""
    async with httpx.AsyncClient(timeout=HTTP_TIMEOUT_SECONDS) as client:
        response = await client.get(
            f"{settings.woodpecker_url}/api/repos/{settings.woodpecker_repo_id}/pipelines/{build_number}",
            headers={"Authorization": f"Bearer {settings.woodpecker_token}"},
        )
    if response.status_code == 404:
        return "missing", None
    if response.status_code >= 300:
        raise BuildServiceError(f"Woodpecker status lookup failed ({response.status_code})")
    body = response.json()
    return str(body.get("status", "")), body.get("created")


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


# ----------------------------------------------------------------------------------------------------------------- cycle


class Placement(str, Enum):
    EXISTS = "exists"  # this scope has a row already
    REUSED = "reused"  # a ready row was added from a donor's image
    WAIT = "wait"  # a donor is still pending or building: nothing added, ask again later
    QUEUED = "queued"  # a pending row was added, to be built for this scope


async def place_image(wanted: TournamentImage, config: Config, prebuild_prefix: str | None = None) -> Placement:
    """Give `wanted` a row in its scope: reuse a donor's image when there is one, otherwise queue a build.

    prebuild_prefix: when set and a build is queued, log if this hotkey's prebuild (a scope with that prefix) had other
    code, so its prebuilt image went unused."""
    if await images_sql.get_image(wanted.scope, wanted.source, wanted.variant, config.psql_db) is not None:
        return Placement.EXISTS
    if wanted.commit_hash is not None:
        donor = await images_sql.get_reusable_image(wanted.source, wanted.variant, REUSE_MAX_AGE_HOURS, config.psql_db)
        if donor is not None and donor.scope != wanted.scope:
            if donor.status != TournamentImageStatus.READY:
                return Placement.WAIT
            if await images_sql.add_reused_image(wanted, donor, config.psql_db):
                logger.info(f"Image {image_tag(wanted)} reuses the image built for scope {donor.scope}")
            return Placement.REUSED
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
    donor, or queued. A participant whose donor is still pending or building gets its row in a later cycle. Returns the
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


async def _start_source(rows: list[TournamentImage], settings: ImageBuildSettings, config: Config) -> None:
    """Snapshot one source and start the build of each of its pending variants."""
    first = rows[0]
    branch = snapshot_branch(first.scope, first.source)
    try:
        dockerfiles = await asyncio.to_thread(
            snapshot_submission, first.repo, first.commit_hash, first.github_token, branch, settings
        )
    except Exception as e:
        error = f"snapshot failed: {e}"
        logger.warning(f"Image build for {first.repo} ({branch}): {error}")
        for row in rows:
            await images_sql.record_start_failure(row, error, MAX_START_ATTEMPTS, config.psql_db)
        return

    for row in rows:
        dockerfile = dockerfiles[row.variant]
        if dockerfile is None:
            paths = ", ".join(DOCKERFILE_PATHS[row.variant])
            await images_sql.mark_image_failed(row, f"no Dockerfile at any of {paths}", config.psql_db)
            continue
        try:
            number = await start_build(settings, branch, dockerfile, image_tag(row))
        except Exception as e:
            logger.warning(f"Image build for {branch} ({row.variant.value}) did not start: {e}")
            await images_sql.record_start_failure(row, f"build did not start: {e}", MAX_START_ATTEMPTS, config.psql_db)
            continue
        await images_sql.mark_image_building(row, number, config.psql_db)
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
    """Delete the snapshot branch once no variant of it is pending or building (a rebuild takes a new snapshot)."""
    if await images_sql.count_unfinished(image.scope, image.source, config.psql_db):
        return
    try:
        await asyncio.to_thread(delete_snapshot_branch, snapshot_branch(image.scope, image.source), settings)
    except Exception as e:
        logger.warning(f"Could not delete snapshot branch {snapshot_branch(image.scope, image.source)}: {e}")


async def refresh_building_images(settings: ImageBuildSettings, config: Config) -> None:
    """Record each building row's outcome. A row building for more than BUILD_DEADLINE_SECONDS (by updated_at, set when
    it went building) that is not ready by now is failed, even when its status cannot be looked up."""
    stale = {
        (row.scope, row.source, row.variant)
        for row in await images_sql.get_stale_building_images(BUILD_DEADLINE_SECONDS, config.psql_db)
    }
    for row in await images_sql.get_images_with_status(TournamentImageStatus.BUILDING, config.psql_db):
        label = f"{image_tag(row)} build #{row.build_number}"
        status, settled = "unknown", False
        try:
            status, created = await build_state(settings, row.build_number)
            if created and time.time() - created > BUILD_DEADLINE_SECONDS:
                stale.add((row.scope, row.source, row.variant))
            if status == WOODPECKER_DONE:
                digest = await image_digest(settings, image_tag(row))
                await images_sql.mark_image_ready(row, image_ref(settings, digest), config.psql_db)
                settled = True
                logger.info(f"Image ready: {label}: {digest}")
            elif status in WOODPECKER_FAILED or status == "missing":
                await images_sql.mark_image_failed(row, f"build #{row.build_number} ended: {status}", config.psql_db)
                settled = True
                logger.warning(f"Image build failed: {label}: {status}")
        except Exception as e:
            logger.warning(f"Could not refresh {label}: {e}")
        try:
            if not settled and (row.scope, row.source, row.variant) in stale:
                error = f"build #{row.build_number} not ready after the deadline (last status: {status})"
                await images_sql.mark_image_failed(row, error, config.psql_db)
                settled = True
                logger.warning(f"Image build timed out: {label}")
            if settled:
                await _drop_snapshot_if_done(row, settings, config)
        except Exception as e:
            logger.warning(f"Could not settle {label}: {e}")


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
    FAILED = "failed"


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
    image or queueing a build if this scope has no row), or (FAILED, error)."""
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
        return ImageGate.FAILED, image.error
    return ImageGate.WAIT, None

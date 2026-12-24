"""
Prebuild: trainer images built before a tournament starts, so its trainings start at once.

For each text and compression tournament not paused, the next designated start is worked out as the scheduler does
(tournament_manager.check_and_start_tournament): no tournament of the type pending or active, and the start after the
last one finished. Images are queued in the scope pre-<type>-<YYYYMMDD> (the start date, UTC):

- the boss (the base contestant) from PREBUILD_BOSS_LEAD_HOURS before the start, rechecked every
  PREBUILD_BOSS_RECHECK_SECONDS in case its repository moves on; not while its commit is unknown;
- the candidate miners (prebuild_candidate_hotkeys: the entrants of the last PREBUILD_LOOKBACK_TOURNAMENTS completed
  tournaments of the type), asked for their repository and commit once, from PREBUILD_MINER_LEAD_HOURS before the
  start. Only a valid GitHub repository URL with a 40-hex commit is taken, each source once, at most
  PREBUILD_MAX_SOURCES_PER_HOTKEY per hotkey and PREBUILD_MAX_SOURCES_PER_SCOPE per scope, counted from the rows already
  there, so a restart adds nothing twice.

At the end of each cycle inside the window, the images of the scope that are ready are sent to every trainer
(PREPULL_IMAGES_ENDPOINT), which pulls them in the background, so a training finds its image on the host. The trainer
ignores refs it has already pulled, so the whole list is sent again every cycle. A trainer without the endpoint (404 or
405) is warned about once per scope.

At the start, the tournament reuses these images (image_builds.place_image). A commit changed at enrolment is a new
source with no donor, so it is built in the tournament scope as usual. The images build behind every tournament row
(image_builds.build_priority), except one a tournament row is waiting on, which builds with the tournament rows.
"""

import asyncio
import time
from collections import Counter
from datetime import datetime
from datetime import timezone

import httpx

from core.git import COMMIT_HASH_PATTERN
from core.git import validate_github_repo_url
from core.logging import get_logger
from core.models.payload_models import PREBUILT_TRAINER_IMAGE_PATTERN
from core.models.payload_models import TRAINER_PREPULL_MAX_IMAGES
from core.models.payload_models import TrainerPrepullRequest
from core.models.payload_models import TrainerPrepullResponse
from core.models.payload_models import TrainerPrepullStatus
from core.models.tournament_models import TournamentType
from validator.app.config import Config
from validator.db.sql import tournament_images as images_sql
from validator.db.sql import tournaments as tournament_sql
from validator.db.sql.nodes import get_node_by_hotkey
from validator.infrastructure.service_constants import PREPULL_IMAGES_ENDPOINT
from validator.infrastructure.trainer_auth import trainer_auth_headers
from validator.scoring.constants import EMISSION_BURN_HOTKEY
from validator.tournament import constants as t_cst
from validator.tournament import tournament_manager as tm
from validator.tournament.image_builds import TOURNAMENT_VARIANTS
from validator.tournament.image_builds import load_image_build_settings
from validator.tournament.image_builds import place_image
from validator.tournament.image_builds import prebuild_scope_prefix
from validator.tournament.image_builds import source_key
from validator.tournament.image_builds import wanted_image
from validator.tournament.models import TournamentImageStatus
from validator.tournament.models import TournamentStatus
from validator.tournament.participants import get_base_contestant


logger = get_logger(__name__)

PREBUILD_TOURNAMENT_TYPES = (TournamentType.TEXT, TournamentType.QUANT)
PREBUILD_CYCLE_SECONDS = 300
PREBUILD_BOSS_LEAD_HOURS = 12
# The boss's repository is looked up again this often (a GitHub API call), so a later commit is prebuilt too.
PREBUILD_BOSS_RECHECK_SECONDS = 3600
# Miners are asked once, from this long before the start.
PREBUILD_MINER_LEAD_HOURS = 1
PREBUILD_MAX_SOURCES_PER_HOTKEY = 2
PREBUILD_MAX_SOURCES_PER_SCOPE = 25
# Candidate miners are the entrants of this many completed tournaments of the type, newest first.
PREBUILD_LOOKBACK_TOURNAMENTS = 4

# Per process: a restart repeats the miner fetch or a boss lookup, and the caps and the row key keep that from adding
# rows twice.
_miners_done: set[str] = set()
_boss_checked_at: dict[str, float] = {}
# (kind, trainer_ip, scope) already warned about: each kind of pre-pull trouble is warned about once per trainer per
# scope, and logged at debug after that.
_prepull_warned: set[tuple[str, str, str]] = set()


def prebuild_scope(tournament_type: TournamentType, start: datetime) -> str:
    return f"{prebuild_scope_prefix(tournament_type)}{start:%Y%m%d}"


async def prebuild_candidate_hotkeys(tournament_type: TournamentType, config: Config) -> tuple[list[str], list[str]]:
    """The miners whose code is prebuilt: the entrants of the last PREBUILD_LOOKBACK_TOURNAMENTS completed tournaments of
    the type (the boss aside), newest tournament first, each once. Returns (those tournaments' ids, hotkeys)."""
    tournament_ids = await tournament_sql.get_recent_completed_tournament_ids(
        config.psql_db, tournament_type, PREBUILD_LOOKBACK_TOURNAMENTS
    )
    hotkeys: dict[str, None] = {}
    for tournament_id in tournament_ids:
        for participant in await tournament_sql.get_tournament_participants(tournament_id, config.psql_db):
            if participant.hotkey != EMISSION_BURN_HOTKEY:
                hotkeys.setdefault(participant.hotkey)
    return tournament_ids, list(hotkeys)


async def next_tournament_start(tournament_type: TournamentType, now: datetime, config: Config) -> datetime | None:
    """The designated start of the next tournament of this type, or None when the scheduler would not open one there
    (the type is paused, or a tournament of it is pending or active)."""
    if tournament_type in t_cst.PAUSED_TOURNAMENT_TYPES:
        return None
    if await tournament_sql.get_active_tournament(config.psql_db, tournament_type):
        return None
    pending = await tournament_sql.get_tournaments_with_status(TournamentStatus.PENDING, config.psql_db)
    if any(t.tournament_type == tournament_type for t in pending):
        return None
    latest, created_at = await tournament_sql.get_latest_tournament_with_created_at(config.psql_db, tournament_type)
    reference = None
    if latest is not None:
        if latest.status in {TournamentStatus.ACTIVE, TournamentStatus.PENDING}:
            return None
        reference = await tm.get_tournament_completion_time(latest.tournament_id, config.psql_db) or created_at
    return tm._upcoming_designated_start(now, tournament_type, reference)


class _ScopeSources:
    """The sources a scope holds, overall and per hotkey, from its rows (the caps count these)."""

    def __init__(self, rows):
        self.all: set[str] = {row.source for row in rows}
        self.by_hotkey: dict[str, set[str]] = {}
        for row in rows:
            if row.hotkey:
                self.by_hotkey.setdefault(row.hotkey, set()).add(row.source)

    def refusal(self, hotkey: str, source: str) -> str | None:
        if source in self.all:
            return "already queued"
        if len(self.by_hotkey.get(hotkey, ())) >= PREBUILD_MAX_SOURCES_PER_HOTKEY:
            return f"hotkey has {PREBUILD_MAX_SOURCES_PER_HOTKEY} sources"
        if len(self.all) >= PREBUILD_MAX_SOURCES_PER_SCOPE:
            return f"scope has {PREBUILD_MAX_SOURCES_PER_SCOPE} sources"
        return None

    def add(self, hotkey: str, source: str) -> None:
        self.all.add(source)
        self.by_hotkey.setdefault(hotkey, set()).add(source)


async def _queue(
    scope: str,
    tournament_type: TournamentType,
    hotkey: str,
    repo: str,
    commit: str | None,
    github_token: str | None,
    sources: _ScopeSources,
    config: Config,
) -> bool:
    """Queue (or reuse) every variant of this code in the scope, within the caps. True when it was taken."""
    try:
        repo = validate_github_repo_url(repo)
    except ValueError:
        logger.info(f"Prebuild {scope}: skipping {hotkey}, the repository is not a valid GitHub URL")
        return False
    if not commit or not COMMIT_HASH_PATTERN.fullmatch(commit.lower()):
        logger.info(f"Prebuild {scope}: skipping {hotkey}, commit {commit!r} is not a 40-hex commit")
        return False
    source = source_key(repo, commit)
    refusal = sources.refusal(hotkey, source)
    if refusal:
        logger.info(f"Prebuild {scope}: skipping {hotkey} ({source}): {refusal}")
        return False
    for variant in TOURNAMENT_VARIANTS[tournament_type]:
        placement = await place_image(wanted_image(scope, repo, commit, github_token, hotkey, variant), config)
        logger.info(f"Prebuild {scope}: {hotkey} {repo}@{commit} ({variant.value}): {placement.value}")
    sources.add(hotkey, source)
    return True


async def prebuild_boss(scope: str, tournament_type: TournamentType, sources: _ScopeSources, config: Config) -> None:
    base = await get_base_contestant(config.psql_db, tournament_type, config)
    if base is None or not base.training_repo or not base.training_commit_hash:
        logger.warning(f"Prebuild {scope}: the boss's commit is not known yet, retrying next cycle")
        return
    _boss_checked_at[scope] = time.monotonic()
    await _queue(
        scope, tournament_type, EMISSION_BURN_HOTKEY, base.training_repo, base.training_commit_hash, None, sources, config
    )


async def prebuild_miners(scope: str, tournament_type: TournamentType, sources: _ScopeSources, config: Config) -> None:
    """Ask the candidate miners for their code and queue it."""
    origins, hotkeys = await prebuild_candidate_hotkeys(tournament_type, config)
    nodes = [node for node in [await get_node_by_hotkey(hotkey, config.psql_db) for hotkey in hotkeys] if node]
    batch_size = t_cst.TOURNAMENT_PARTICIPANT_PING_BATCH_SIZE
    for i in range(0, len(nodes), batch_size):
        batch = nodes[i : i + batch_size]
        responses = await asyncio.gather(
            *(tm._get_miner_training_repo(node, config, tournament_type) for node in batch), return_exceptions=True
        )
        for node, response in zip(batch, responses):
            if isinstance(response, Exception) or response is None:
                continue
            await _queue(
                scope,
                tournament_type,
                node.hotkey,
                response.github_repo,
                response.commit_hash,
                response.github_token,
                sources,
                config,
            )
    origin = ", ".join(origins) or "no tournament"
    logger.info(f"Prebuild {scope}: asked {len(nodes)} miners (from {origin}), scope holds {len(sources.all)} sources")


def _prepull_url(trainer_ip: str) -> str:
    host = trainer_ip if ":" in trainer_ip else f"{trainer_ip}:8001"
    return f"http://{host}{PREPULL_IMAGES_ENDPOINT}"


async def _prepull_post(url: str, payload: dict) -> httpx.Response:
    async with httpx.AsyncClient(timeout=t_cst.TRAINER_HTTP_TIMEOUT, headers=trainer_auth_headers()) as client:
        return await client.post(url, json=payload)


def _warn_once(kind: str, trainer_ip: str, scope: str, message: str) -> None:
    if (kind, trainer_ip, scope) in _prepull_warned:
        logger.debug(message)
        return
    _prepull_warned.add((kind, trainer_ip, scope))
    logger.warning(message)


async def send_prepull(trainer_ip: str, scope: str, refs: list[str]) -> None:
    """Ask one trainer to pull these images; logs and never raises."""
    try:
        for i in range(0, len(refs), TRAINER_PREPULL_MAX_IMAGES):
            request = TrainerPrepullRequest(image_refs=refs[i : i + TRAINER_PREPULL_MAX_IMAGES])
            response = await _prepull_post(_prepull_url(trainer_ip), request.model_dump())
            if response.status_code in (404, 405):
                _warn_once(
                    "unsupported",
                    trainer_ip,
                    scope,
                    f"Prebuild {scope}: trainer {trainer_ip} has no pre-pull endpoint (an older build)",
                )
                return
            response.raise_for_status()
            statuses = TrainerPrepullResponse.model_validate(response.json()).statuses
            counts = Counter(status.value for status in statuses.values())
            logger.info(f"Prebuild {scope}: pre-pull on trainer {trainer_ip}: {dict(counts)}")
            skipped = counts[TrainerPrepullStatus.SKIPPED_DISK.value]
            if skipped:
                _warn_once(
                    "skipped_disk",
                    trainer_ip,
                    scope,
                    f"Prebuild {scope}: trainer {trainer_ip} skipped pre-pull of {skipped} image(s) for too little free disk; "
                    "prune old god/trainers images on it",
                )
    except Exception as e:
        _warn_once("error", trainer_ip, scope, f"Prebuild {scope}: pre-pull request to trainer {trainer_ip} failed: {e}")


async def push_prepull(scope: str, config: Config) -> None:
    """Send the scope's ready images to every trainer, all trainers at once."""
    rows = await images_sql.get_scope_images(scope, config.psql_db)
    refs = list(dict.fromkeys(r.image_ref for r in rows if r.status == TournamentImageStatus.READY and r.image_ref))
    unsendable = [ref for ref in refs if not PREBUILT_TRAINER_IMAGE_PATTERN.fullmatch(ref)]
    if unsendable:
        logger.warning(f"Prebuild {scope}: not sending {unsendable} for pre-pull, not a prebuilt image ref")
        refs = [ref for ref in refs if ref not in unsendable]
    if not refs:
        return
    trainers = await tournament_sql.get_trainers(config.psql_db)
    await asyncio.gather(*(send_prepull(trainer.trainer_ip, scope, refs) for trainer in trainers))


async def prebuild_tournament_type(tournament_type: TournamentType, now: datetime, config: Config) -> None:
    start = await next_tournament_start(tournament_type, now, config)
    if start is None:
        return
    hours_until = (start - now).total_seconds() / 3600
    if hours_until <= 0 or hours_until > PREBUILD_BOSS_LEAD_HOURS:
        return
    scope = prebuild_scope(tournament_type, start)
    sources = _ScopeSources(await images_sql.get_scope_images(scope, config.psql_db))

    boss_queued = EMISSION_BURN_HOTKEY in sources.by_hotkey
    last_check = _boss_checked_at.get(scope)
    if not boss_queued or last_check is None or time.monotonic() - last_check >= PREBUILD_BOSS_RECHECK_SECONDS:
        await prebuild_boss(scope, tournament_type, sources, config)

    if hours_until <= PREBUILD_MINER_LEAD_HOURS and scope not in _miners_done:
        await prebuild_miners(scope, tournament_type, sources, config)
        _miners_done.add(scope)

    await push_prepull(scope, config)


async def run_prebuild_cycle(config: Config, now: datetime | None = None) -> None:
    now = now or datetime.now(timezone.utc)
    for tournament_type in PREBUILD_TOURNAMENT_TYPES:
        try:
            await prebuild_tournament_type(tournament_type, now, config)
        except Exception as e:
            logger.error(f"Error prebuilding {tournament_type.value} images: {e}", exc_info=True)


async def process_image_prebuilds(config: Config) -> None:
    while True:
        try:
            if load_image_build_settings() is not None:  # image_builds logs when it is not configured
                await run_prebuild_cycle(config)
        except Exception as e:
            logger.error(f"Error in the image prebuild cycle: {e}", exc_info=True)
        await asyncio.sleep(PREBUILD_CYCLE_SECONDS)

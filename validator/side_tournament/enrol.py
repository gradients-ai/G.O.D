"""Enrolment and hash commit of the affine answers side tournament.

Each miner answers the training repo request with its repo, commit and the sha256 (and url) of its answers file. Before the
deadline the first hash seen per hotkey is stored (side_submissions) and the miner becomes a tournament participant, so the
orchestrator trains its repo. A later, different hash is rejected and logged; the first commit stands. The hash is only as
binding as this validator's own timestamp (there is no commit-reveal on chain). The url is not bound and may move.
"""

import asyncio
import re
from dataclasses import dataclass
from dataclasses import field
from datetime import datetime
from datetime import timezone
from urllib.parse import urlparse

import validator.db.sql.side_tournament as side_sql
from core.logging import LogContext
from core.logging import get_logger
from core.models.tournament_models import TournamentType
from validator.app.config import Config
from validator.db.database import PSQLDB
from validator.db.sql.nodes import get_all_nodes
from validator.db.sql.tournaments import add_tournament_participants
from validator.db.sql.tournaments import get_tournament
from validator.db.sql.tournaments import update_tournament_participant_training_repo
from validator.tournament import constants as t_cst
from validator.tournament.github_validation import deduplicate_by_coldkey
from validator.tournament.github_validation import deduplicate_by_github_account
from validator.tournament.github_validation import deduplicate_by_ip_address
from validator.tournament.github_validation import validate_github_tokens
from validator.tournament.github_validation import validate_repo_license
from validator.tournament.github_validation import validate_repo_obfuscation
from validator.tournament.models import RespondingNode
from validator.tournament.models import TournamentParticipant
from validator.tournament.tournament_manager import _get_miner_training_repo


logger = get_logger(__name__)

_SHA256_HEX = re.compile(r"[0-9a-f]{64}")
_COMMIT_HASH = re.compile(r"[0-9a-f]{40}")


@dataclass
class EnrolReport:
    committed: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    rejected_changed_hash: list[str] = field(default_factory=list)
    excluded: dict[str, str] = field(default_factory=dict)


def validate_commitment(answers_sha256: str | None, answers_url: str | None) -> tuple[str, str] | str:
    """(normalised sha256, url) when both are usable, else the reason they are not."""
    if not answers_sha256 or not answers_url:
        return "answers_sha256 and answers_url are both required"
    digest = answers_sha256.strip().lower()
    if not _SHA256_HEX.fullmatch(digest):
        return "answers_sha256 is not a 64-character hex digest"
    parsed = urlparse(answers_url.strip())
    if parsed.scheme != "https" or not parsed.hostname:
        return "answers_url must be an https url"
    return digest, answers_url.strip()


async def _fetch_responding_nodes(nodes: list, config: Config) -> list[RespondingNode]:
    responding: list[RespondingNode] = []
    batch_size = t_cst.TOURNAMENT_PARTICIPANT_PING_BATCH_SIZE
    for i in range(0, len(nodes), batch_size):
        batch = nodes[i : i + batch_size]
        results = await asyncio.gather(
            *[_get_miner_training_repo(node, config, TournamentType.AFFINE_ANSWERS) for node in batch], return_exceptions=True
        )
        for node, result in zip(batch, results):
            if isinstance(result, Exception):
                logger.warning(f"Exception pinging {node.hotkey}: {result}")
            elif result:
                responding.append(RespondingNode(node=node, training_repo_response=result))
    return responding


async def _passes_repo_checks(responding_node: RespondingNode) -> str | None:
    """None when the repo passes the commit, obfuscation and license checks of the main tournaments, else the reason."""
    response = responding_node.training_repo_response
    if not _COMMIT_HASH.fullmatch(response.commit_hash.lower()):
        return "commit hash is not a 40-character hex sha"
    if not await validate_repo_obfuscation(response.github_repo, response.commit_hash, response.github_token):
        return "repo failed the obfuscation check"
    if not await validate_repo_license(response.github_repo, response.github_token, None):
        return "repo failed the license check"
    return None


async def enrol_side_tournament(
    tournament_id: str, config: Config, psql_db: PSQLDB, deadline: datetime, now: datetime | None = None
) -> EnrolReport:
    """One enrolment pass. Before the deadline new entrants are committed; at or after it only changed hashes are noticed.

    Safe to call repeatedly: a hotkey is committed once, and its participant row is written with its first commit.
    """
    now = now or datetime.now(timezone.utc)
    report = EnrolReport()
    tournament = await get_tournament(tournament_id, psql_db)
    if not tournament or tournament.tournament_type != TournamentType.AFFINE_ANSWERS:
        logger.error(f"Tournament {tournament_id} is not an affine answers side tournament")
        return report
    accepting = now < deadline

    committed = {s["hotkey"]: s for s in await side_sql.get_side_submissions(tournament_id, psql_db)}
    nodes = [n for n in await get_all_nodes(psql_db) if accepting or n.hotkey in committed]
    responding = await _fetch_responding_nodes(nodes, config)
    await validate_github_tokens(responding)

    new_nodes: list[RespondingNode] = []
    for responding_node in responding:
        hotkey = responding_node.node.hotkey
        response = responding_node.training_repo_response
        with LogContext(node_hotkey=hotkey):
            commitment = validate_commitment(response.answers_sha256, response.answers_url)
            existing = committed.get(hotkey)
            if existing:
                if isinstance(commitment, str):
                    continue  # a bad later answer changes nothing: the first commit stands
                digest, url = commitment
                if digest != existing["answers_sha256"]:
                    logger.warning(
                        f"Rejecting changed answers hash from {hotkey} in {tournament_id}: "
                        f"committed {existing['answers_sha256']}, now {digest}; the first commit stands"
                    )
                    report.rejected_changed_hash.append(hotkey)
                else:
                    if url != existing.get("answers_url"):
                        await side_sql.update_side_submission_url(tournament_id, hotkey, url, psql_db)
                    report.unchanged.append(hotkey)
                continue
            if not accepting:
                continue  # the deadline has passed: no new entrant
            if isinstance(commitment, str):
                logger.warning(f"Excluding {hotkey} from {tournament_id}: {commitment}")
                report.excluded[hotkey] = commitment
                continue
            new_nodes.append(responding_node)

    new_nodes = deduplicate_by_coldkey(deduplicate_by_github_account(deduplicate_by_ip_address(new_nodes)))

    for responding_node in new_nodes:
        hotkey = responding_node.node.hotkey
        response = responding_node.training_repo_response
        with LogContext(node_hotkey=hotkey):
            reason = await _passes_repo_checks(responding_node)
            if reason:
                logger.warning(f"Excluding {hotkey} from {tournament_id}: {reason}")
                report.excluded[hotkey] = reason
                continue
            digest, url = validate_commitment(response.answers_sha256, response.answers_url)
            participant = TournamentParticipant(
                tournament_id=tournament_id,
                hotkey=hotkey,
                training_repo=response.github_repo,
                training_commit_hash=response.commit_hash,
                github_token=response.github_token,
                requested_datasets=None,
            )
            await add_tournament_participants([participant], psql_db)
            if response.github_token:
                await update_tournament_participant_training_repo(
                    tournament_id, hotkey, response.github_repo, response.commit_hash, response.github_token, None, psql_db
                )
            if await side_sql.insert_side_submission(
                tournament_id, hotkey, response.github_repo, response.commit_hash, digest, psql_db, answers_url=url
            ):
                logger.info(f"Committed answers hash {digest} for {hotkey} in {tournament_id}")
                report.committed.append(hotkey)
    return report

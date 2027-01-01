"""Enrolment of the Cascade tournament.

Each miner answers the training repo request with its repo and commit (TrainingRepoResponse, as in the main tournaments).
Its answers files live in that repo at that commit (answers/<stage>/*.json, repo_answers.py) and are read after the
deadline (reveal.reveal_entry_answers): the commit pins them, as it pins the code. Before the deadline the first commit
seen per hotkey is stored (side_submissions, with the node's coldkey and IP at that time for the dedup) and the miner
becomes a tournament participant, so the orchestrator trains its repo. The first commit stands: a later, different repo
or commit is rejected and logged. The commit is only as binding as this validator's own timestamp (there is no
commit-reveal on chain).
"""

import asyncio
import re
from dataclasses import dataclass
from dataclasses import field
from datetime import datetime
from datetime import timezone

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
from validator.tournament.github_validation import parse_github_owner_repo
from validator.tournament.github_validation import validate_github_tokens
from validator.tournament.github_validation import validate_repo_license
from validator.tournament.github_validation import validate_repo_obfuscation
from validator.tournament.models import RespondingNode
from validator.tournament.models import TournamentParticipant
from validator.tournament.tournament_manager import _get_miner_training_repo


logger = get_logger(__name__)

_COMMIT_HASH = re.compile(r"[0-9a-f]{40}")


@dataclass
class EnrolReport:
    committed: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    rejected_changed_commit: list[str] = field(default_factory=list)
    excluded: dict[str, str] = field(default_factory=dict)


async def _fetch_responding_nodes(nodes: list, config: Config) -> list[RespondingNode]:
    responding: list[RespondingNode] = []
    batch_size = t_cst.TOURNAMENT_PARTICIPANT_PING_BATCH_SIZE
    for i in range(0, len(nodes), batch_size):
        batch = nodes[i : i + batch_size]
        results = await asyncio.gather(
            *[_get_miner_training_repo(node, config, TournamentType.CASCADE) for node in batch], return_exceptions=True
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
    """One enrolment pass. Before the deadline new entrants are committed; at or after it only changed commits are noticed.

    Safe to call repeatedly: a hotkey is committed once, and its participant row is written with its first commit.
    """
    now = now or datetime.now(timezone.utc)
    report = EnrolReport()
    tournament = await get_tournament(tournament_id, psql_db)
    if not tournament or tournament.tournament_type != TournamentType.CASCADE:
        logger.error(f"Tournament {tournament_id} is not a Cascade tournament")
        return report
    accepting = now < deadline

    committed = {s["hotkey"]: s for s in await side_sql.get_side_submissions(tournament_id, psql_db)}
    all_nodes = await get_all_nodes(psql_db)
    nodes = [n for n in all_nodes if accepting or n.hotkey in committed]
    responding = await _fetch_responding_nodes(nodes, config)
    await validate_github_tokens(responding)

    new_nodes: list[RespondingNode] = []
    for responding_node in responding:
        hotkey = responding_node.node.hotkey
        response = responding_node.training_repo_response
        with LogContext(node_hotkey=hotkey):
            existing = committed.get(hotkey)
            if existing:
                _recheck_existing(tournament_id, hotkey, existing, response, report)
                continue  # the first commit stands
            if not accepting:
                continue  # the deadline has passed: no new entrant
            new_nodes.append(responding_node)

    # One entry per coldkey, IP and GitHub account over the whole enrolment window: a new responder that shares one with an
    # entrant committed in an earlier pass is excluded, then the new responders of this pass are deduplicated among
    # themselves (the main tournaments' rules).
    new_nodes = _exclude_duplicates_of_committed(tournament_id, new_nodes, committed, all_nodes, report)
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
            node = responding_node.node
            if await side_sql.insert_side_submission(
                tournament_id,
                hotkey,
                response.github_repo,
                response.commit_hash,
                None,
                psql_db,
                coldkey=getattr(node, "coldkey", None) or None,
                ip=getattr(node, "ip", None) or None,
            ):
                logger.info(
                    f"Committed {hotkey} in {tournament_id} at {response.commit_hash}; its answers are read from the repo "
                    "after the deadline"
                )
                report.committed.append(hotkey)
    return report


def _github_account(repo: str | None) -> str | None:
    parsed = parse_github_owner_repo(repo or "")
    return parsed.owner.lower() if parsed else None


def _exclude_duplicates_of_committed(
    tournament_id: str, new_nodes: list[RespondingNode], committed: dict[str, dict], all_nodes: list, report: EnrolReport
) -> list[RespondingNode]:
    """The new responders that share no coldkey, IP or GitHub account with an already committed entrant. An entrant's
    coldkey and IP are the ones stored with its commit (the metagraph at commit time), so a node that later changes IP or
    leaves the metagraph still blocks; its node as the metagraph has it now blocks too. The GitHub account is the one of the
    repo it committed. The others are excluded with the reason."""
    if not committed:
        return new_nodes
    by_hotkey = {node.hotkey: node for node in all_nodes}
    taken: dict[str, dict[str, str]] = {"coldkey": {}, "IP address": {}, "GitHub account": {}}
    for hotkey, submission in committed.items():
        node = by_hotkey.get(hotkey)
        for kind, column in (("coldkey", "coldkey"), ("IP address", "ip")):
            for value in (submission.get(column), getattr(node, column, None) if node is not None else None):
                if value:
                    taken[kind].setdefault(value, hotkey)
        account = _github_account(submission.get("repo"))
        if account:
            taken["GitHub account"].setdefault(account, hotkey)
    kept = []
    for responding_node in new_nodes:
        node = responding_node.node
        values = {
            "coldkey": getattr(node, "coldkey", None),
            "IP address": getattr(node, "ip", None),
            "GitHub account": _github_account(responding_node.training_repo_response.github_repo),
        }
        clash = next(((kind, taken[kind][value]) for kind, value in values.items() if value and value in taken[kind]), None)
        if clash is None:
            kept.append(responding_node)
            continue
        reason = f"duplicate {clash[0]} of the entrant {clash[1]} committed earlier: one entry per coldkey, IP and GitHub account"
        logger.warning(f"Excluding {node.hotkey} from {tournament_id}: {reason}")
        report.excluded[node.hotkey] = reason
    return kept


def _recheck_existing(tournament_id: str, hotkey: str, existing: dict, response, report: EnrolReport) -> None:
    """A committed entrant answered again: a different repo or commit is rejected (the first stands)."""
    if (response.github_repo, response.commit_hash.lower()) != (existing["repo"], existing["commit_hash"].lower()):
        logger.warning(
            f"Rejecting changed repo or commit from {hotkey} in {tournament_id}: committed {existing['repo']}@"
            f"{existing['commit_hash']}, now {response.github_repo}@{response.commit_hash}; the first commit stands"
        )
        report.rejected_changed_commit.append(hotkey)
    else:
        report.unchanged.append(hotkey)

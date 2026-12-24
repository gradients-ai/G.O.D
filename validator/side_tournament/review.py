"""Code review of every enrolled affine answers side tournament entrant, before round 1.

Runs the same challenger code review as the main tournaments (validator.infrastructure.challenger_code_review, with the
side_rules block of its config, which lets the script read the validator-placed answers file at ANSWERS_PATH and nothing
else) and the same verdict handling as the round-2 gate (validator.tournament.challenger_code_review): clean passes,
flagged and needs_review hold that miner, a crashed review holds that miner. A hold never stops the tournament or the
other miners: the submission is recorded with its status and reason and an operator is told. The operator resolves it with
`python -m ops.tools.tournament.code_review --side agree|skip <tournament_id> <hotkey>`: agree excludes the miner, skip lets
it play. A resolved or finished review is never run again.
"""

from collections.abc import Awaitable
from collections.abc import Callable

from pydantic import BaseModel
from pydantic import Field

from core.logging import get_logger
from core.models.tournament_models import TournamentType
from validator.db.database import PSQLDB
from validator.db.sql.side_tournament import get_side_submissions
from validator.db.sql.side_tournament import update_side_submission_code_review
from validator.db.sql.tournaments import get_tournament_participants
from validator.infrastructure.challenger_code_review import review_challenger_code
from validator.tournament.models import IntegrityVerdict
from validator.tournament.models import TournamentParticipant
from validator.tournament.notifications import send_to_discord


logger = get_logger(__name__)

ALLOWED = frozenset({"clean", "rejected"})  # rejected: the operator skipped the flag
EXCLUDED = frozenset({"accepted"})  # the operator agreed with the flag
HELD = frozenset({"pending", "needs_review", "error"})
MAX_REASON_CHARS = 2000

Reviewer = Callable[[TournamentParticipant, str], Awaitable[IntegrityVerdict]]


class SideReviewResult(BaseModel):
    allowed: list[str] = Field(default_factory=list)
    excluded: dict[str, str] = Field(default_factory=dict)  # hotkey -> reason
    held: dict[str, str] = Field(default_factory=dict)  # hotkey -> reason, waiting for an operator


def _stored_reason(verdict: IntegrityVerdict) -> str:
    text = verdict.reason
    if verdict.evidence:
        text += " | evidence: " + "; ".join(verdict.evidence[:8])
    return text[:MAX_REASON_CHARS]


def _failure_reason(exc: Exception, has_token: bool) -> str:
    """The stored reason of a review that crashed. A failed clone is a repo the validator cannot read."""
    if "Failed to clone repository" in str(exc):
        detail = "the miner's GitHub token was refused" if has_token else "no GitHub token on file"
        return f"Private repo, no read access ({detail}): {exc}"[:MAX_REASON_CHARS]
    return f"Code review failed: {exc}"[:MAX_REASON_CHARS]


async def _notify(
    tournament_id: str,
    hotkey: str,
    status: str,
    reason: str,
    discord_url: str | None,
    source: str = "Side tournament code review",
) -> None:
    if not discord_url:
        return
    command = "python -m ops.tools.tournament.code_review --side"
    message = "\n".join(
        [
            f"{source} held a miner before round 1 ({status}). The tournament and other miners go on.",
            f"Tournament: {tournament_id} ({TournamentType.AFFINE_ANSWERS.value})",
            f"Miner: {hotkey}",
            f"Reason: {reason}",
            "",
            "Review the repository, then run one command:",
            f"  agree (exclude the miner): {command} agree {tournament_id} {hotkey}",
            f"  skip (let them play):      {command} skip {tournament_id} {hotkey}",
        ]
    )
    try:
        await send_to_discord(discord_url, message)
    except Exception as exc:  # noqa: BLE001 - the stored status and reason are the record
        logger.error(f"Failed to send the side code review notification: {exc}")


async def review_side_submissions(
    tournament_id: str,
    psql_db: PSQLDB,
    discord_url: str | None = None,
    reviewer: Reviewer = review_challenger_code,
) -> SideReviewResult:
    """Review every enrolled entrant whose review is not resolved yet. Returns where each miner stands."""
    result = SideReviewResult()
    # The miner's GitHub token (private repos) is stored with its participant row at enrolment, as in the main tournaments.
    tokens = {p.hotkey: p.github_token for p in await get_tournament_participants(tournament_id, psql_db)}
    for submission in await get_side_submissions(tournament_id, psql_db):
        hotkey = submission["hotkey"]
        status = submission.get("code_review")
        reason = submission.get("code_review_reason") or ""
        if status in ALLOWED:
            result.allowed.append(hotkey)
            continue
        if status in EXCLUDED:
            result.excluded[hotkey] = reason
            continue
        if status in HELD:  # already reported; waits for the operator without running the review again
            result.held[hotkey] = reason
            continue

        participant = TournamentParticipant(
            tournament_id=tournament_id,
            hotkey=hotkey,
            training_repo=submission["repo"],
            training_commit_hash=submission["commit_hash"],
            github_token=tokens.get(hotkey),
        )
        try:
            verdict = await reviewer(participant, TournamentType.AFFINE_ANSWERS.value)
        except Exception as exc:  # noqa: BLE001 - a failed review holds that miner, never the others
            new_status, reason = "error", _failure_reason(exc, bool(participant.github_token))
        else:
            reason = _stored_reason(verdict)
            if verdict.flagged:
                new_status = "pending"
            elif verdict.needs_review:
                new_status = "needs_review"
            else:
                new_status = "clean"

        await update_side_submission_code_review(tournament_id, hotkey, new_status, reason, psql_db)
        if new_status == "clean":
            result.allowed.append(hotkey)
            continue
        logger.warning(f"Side code review for {hotkey} in {tournament_id} is {new_status}; holding the miner: {reason[:300]}")
        result.held[hotkey] = reason
        await _notify(tournament_id, hotkey, new_status, reason, discord_url)
    return result

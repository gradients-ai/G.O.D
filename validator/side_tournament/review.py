"""Code review of every enrolled affine answers side tournament entrant, before round 1.

Runs the same challenger code review as the main tournaments (validator.infrastructure.challenger_code_review, with the
side_rules block of its config, which lets the script read the validator-placed answers file at ANSWERS_PATH and nothing
else) and the same verdict handling as the round-2 gate (validator.tournament.challenger_code_review): clean passes,
flagged and needs_review hold that miner, a crashed review holds that miner. A hold never stops the tournament or the
other miners: the submission is recorded with its status and reason and an operator is told. The operator resolves it with
`python -m ops.tools.tournament.code_review --side agree|skip <tournament_id> <hotkey>`: agree excludes the miner, skip lets
it play. A resolved or finished review is never run again.

Cascade (build plan C10): every stage's answers file may come with its own commit of the repo (the stage's script,
side_submission_answers.commit_hash; none: the entry's commit). review_side_stage reviews a stage's commit only when no
review of the same miner covers that commit yet (the entry's review or another stage's); otherwise the stage takes that
review's status. Every stage is reviewed before round 1 (everything is submitted up front); a stage's hold is resolved
with `python -m ops.tools.tournament.code_review --side --round <n> agree|skip <tournament_id> <hotkey>`, which resolves
every review of the same commit. stage_review_passed is the gate of a miner's stage (the driver, C3).
"""

from collections.abc import Awaitable
from collections.abc import Callable

from pydantic import BaseModel
from pydantic import Field

from core.logging import get_logger
from core.models.tournament_models import TournamentType
from validator.db.database import PSQLDB
from validator.db.sql.side_tournament import get_side_submission_answers
from validator.db.sql.side_tournament import get_side_submissions
from validator.db.sql.side_tournament import update_side_answers_code_review
from validator.db.sql.side_tournament import update_side_submission_code_review
from validator.db.sql.tournaments import get_tournament_participants
from validator.infrastructure.challenger_code_review import review_challenger_code
from validator.side_tournament import stages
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


def round_label(round_number: int) -> str:
    """'round 1', 'round 2', 'the final (round 4)'."""
    if round_number == stages.SIDE_FINAL_ROUND_NUMBER:
        return f"the final (round {round_number})"
    return f"round {round_number}"


async def _notify(
    tournament_id: str,
    hotkey: str,
    status: str,
    reason: str,
    discord_url: str | None,
    source: str = "Side tournament code review",
    round_number: int | None = None,
) -> None:
    """Tell an operator that a miner is held. round_number: the round whose stage commit is held (the operator's command
    names it); None: the entry's review (before round 1)."""
    if not discord_url:
        return
    command = "python -m ops.tools.tournament.code_review --side"
    if round_number is None:
        held = "before round 1"
    else:
        stage = stages.stage_of_round(round_number).value
        held = f"for {round_label(round_number)} ({stage} stage; checked before round 1)"
        command += f" --round {round_number}"
    message = "\n".join(
        [
            f"{source} held a miner {held} ({status}). The tournament and other miners go on.",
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


async def _run_review(
    reviewer: Reviewer, participant: TournamentParticipant, stage: stages.Stage | None = None
) -> tuple[str, str]:
    """(status, stored reason) of one review. stage: the cascade stage whose commit it is (the side prompt names it)."""
    try:
        if stage is None:
            verdict = await reviewer(participant, TournamentType.AFFINE_ANSWERS.value)
        else:
            verdict = await reviewer(participant, TournamentType.AFFINE_ANSWERS.value, side_stage=stage.value)
    except Exception as exc:  # noqa: BLE001 - a failed review holds that miner, never the others
        return "error", _failure_reason(exc, bool(participant.github_token))
    reason = _stored_reason(verdict)
    if verdict.flagged:
        return "pending", reason
    if verdict.needs_review:
        return "needs_review", reason
    return "clean", reason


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

        same = await _stage_review_of_commit(tournament_id, hotkey, submission.get("commit_hash"), psql_db)
        if same is not None:  # a cascade stage already reviewed the entry's commit: its verdict stands, not reviewed again
            await update_side_submission_code_review(tournament_id, hotkey, same[0], same[1], psql_db)
            _classify(result, hotkey, same[0], same[1])
            continue
        participant = TournamentParticipant(
            tournament_id=tournament_id,
            hotkey=hotkey,
            training_repo=submission["repo"],
            training_commit_hash=submission["commit_hash"],
            github_token=tokens.get(hotkey),
        )
        new_status, reason = await _run_review(reviewer, participant)

        await update_side_submission_code_review(tournament_id, hotkey, new_status, reason, psql_db)
        if new_status == "clean":
            result.allowed.append(hotkey)
            continue
        logger.warning(f"Side code review for {hotkey} in {tournament_id} is {new_status}; holding the miner: {reason[:300]}")
        result.held[hotkey] = reason
        await _notify(tournament_id, hotkey, new_status, reason, discord_url)
    return result


# --- Cascade: one review per stage commit --------------------------------------------------------------------------------

REVIEWED = ALLOWED | EXCLUDED | HELD  # a status that is a finished (or operator-pending) review of a commit


async def _stage_review_of_commit(tournament_id: str, hotkey: str, commit: str | None, psql_db: PSQLDB) -> tuple[str, str] | None:
    """(status, reason) of a cascade stage's review of this commit of the miner, or None (none, or a single-stage entry)."""
    for row in await get_side_submission_answers(tournament_id, psql_db, hotkey=hotkey):
        if row.get("code_review") in REVIEWED and row.get("code_review_commit") == commit:
            return row["code_review"], f"same commit as the {row['stage']} stage: {row.get('code_review_reason') or ''}"
    return None


def stage_commit(entry: dict, stage_row: dict) -> str | None:
    """The commit a stage's job trains from: the stage file's own commit, else the entry's."""
    return stage_row.get("commit_hash") or entry.get("commit_hash")


def stage_review_passed(entry: dict, stage_row: dict) -> bool:
    """A miner may play the stage's round: its entry is not held or excluded (the entry review, the copy check) and the
    review of the stage's commit passed (clean, or the operator skipped the flag), for the commit the stage uses now."""
    return (
        entry.get("code_review") in ALLOWED
        and stage_row.get("code_review") in ALLOWED
        and stage_row.get("code_review_commit") == stage_commit(entry, stage_row)
    )


def _prior_review(entry: dict, rows: list[dict], stage: stages.Stage, commit: str | None) -> tuple[str, str] | None:
    """(status, reason) of a review of the same miner that already covers this commit: the entry's review (only for the
    entry's own commit: a copy check hold on the entry is not a review of a commit) or another stage's."""
    for row in rows:
        if row["stage"] != stage.value and row.get("code_review") in REVIEWED and row.get("code_review_commit") == commit:
            return row["code_review"], f"same commit as the {row['stage']} stage: {row.get('code_review_reason') or ''}"
    if commit == entry.get("commit_hash") and entry.get("code_review") in REVIEWED:
        reason = entry.get("code_review_reason") or ""
        if entry["code_review"] == "needs_review" and is_copy_check_hold(reason):
            # A copy check hold only replaces a clean review, so the commit's review was clean; the entry stays held.
            return "clean", "same commit as the entry, whose review was clean (the entry is held by the copy check)"
        return entry["code_review"], f"same commit as the entry: {reason}"
    return None


def is_copy_check_hold(reason: str) -> bool:
    """A needs_review reason written by the copy check (copy_stage._holds; a stage's is prefixed with the stage)."""
    return reason.startswith(("copy check:", *(f"{name}: copy check:" for name in stages.STAGE_NAMES)))


async def review_side_stage(
    tournament_id: str,
    stage: stages.Stage | str,
    psql_db: PSQLDB,
    discord_url: str | None = None,
    reviewer: Reviewer = review_challenger_code,
) -> SideReviewResult:
    """Review the stage's commit of every live cascade entrant whose stage file is not rejected, once per miner and
    commit (see the module docstring). Returns where each miner's stage stands (allowed: stage_review_passed's review
    half)."""
    stage = stages.as_stage(stage)
    round_number = stages.spec(stage).round_number
    result = SideReviewResult()
    entries = {s["hotkey"]: s for s in await get_side_submissions(tournament_id, psql_db) if not s.get("rejected_at")}
    all_rows = await get_side_submission_answers(tournament_id, psql_db)
    tokens: dict[str, str | None] | None = None
    for row in all_rows:
        hotkey = row["hotkey"]
        entry = entries.get(hotkey)
        if row["stage"] != stage.value or entry is None or row.get("rejected_at"):
            continue
        commit = stage_commit(entry, row)
        status, reason = row.get("code_review"), row.get("code_review_reason") or ""
        if status in REVIEWED and row.get("code_review_commit") == commit:
            _classify(result, hotkey, status, reason)
            continue
        own_rows = [r for r in all_rows if r["hotkey"] == hotkey]
        prior = _prior_review(entry, own_rows, stage, commit)
        if prior is not None:
            status, reason = prior
            reviewed = False
        else:
            if tokens is None:
                tokens = {p.hotkey: p.github_token for p in await get_tournament_participants(tournament_id, psql_db)}
            participant = TournamentParticipant(
                tournament_id=tournament_id,
                hotkey=hotkey,
                training_repo=entry["repo"],
                training_commit_hash=commit,
                github_token=tokens.get(hotkey),
            )
            status, reason = await _run_review(reviewer, participant, stage)
            reviewed = True
        reason = reason[:MAX_REASON_CHARS]
        await update_side_answers_code_review(tournament_id, hotkey, stage.value, status, reason, commit, psql_db)
        row.update(code_review=status, code_review_reason=reason, code_review_commit=commit)  # later stages see it
        _classify(result, hotkey, status, reason)
        if reviewed and status not in ALLOWED:
            logger.warning(
                f"Side code review of the {stage.value} commit of {hotkey} in {tournament_id} is {status}; "
                f"holding the miner for {round_label(round_number)}: {reason[:300]}"
            )
            await _notify(
                tournament_id,
                hotkey,
                status,
                reason,
                discord_url,
                f"Side tournament code review ({stage.value} stage commit {(commit or '')[:12]})",
                round_number=round_number,
            )
    return result


async def review_side_stages(
    tournament_id: str,
    psql_db: PSQLDB,
    discord_url: str | None = None,
    reviewer: Reviewer = review_challenger_code,
) -> dict[str, SideReviewResult]:
    """Every stage's review, in cascade order, before round 1 (stage value -> its result)."""
    return {
        spec.stage.value: await review_side_stage(tournament_id, spec.stage, psql_db, discord_url, reviewer)
        for spec in stages.CASCADE
    }


def _classify(result: SideReviewResult, hotkey: str, status: str, reason: str) -> None:
    if status in ALLOWED:
        result.allowed.append(hotkey)
    elif status in EXCLUDED:
        result.excluded[hotkey] = reason
    else:
        result.held[hotkey] = reason

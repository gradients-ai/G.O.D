"""Code review of the Cascade tournament entrants that reach round 2, before round 2.

WanderingWeights, 2027-01-01: only the cheap automatic checks (clean, the n-gram and embedding scans, the copy check) run on
every entry before round 1. This review runs on round 1's top 9 (stages.R2_FIELD; the driver passes their hotkeys): one it
catches is replaced by the next from round 1, who is reviewed too, until 9 are clean or round 1's field is exhausted.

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
review's status. Every stage of a reviewed miner is reviewed before round 2 (everything is submitted up front, so the IF
stage it already played is reviewed too); a stage's hold is resolved with
`python -m ops.tools.tournament.code_review --side --round <n> agree|skip <tournament_id> <hotkey>`, which resolves every
review of the same commit. stage_review_passed is the gate of a miner's stage in round 2 and the final (the driver, C3).
An entry an operator let play past a copy check hold (skip, before round 1) is reviewed like an unreviewed one: the skip
keeps the copy check's reason and is no review of the code.

Answers files (build waves W1-c): the reviewer also sees each cleaned answers file it covers, as a profile
(answers_audit.profile_answers) at ./_answers/<stage>_profile.json: a cascade entry's review gets every stage file of the
miner, a stage review its own. The reviewer must say how the script uses the rows ("Answers rows: ..."); a review that
does not is needs_review. A suspicious profile alone is needs_review with its reasons, also when the stage takes another
review's clean verdict. The profile is stored next to the cleaned file (profile_object_key), the operator's evidence.
What each outcome does to the miner is decision Q7 (Q7_OUTCOMES below), kept in one place.
"""

import asyncio
import os
import re
import tempfile
import time
from collections.abc import Awaitable
from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import field

from pydantic import BaseModel
from pydantic import Field

import validator.infrastructure.service_constants as service_cst
from core.logging import get_logger
from core.models.tournament_models import TournamentType
from validator.db.database import PSQLDB
from validator.db.sql.side_tournament import get_side_submission_answers
from validator.db.sql.side_tournament import get_side_submissions
from validator.db.sql.side_tournament import update_side_answers_code_review
from validator.db.sql.side_tournament import update_side_submission_code_review
from validator.db.sql.tournaments import get_tournament_participants
from validator.infrastructure.challenger_code_review import SIDE_ANSWERS_DIR
from validator.infrastructure.challenger_code_review import SIDE_ENTRY
from validator.infrastructure.challenger_code_review import _load_config as load_review_config
from validator.infrastructure.challenger_code_review import review_challenger_code
from validator.infrastructure.minio_client import async_minio_client
from validator.side_tournament import answers_audit
from validator.side_tournament import reveal
from validator.side_tournament import scan
from validator.side_tournament import stages
from validator.side_tournament.answers_audit import AnswersProfile
from validator.side_tournament.answers_audit import profile_answers
from validator.tournament.models import IntegrityVerdict
from validator.tournament.models import TournamentParticipant
from validator.tournament.notifications import send_to_discord


logger = get_logger(__name__)

ALLOWED = frozenset({"clean", "rejected"})  # rejected: the operator skipped the flag
EXCLUDED = frozenset({"accepted"})  # the operator agreed with the flag
HELD = frozenset({"pending", "needs_review", "error"})
MAX_REASON_CHARS = 2000

Reviewer = Callable[..., Awaitable[IntegrityVerdict]]  # (participant, tournament_type[, side_stage=, side_answers=])


# --- Decision Q7 (open: WanderingWeights, build waves section 3 question 7) ---------------------------------------------
# What each review outcome does to the miner. Proposed default, in force until the decision: every outcome that is not
# clean HOLDS the miner for an operator (agree: out, skip: plays); nothing is rejected automatically; round 2 waits
# Q7_REVIEW_HOLD_HOURS after round 1's evals for the operator, then starts without the held miner (replaced by the next
# from round 1); the Discord message names the pattern and the evidence path. Set an outcome to REJECT to exclude the
# miner at once (stored as "accepted", the operator's agree, with the reason prefixed AUTO_REJECTED). Change the policy
# here only.
# MINER-FACING: what a flag, a needs_review, a suspicious answers profile or a crashed review does to the miner; the
# patterns the review flags are the side_rules of validator/infrastructure/challenger_code_review_config.json (D1-D9, W1-W6).
HOLD, REJECT = "hold", "reject"
Q7_OUTCOMES = {
    "flagged": HOLD,  # the reviewer cites smuggling (path:line)
    "needs_review": HOLD,  # the reviewer could not decide, or did not say how the script uses the answers rows
    "suspicious_profile": HOLD,  # the reviewer found nothing, but an answers file profile is suspicious
    "error": HOLD,  # the review crashed (clone refused, no API key, answers file unreadable, ...)
}
# Round 2 waits this long after round 1's evals for an operator (driver.SIDE_REVIEW_HOLD_HOURS is set from it).
Q7_REVIEW_HOLD_HOURS = 6.0
AUTO_REJECTED = "auto-rejected (decision Q7): "
_OUTCOME_STATUS = {
    "clean": "clean",
    "flagged": "pending",
    "needs_review": "needs_review",
    "suspicious_profile": "needs_review",
    "error": "error",
}


@dataclass
class ReviewOutcome:
    """One review's result: the stored status and reason, and what the operator's message names."""

    outcome: str  # a Q7_OUTCOMES key, or "clean"
    status: str  # the stored code_review status
    reason: str
    patterns: list[str] = field(default_factory=list)  # smuggling patterns named (side_rules ids, answers profile)
    evidence: list[str] = field(default_factory=list)  # path:line in the repo, or the stored profile's object key


def _apply_q7(outcome: str, reason: str) -> tuple[str, str]:
    """(stored status, stored reason) of an outcome under decision Q7."""
    if outcome != "clean" and Q7_OUTCOMES[outcome] == REJECT:
        return "accepted", (AUTO_REJECTED + reason)[:MAX_REASON_CHARS]
    return _OUTCOME_STATUS[outcome], reason[:MAX_REASON_CHARS]


def pattern_names() -> dict[str, str]:
    """side_rules pattern id -> its name ("D2" -> "Shipped pool, benchmark or gate text"), read from the review config."""
    rules = load_review_config()["side_rules"]
    return dict(re.findall(r"(?m)^- ([DW]\d+) ([^:]+):", rules))


def _patterns_in(verdict: IntegrityVerdict) -> list[str]:
    names = pattern_names()
    text = " ".join([verdict.reason, *verdict.evidence])
    ids = dict.fromkeys(re.findall(r"\b([DW]\d+)\b", text))
    return [f"{pid} {names[pid]}" for pid in ids if pid in names]


def _states_answers_use(verdict: IntegrityVerdict) -> bool:
    return "answers rows:" in " ".join([verdict.reason, *verdict.evidence]).lower()


# --- Answers files: profile, store, hand to the reviewer ------------------------------------------------------------------


def profile_file_name(stage: str) -> str:
    return f"{stage}_profile.json"


def profile_object_key(tournament_id: str, hotkey: str, stage: str) -> str:
    """Where the profile of a stage file is stored: next to its cleaned file."""
    return reveal.cleaned_object_key(tournament_id, hotkey, stage).rsplit("/", 1)[0] + "/answers_profile.json"


async def profile_stage_file(tournament_id: str, hotkey: str, stage: str) -> AnswersProfile:
    """The profile (answers_audit.profile_answers) of a cleaned (and scanned) stage file, as the miner's job gets it,
    streamed from a file on disk: its rows are never held. Only the profile reaches the reviewer."""
    with tempfile.TemporaryDirectory(prefix="side-profile-") as scratch:
        path = await reveal.download_to(reveal.cleaned_object_key(tournament_id, hotkey, stage), os.path.join(scratch, "a.json"))
        deadline = time.monotonic() + answers_audit.PROFILE_BUDGET_S  # past it the profile stops and is suspicious
        return await asyncio.to_thread(profile_answers, scan.RowsFile(path), stage, deadline)


async def store_profile(tournament_id: str, hotkey: str, stage: str, profile: AnswersProfile) -> str:
    """Store the profile for the operator; returns its object key, "" when the upload failed (the review goes on)."""
    key = profile_object_key(tournament_id, hotkey, stage)
    try:
        with tempfile.TemporaryDirectory() as scratch:
            path = os.path.join(scratch, "profile.json")
            with open(path, "w") as f:
                f.write(profile.to_json())
            if await async_minio_client.upload_file(service_cst.BUCKET_NAME, key, path):
                return key
    except Exception as exc:  # noqa: BLE001 - the profile's reasons are in the stored reason anyway
        logger.warning(f"Storing the {stage} answers profile of {hotkey} in {tournament_id} failed: {exc}")
    return ""


_PROFILE_CACHE: dict[tuple[str, str, str, str], tuple[AnswersProfile, str]] = {}


async def _profiles_of(tournament_id: str, hotkey: str, rows: list[dict]) -> tuple[dict[str, AnswersProfile], dict[str, str]]:
    """Profile and store every cleaned, live stage file of these side_submission_answers rows, one file in memory at a
    time ((stage -> profile), (stage -> stored object key)). Cached per file in this process: the entry review and the
    stage reviews of one cycle profile a file once. Raises when a file cannot be read."""
    profiles, keys = {}, {}
    for row in rows:
        if row.get("rejected_at") or not row.get("cleaned_at"):
            continue
        stage = row["stage"]
        cache_key = (tournament_id, hotkey, stage, str(row.get("scanned_at") or row.get("cleaned_at")))
        if cache_key not in _PROFILE_CACHE:
            profile = await profile_stage_file(tournament_id, hotkey, stage)
            _PROFILE_CACHE[cache_key] = (profile, await store_profile(tournament_id, hotkey, stage, profile))
        profiles[stage], keys[stage] = _PROFILE_CACHE[cache_key]
    return profiles, keys


def _profile_hold(outcome: ReviewOutcome, profiles: dict[str, AnswersProfile], keys: dict[str, str]) -> ReviewOutcome:
    """A suspicious profile makes a clean outcome suspicious_profile (needs_review) and is named in any held one."""
    suspicious = {stage: profile for stage, profile in profiles.items() if profile.suspicious}
    if not suspicious or outcome.outcome == "error":
        return outcome
    notes = [f"{stage} answers profile suspicious: {'; '.join(p.reasons)}" for stage, p in suspicious.items()]
    name = "suspicious_profile" if outcome.outcome == "clean" else outcome.outcome
    reason = " | ".join(notes) if outcome.outcome == "clean" else f"{outcome.reason} | {' | '.join(notes)}"
    evidence = [
        f"answers profile: {keys.get(stage) or f'./{SIDE_ANSWERS_DIR}/{profile_file_name(stage)} (not stored)'}"
        for stage in suspicious
    ]
    status, stored = _apply_q7(name, reason)
    patterns = [*outcome.patterns, *(f"answers profile ({stage}): {'; '.join(p.reasons)}" for stage, p in suspicious.items())]
    return ReviewOutcome(name, status, stored, patterns, [*outcome.evidence, *evidence])


async def review_with_answers(
    reviewer: Reviewer,
    participant: TournamentParticipant,
    side_stage: str | None,
    profiles: dict[str, AnswersProfile] | None = None,
    profile_keys: dict[str, str] | None = None,
) -> ReviewOutcome:
    """One review of a commit with the answers profiles it covers. side_stage: a cascade stage, SIDE_ENTRY, or None (a
    single-stage entry). The red-team tool (ops/tools/side_tournament/review_redteam.py) calls this too."""
    profiles = profiles or {}
    side_answers = {profile_file_name(stage): profile.to_json() for stage, profile in profiles.items()}
    kwargs = {}
    if side_stage is not None:
        kwargs["side_stage"] = side_stage
    if side_answers:
        kwargs["side_answers"] = side_answers
    try:
        verdict = await reviewer(participant, TournamentType.CASCADE.value, **kwargs)
    except Exception as exc:  # noqa: BLE001 - a failed review holds that miner, never the others
        status, reason = _apply_q7("error", _failure_reason(exc, bool(participant.github_token)))
        return ReviewOutcome("error", status, reason, ["the review crashed"], [])
    reason = _stored_reason(verdict)
    evidence = list(verdict.evidence[:8])
    patterns = _patterns_in(verdict)
    if verdict.flagged:
        name = "flagged"
    elif verdict.needs_review:
        name = "needs_review"
    elif side_answers and not _states_answers_use(verdict):  # MINER-FACING: a clean review must say how rows are used
        name = "needs_review"
        reason = f"the review did not state how the script uses the answers rows | {reason}"
    else:
        name = "clean"
    status, stored = _apply_q7(name, reason)
    outcome = ReviewOutcome(name, status, stored, patterns, evidence)
    return _profile_hold(outcome, profiles, profile_keys or {})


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
    patterns: list[str] | None = None,
    evidence: list[str] | None = None,
    when: str = "before round 2",
) -> None:
    """Tell an operator that a miner is held (or rejected, decision Q7). round_number: the round whose stage commit is held
    (the operator's command names it); None: the entry (its review before round 2, or a copy check hold before round 1:
    when). patterns, evidence: what the review named and where to look (Q7: the message names the pattern and the evidence
    path)."""
    if not discord_url:
        return
    command = "python -m ops.tools.tournament.code_review --side"
    if round_number is None:
        held = when
    else:
        stage = stages.stage_of_round(round_number).value
        held = f"for {round_label(round_number)} ({stage} stage; checked before round 2)"
        command += f" --round {round_number}"
    action = "rejected" if status == "accepted" else "held"
    lines = [
        f"{source} {action} a miner {held} ({status}). The tournament and other miners go on.",
        f"Tournament: {tournament_id} ({TournamentType.CASCADE.value})",
        f"Miner: {hotkey}",
    ]
    if patterns is not None:
        lines.append(f"Pattern: {'; '.join(patterns) if patterns else 'not named by the review'}")
    if evidence is not None:
        lines.append(f"Evidence: {'; '.join(evidence[:8]) if evidence else 'none given'}")
    lines += [
        f"Reason: {reason}",
        "",
        "Review the repository, then run one command:",
        f"  agree (exclude the miner): {command} agree {tournament_id} {hotkey}",
        f"  skip (let them play):      {command} skip {tournament_id} {hotkey}",
    ]
    message = "\n".join(lines)
    try:
        await send_to_discord(discord_url, message)
    except Exception as exc:  # noqa: BLE001 - the stored status and reason are the record
        logger.error(f"Failed to send the side code review notification: {exc}")


async def review_side_submissions(
    tournament_id: str,
    psql_db: PSQLDB,
    discord_url: str | None = None,
    reviewer: Reviewer = review_challenger_code,
    hotkeys: set[str] | frozenset[str] | None = None,
) -> SideReviewResult:
    """Review every enrolled entrant whose review is not resolved yet; hotkeys given: only those (the driver: round 1's
    top 9 and their replacements). Returns where each miner stands."""
    result = SideReviewResult()
    # The miner's GitHub token (private repos) is stored with its participant row at enrolment, as in the main tournaments.
    tokens = {p.hotkey: p.github_token for p in await get_tournament_participants(tournament_id, psql_db)}
    for submission in await get_side_submissions(tournament_id, psql_db):
        hotkey = submission["hotkey"]
        if hotkeys is not None and hotkey not in hotkeys:
            continue
        status = submission.get("code_review")
        reason = submission.get("code_review_reason") or ""
        # An operator's skip of a copy check hold (placed before round 1, before any review) is no review of the code.
        skipped_copy_hold = status in ALLOWED and is_copy_check_hold(reason)
        if status in ALLOWED and not skipped_copy_hold:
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
        stage_rows = await get_side_submission_answers(tournament_id, psql_db, hotkey=hotkey)
        covered = [row for row in stage_rows if stage_commit(submission, row) == submission["commit_hash"]]  # its files
        outcome = await _review_commit(reviewer, participant, SIDE_ENTRY, covered)
        new_status, reason = outcome.status, outcome.reason

        await update_side_submission_code_review(tournament_id, hotkey, new_status, reason, psql_db)
        _classify(result, hotkey, new_status, reason)
        if new_status in ALLOWED:
            continue
        logger.warning(f"Side code review for {hotkey} in {tournament_id} is {new_status}; holding the miner: {reason[:300]}")
        await _notify(
            tournament_id, hotkey, new_status, reason, discord_url, patterns=outcome.patterns, evidence=outcome.evidence
        )
    return result


async def _review_commit(
    reviewer: Reviewer, participant: TournamentParticipant, side_stage: str | None, stage_rows: list[dict]
) -> ReviewOutcome:
    """Profile the stage files the review covers, then review the commit with them. An unreadable file is a crashed
    review (decision Q7)."""
    try:
        profiles, keys = await _profiles_of(participant.tournament_id, participant.hotkey, stage_rows)
    except Exception as exc:  # noqa: BLE001 - one miner's unreadable file never blocks the others
        status, reason = _apply_q7("error", f"Code review failed: the answers file could not be read: {exc}")
        return ReviewOutcome("error", status, reason, ["the review crashed (answers file unreadable)"], [])
    return await review_with_answers(reviewer, participant, side_stage, profiles, keys)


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
        if is_copy_check_hold(reason):
            # The copy check runs before round 1, before any code review: its hold (or an operator's skip of it) is no
            # review of the commit, so the stage's commit is reviewed itself.
            return None
        return entry["code_review"], f"same commit as the entry: {reason}"
    return None


def is_copy_check_hold(reason: str) -> bool:
    """A needs_review reason written by the copy check (copy_stage._holds; a stage's is prefixed with the stage) or the
    benchmark scan (contamination.hold_reason): a hold of the entry, not a review of its commit."""
    return reason.startswith(("copy check:", "benchmark scan:", *(f"{name}: copy check:" for name in stages.STAGE_NAMES)))


async def review_side_stage(
    tournament_id: str,
    stage: stages.Stage | str,
    psql_db: PSQLDB,
    discord_url: str | None = None,
    reviewer: Reviewer = review_challenger_code,
    hotkeys: set[str] | frozenset[str] | None = None,
) -> SideReviewResult:
    """Review the stage's commit of every live cascade entrant (hotkeys given: of those only) whose stage file is not
    rejected, once per miner and commit (see the module docstring). Returns where each miner's stage stands (allowed:
    stage_review_passed's review half)."""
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
        if hotkeys is not None and hotkey not in hotkeys:
            continue
        commit = stage_commit(entry, row)
        status, reason = row.get("code_review"), row.get("code_review_reason") or ""
        if status in REVIEWED and row.get("code_review_commit") == commit:
            _classify(result, hotkey, status, reason)
            continue
        own_rows = [r for r in all_rows if r["hotkey"] == hotkey]
        prior = _prior_review(entry, own_rows, stage, commit)
        outcome = None
        if prior is not None:
            status, reason = prior
            reviewed = False
            if status == "clean":  # the commit's review may not have seen this stage's file: its profile still counts
                try:
                    profiles, keys = await _profiles_of(tournament_id, hotkey, [row])
                except Exception as exc:  # noqa: BLE001
                    error_status, error_reason = _apply_q7("error", f"the {stage.value} answers file could not be read: {exc}")
                    outcome = ReviewOutcome("error", error_status, error_reason, ["answers file unreadable"], [])
                else:
                    outcome = _profile_hold(ReviewOutcome("clean", status, reason), profiles, keys)
                if outcome.status != status:
                    status, reason, reviewed = outcome.status, outcome.reason, True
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
            outcome = await _review_commit(reviewer, participant, stage.value, [row])
            status, reason = outcome.status, outcome.reason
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
                patterns=outcome.patterns if outcome else None,
                evidence=outcome.evidence if outcome else None,
            )
    return result


async def review_side_stages(
    tournament_id: str,
    psql_db: PSQLDB,
    discord_url: str | None = None,
    reviewer: Reviewer = review_challenger_code,
    hotkeys: set[str] | frozenset[str] | None = None,
) -> dict[str, SideReviewResult]:
    """Every stage's review, in cascade order, before round 2 (stage value -> its result); hotkeys: as
    review_side_stage."""
    return {
        spec.stage.value: await review_side_stage(tournament_id, spec.stage, psql_db, discord_url, reviewer, hotkeys)
        for spec in stages.CASCADE
    }


def _classify(result: SideReviewResult, hotkey: str, status: str, reason: str) -> None:
    if status in ALLOWED:
        result.allowed.append(hotkey)
    elif status in EXCLUDED:
        result.excluded[hotkey] = reason
    else:
        result.held[hotkey] = reason

"""The copy check as a stage of the side tournament driver: run once per tournament, hold (never drop) what it flags.

copy_check.py does the comparing. This module loads what it needs (each live miner's cleaned answers, one miner at a time and
only the id and completion of rows long enough to be compared; the public rollouts a slice at a time), turns the flags into
holds, stores the result and tells an operator. A hold is the code review's own: code_review = needs_review with the reason,
so the miner is out of round 1 until `python -m ops.tools.tournament.code_review --side agree|skip` resolves it.

Order with the code review: this runs AFTER review.review_side_submissions. The review skips a miner whose status is already
held, so a hold placed before it would keep that miner from ever being code reviewed (an operator's skip would then let it play
unreviewed). After it, the hold only replaces a passing review ('clean'); a miner the review already holds keeps that status,
and the copy result is recorded in copy_check next to it. Only the later commit is held in a pair, both on a tie.

The "ran" marker is copy_checked_at on the checked submissions, written in the same transaction as the holds.

Cascade (build plan C10): run_stage_copy_check checks one stage's answers files (side_submission_answers rows) with that
stage's constants, before round 1; the marker and the result are on the stage rows (record_side_answers_copy_check), a
hold is on the entry, its reason names the stage. The rollout comparison runs for maths only.
"""

from collections.abc import Awaitable
from collections.abc import Callable
from collections.abc import Iterator
from datetime import datetime

from core.logging import get_logger
from validator.db.database import PSQLDB
from validator.db.sql.side_tournament import record_side_answers_copy_check
from validator.db.sql.side_tournament import record_side_copy_check
from validator.side_tournament import clean
from validator.side_tournament import copy_check
from validator.side_tournament import reveal
from validator.side_tournament import review
from validator.side_tournament import stages


logger = get_logger(__name__)

ReadObject = Callable[[str], Awaitable[bytes]]


def already_run(live: list[dict]) -> bool:
    return any(s.get("copy_checked_at") for s in live)


def _compact(rows: list[dict], min_words: int = copy_check.MIN_WORDS) -> list[dict]:
    """Only what copy_check reads: id and completion, and only completions long enough to be compared."""
    return [
        {"id": row["id"], "completion": row["completion"]}
        for row in rows
        if len(copy_check.normalise(row.get("completion") or "")) >= min_words
    ]


def _check_rollouts(answers: dict[str, list[dict]], chunks: Iterator[dict[str, list[str]]]) -> list[copy_check.RolloutFlag]:
    comparable: dict[str, int] = dict.fromkeys(answers, 0)
    copied: dict[str, int] = dict.fromkeys(answers, 0)
    for chunk in chunks:
        for flag in copy_check.check_against_rollouts(answers, chunk):
            comparable[flag.hotkey] += flag.comparable_rows
            copied[flag.hotkey] += flag.near_copy_rows
    out = []
    for hotkey in answers:
        share = copied[hotkey] / comparable[hotkey] if comparable[hotkey] else 0.0
        out.append(
            copy_check.RolloutFlag(
                hotkey=hotkey,
                comparable_rows=comparable[hotkey],
                near_copy_rows=copied[hotkey],
                share=share,
                flagged=share > copy_check.ROLLOUT_SHARE_THRESHOLD,
            )
        )
    return out


def _holds(pairs: list[copy_check.PairFlag], rollouts: list[copy_check.RolloutFlag]) -> dict[str, str]:
    """hotkey -> reason. Pairs come strongest first; a miner keeps the reason of its strongest flag."""
    holds: dict[str, str] = {}
    for flag in pairs:
        pct = f"{flag.share * 100:.0f}%"
        if flag.tie_on_commit_time:
            holds.setdefault(flag.later, f"copy check: {pct} near-copies of {flag.earlier[:8]} (same commit time, both held)")
            holds.setdefault(flag.earlier, f"copy check: {pct} near-copies of {flag.later[:8]} (same commit time, both held)")
        else:
            holds.setdefault(flag.later, f"copy check: {pct} near-copies of {flag.earlier[:8]} (committed earlier)")
    for rflag in rollouts:
        if rflag.flagged:
            holds.setdefault(rflag.hotkey, f"copy check: {rflag.share * 100:.0f}% near-copies of public Affine rollouts")
    return holds


async def run_copy_check(
    tournament_id: str,
    live: list[dict],
    db: PSQLDB,
    read_object: ReadObject,
    load_rollout_chunks: Callable[[set[str]], Awaitable[Iterator[dict[str, list[str]]]]],
    discord_url: str | None = None,
    stage: str | None = None,
) -> dict[str, str] | None:
    """Check the miners that can still play (not excluded) and store the result; returns the holds placed (hotkey -> reason),
    None when it had already run or there is nobody to check. Raises when answers or rollouts cannot be read: nothing is
    stored then and the next cycle tries again.

    stage None: the single-stage path. A cascade stage: live holds that stage's rows (hotkey, code_review, committed_at and
    the stage row's copy_checked_at), read from and recorded on that stage (see the module docstring)."""
    if already_run(live):
        return None
    checked = [s for s in live if s.get("code_review") not in review.EXCLUDED]
    if not checked:
        return None
    answers: dict[str, list[dict]] = {}
    committed_at: dict[str, datetime] = {}
    for s in checked:
        rows = clean.parse_answers(await read_object(reveal.cleaned_object_key(tournament_id, s["hotkey"], stage)))
        answers[s["hotkey"]] = _compact(rows)
        del rows
        if s.get("committed_at"):
            committed_at[s["hotkey"]] = s["committed_at"]

    pairs = copy_check.find_copy_pairs(answers, committed_at)
    if stage is None or stage == "maths":
        rollouts = _check_rollouts(answers, await load_rollout_chunks({str(r["id"]) for rows in answers.values() for r in rows}))
    else:
        rollouts = []
    holds = _holds(pairs, rollouts)
    if stage is not None:
        holds = {hotkey: f"{stage}: {reason}" for hotkey, reason in holds.items()}

    results = {
        hotkey: {
            "pairs": [p.model_dump() for p in pairs if hotkey in (p.earlier, p.later)],
            "rollouts": next((r.model_dump() for r in rollouts if r.hotkey == hotkey), None),
            "held": holds.get(hotkey),
        }
        for hotkey in answers
    }
    if stage is None:
        await record_side_copy_check(tournament_id, results, holds, db)
    else:
        # record_side_answers_copy_check prefixes the stage to the stored reason itself
        await record_side_answers_copy_check(
            tournament_id, stage, results, {h: r.removeprefix(f"{stage}: ") for h, r in holds.items()}, db
        )

    status = {s["hotkey"]: s.get("code_review") for s in checked}
    applied = {h: r for h, r in holds.items() if status.get(h) == "clean"}  # what record_side_copy_check's UPDATE touched
    for hotkey, reason in holds.items():
        if hotkey in applied:
            logger.warning(f"Side tournament {tournament_id}: {hotkey} is held by the copy check; not in round 1: {reason}")
            await review._notify(tournament_id, hotkey, "needs_review", reason, discord_url, "Side tournament copy check")
        else:
            logger.warning(
                f"Side tournament {tournament_id}: copy check flagged {hotkey} ({reason}) but its review is "
                f"{status.get(hotkey)}; "
                "the status is kept, the flag is in copy_check"
            )
    logger.info(f"Side tournament {tournament_id}: copy check done, {len(pairs)} pair flags, {len(holds)} flagged miners")
    return applied


LoadAnswers = Callable[[str], Awaitable[list[dict]]]  # hotkey -> that miner's cleaned answers of the stage


async def run_stage_copy_check(
    tournament_id: str,
    stage: stages.Stage | str,
    entries: list[dict],
    stage_rows: list[dict],
    db: PSQLDB,
    load_answers: LoadAnswers,
    load_rollout_chunks: Callable[[set[str]], Awaitable[Iterator[dict[str, list[str]]]]] | None = None,
    question_texts: dict[str, str] | None = None,
    discord_url: str | None = None,
) -> dict[str, str] | None:
    """One stage's copy check (cascade), before round 1. entries: the live side_submissions rows; stage_rows: the
    stage's side_submission_answers rows. Checks the miners whose entry is not excluded and whose stage file is cleaned
    and scanned and not rejected; stores the result on the stage rows and holds the flagged entries (only where the
    review passed them). Returns the holds placed (hotkey -> reason), None when the stage's check already ran or there is
    nobody to check. question_texts (question id -> text) keeps honest restatements of a question from matching.
    load_rollout_chunks is read for maths only. Raises when answers or rollouts cannot be read (retried next cycle)."""
    stage = stages.as_stage(stage)
    cfg = copy_check.stage_copy_config(stage)
    if any(row.get("copy_checked_at") for row in stage_rows):
        return None
    status = {e["hotkey"]: e.get("code_review") for e in entries if not e.get("rejected_at")}
    committed_at = {e["hotkey"]: e["committed_at"] for e in entries if e.get("committed_at")}
    checked = [
        row["hotkey"]
        for row in stage_rows
        if row["hotkey"] in status
        and status[row["hotkey"]] not in review.EXCLUDED
        and row.get("scanned_at")
        and not row.get("rejected_at")
    ]
    if not checked:
        return None
    answers: dict[str, list[dict]] = {}
    for hotkey in checked:
        rows = await load_answers(hotkey)
        answers[hotkey] = _compact(rows, cfg.min_words)
        del rows
    for row in stage_rows:  # a stage file's own commit time, when it has one, orders the pair
        if row["hotkey"] in answers and row.get("committed_at"):
            committed_at[row["hotkey"]] = row["committed_at"]

    pairs = copy_check.find_copy_pairs(answers, committed_at, stage=stage, question_texts=question_texts)
    rollouts: list[copy_check.RolloutFlag] = []
    if cfg.rollout_check and load_rollout_chunks is not None:
        rollouts = _check_rollouts(answers, await load_rollout_chunks({str(r["id"]) for rows in answers.values() for r in rows}))
    holds = _holds(pairs, rollouts)
    results = {
        hotkey: {
            "stage": stage.value,
            "pairs": [p.model_dump() for p in pairs if hotkey in (p.earlier, p.later)],
            "rollouts": next((r.model_dump() for r in rollouts if r.hotkey == hotkey), None),
            "held": holds.get(hotkey),
        }
        for hotkey in answers
    }
    await record_side_answers_copy_check(tournament_id, stage.value, results, holds, db)

    applied = {h: r for h, r in holds.items() if status.get(h) == "clean"}
    round_number = stages.spec(stage).round_number
    for hotkey, reason in holds.items():
        if hotkey in applied:
            logger.warning(f"Side tournament {tournament_id}: {hotkey} is held by the {stage.value} copy check: {reason}")
            await review._notify(
                tournament_id,
                hotkey,
                "needs_review",
                f"{stage.value}: {reason}",
                discord_url,
                f"Side tournament copy check ({stage.value} answers)",
                round_number=round_number,
            )
        else:
            logger.warning(
                f"Side tournament {tournament_id}: the {stage.value} copy check flagged {hotkey} ({reason}) but its review "
                f"is {status.get(hotkey)}; the status is kept, the flag is in copy_check"
            )
    logger.info(f"Side tournament {tournament_id}: {stage.value} copy check done, {len(pairs)} pair flags, {len(holds)} held")
    return applied

"""The copy check as a stage of the side tournament driver: run once per stage, before round 1, hold (never drop) what it
flags.

copy_check.py does the comparing, with the stage's constants (copy_check.stage_copy_config). run_stage_copy_check loads what
it needs (each live miner's cleaned answers of the stage, one miner at a time, streamed, and only the id and MinHash
signature of rows long enough to be compared, compact_rows; for maths the public Affine rollouts a slice at a time),
turns the flags into holds, stores the result and tells an operator. A hold is the code review's own: the entry's
code_review = needs_review with the reason (prefixed with the stage), so the miner is out of round 1 until
`python -m ops.tools.tournament.code_review --side agree|skip` resolves it.

Order with the code review: this runs before round 1, before any code review (which runs after round 1 on its top 9).
The hold is placed on an entry with no review status yet (or a clean one, for a tournament whose review ran first); an
entry already held or resolved keeps its status, and the copy result is recorded in copy_check next to it. An operator's
skip keeps the copy check's reason, so the code review still runs on that entry if it reaches round 1's top 9
(review.review_side_submissions). Only the later commit is held in a pair, both on a tie.

The "ran" marker is copy_checked_at on the stage's side_submission_answers rows, written in the same transaction as the
holds (record_side_answers_copy_check).
"""

import asyncio
import time
from collections.abc import Awaitable
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Mapping

from core.logging import get_logger
from validator.db.database import PSQLDB
from validator.db.sql.side_tournament import record_side_answers_copy_check
from validator.side_tournament import clean
from validator.side_tournament import copy_check
from validator.side_tournament import review
from validator.side_tournament import stages


logger = get_logger(__name__)

# The entry statuses a copy check hold replaces: no review yet (the cascade: the review runs after round 1), or clean. The
# same condition as record_side_answers_copy_check's UPDATE.
HOLDABLE = frozenset({None, "clean"})

ReadObject = Callable[[str], Awaitable[bytes]]


class CopyFileFailed(RuntimeError):
    """One miner's stage file could not be read into the copy check. permanent: the file itself is at fault (not an
    answers file, a row over clean.MAX_ANSWERS_ROW_CHARS, more than clean.MAX_ANSWERS_ROWS rows, or past its time budget)
    and is rejected at once; otherwise (a download or memory failure) the caller retries it a bounded number of times,
    then rejects it. Either way only that file is rejected and the stage's check runs on the others."""

    def __init__(self, hotkey: str, reason: str, permanent: bool):
        super().__init__(f"{hotkey}: {reason}")
        self.hotkey, self.reason, self.permanent = hotkey, reason, permanent


def compact_rows(
    rows: Iterable[dict],
    min_words: int = copy_check.MIN_WORDS,
    question_texts: Mapping[str, str] | None = None,
    rollout_check: bool = False,
    max_rows: int = clean.MAX_ANSWERS_ROWS,
    deadline: float | None = None,
    max_row_chars: int = clean.MAX_ANSWERS_ROW_CHARS,
) -> list[dict]:
    """Only what copy_check reads, rows streamed: per row long enough to be compared its id and MinHash signature (with
    its question's shingles left out, as find_copy_pairs does) and, for the rollout check, its plain signature. No
    completion text is kept: memory is about 1 KiB per row (2 KiB with rollouts), at most max_rows rows, and a row's
    signature works on a bounded buffer (copy_check._SIGNATURE_CHUNK). clean.AnswersFormatError for more than max_rows
    rows or a completion over max_row_chars (checked before it is signed; a scan.RowsFile already refuses such a row
    while reading it); clean.AnswersTooSlow past deadline (time.monotonic())."""
    skip = copy_check.QuestionSkip(question_texts)
    out: list[dict] = []
    for index, row in enumerate(rows):
        if index >= max_rows:
            raise clean.AnswersFormatError(f"the cleaned file {clean.too_many_rows_reason(max_rows)}")
        if deadline is not None and time.monotonic() > deadline:
            raise clean.AnswersTooSlow(f"the copy check passed the file's time budget after {index} rows")
        text = row.get("completion") or ""
        if len(text) > max_row_chars:
            raise clean.AnswersFormatError(f"the cleaned file {clean.row_too_long_reason(max_row_chars)}")
        if len(copy_check.normalise(text)) < min_words:
            continue
        qid = str(row["id"])
        item = {"id": row["id"], "sig": copy_check.signature(text, min_words, skip(qid))}
        if rollout_check:
            item["rollout_sig"] = copy_check.signature(text)
        if item["sig"] is None and item.get("rollout_sig") is None:
            continue
        out.append(item)
    return out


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


LoadAnswers = Callable[[str], Awaitable[Iterable[dict]]]  # hotkey -> that miner's cleaned answers of the stage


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
    file_budget_s: float | None = None,
) -> dict[str, str] | None:
    """One stage's copy check (cascade), before round 1. entries: the live side_submissions rows; stage_rows: the
    stage's side_submission_answers rows. Checks the miners whose entry is not excluded and whose stage file is cleaned
    and scanned and not rejected; stores the result on the stage rows and holds the flagged entries (only where the
    entry has no status yet or a clean one, HOLDABLE). Returns the holds placed (hotkey -> reason), None when the stage's
    check already ran or there is nobody to check. question_texts (question id -> text) keeps honest restatements of a
    question from matching. load_rollout_chunks is read for maths only. file_budget_s bounds the time spent on one
    miner's file. CopyFileFailed when one miner's file cannot be read into the check (the caller rejects or retries that
    file); other errors (rollouts or the database) raise as they are (retried next cycle)."""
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
    rollout_check = bool(cfg.rollout_check and load_rollout_chunks is not None)
    for hotkey in checked:
        deadline = time.monotonic() + file_budget_s if file_budget_s is not None else None
        try:
            rows = await load_answers(hotkey)  # a list, or a scan.RowsFile streamed from disk
            answers[hotkey] = await asyncio.to_thread(
                compact_rows, rows, cfg.min_words, question_texts, rollout_check, deadline=deadline
            )
        except clean.AnswersFormatError as e:  # AnswersTooSlow too: the file's own fault
            raise CopyFileFailed(hotkey, str(e), permanent=True) from e
        except Exception as e:  # noqa: BLE001 - a download or memory failure: retried a bounded number of times
            raise CopyFileFailed(hotkey, f"{type(e).__name__}: {e}", permanent=False) from e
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

    applied = {h: r for h, r in holds.items() if status.get(h) in HOLDABLE}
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
                when="before round 1",  # the entry is held: the command without --round resolves it
            )
        else:
            logger.warning(
                f"Side tournament {tournament_id}: the {stage.value} copy check flagged {hotkey} ({reason}) but it is "
                f"already {status.get(hotkey)}; the status is kept, the flag is in copy_check"
            )
    logger.info(f"Side tournament {tournament_id}: {stage.value} copy check done, {len(pairs)} pair flags, {len(holds)} held")
    return applied

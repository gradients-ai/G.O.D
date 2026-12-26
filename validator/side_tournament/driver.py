"""Driver of the affine answers side tournament (TournamentType.AFFINE_ANSWERS): one periodic cycle advances every active side
tournament by one step. The stage is derived from the database on every call, never from memory, so a cycle can run every few
minutes and again after a validator restart, and a step that already happened does nothing.

Stages, in order (what in the database says the stage is done):

  enrol        before the deadline (tournament created_at + SIDE_ENROL_WINDOW_HOURS): enrol.enrol_side_tournament commits each
               entrant's hash. A pending tournament is activated first.            done: the deadline has passed
  reveal       reveal.reveal_side_tournament fetches every committed answers file.  done: every submission is revealed or
               An entrant not revealed SIDE_REVEAL_GRACE_HOURS after the deadline is rejected.            rejected
  pool         pool.draw_pool with a seed made only now, after the last reveal.     done: side_pool has rows
  clean        clean.clean_answers, then reveal.upload_cleaned_answers.             done: side_submissions.cleaned_at
  scan         scan.py n-gram stage here, the embedding stage through run_embedding_scan_job (a GPU pod, embed_job.py).
                                                                                    done: side_submissions.scanned_at
  review       review.review_side_submissions; a miner under review is held, the others go on.  done: code_review resolved
  copy check   copy_stage.run_copy_check once, after the review: the later commit of a copying pair (both on a tie) and a miner
               copying public rollouts is held like a review hold (needs_review). done: side_submissions.copy_checked_at
  R1, R2, R3   rounds.create_side_round_task (R2 and R3 with the advancers of the round before) -> wait for the round's
               trainings and evaluations -> evals.collect_round_evals.    done: the round's task and its side_evals rows
  cut          extensions.round_cut before the next round (or the final) starts: 8 -> 4 -> 1. An undecided cut adds 500
               reserve questions per cycle (planned, then evaluated) until decided.  done: the cut is decided or by mean
  final        final.run_final_step each cycle with [R3 winner, runner-up] until it returns True; then the tournament completes.
               SIDE_FINAL_STAGE_HOURS after R3's evals were stored it is no longer called: the tournament needs an operator.
Round tasks go through the normal task evaluation of the lifecycle (their per-question losses are what collect_round_evals
reads), so lifecycle is deliberately not told to skip them.

A miner that fails a stage drops out (rejected with a reason) or is held; it never blocks the others. The rows_dropped_*
columns of side_submissions are written after clean (pool, clean) and scan (scan).
"""

import asyncio
import json
import os
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from uuid import UUID

import validator.db.sql.side_tournament as side_sql
import validator.db.sql.tasks as task_sql
import validator.db.sql.tournaments as tournament_sql
import validator.infrastructure.service_constants as service_cst
from core.logging import LogContext
from core.logging import get_logger
from core.models.tournament_models import TournamentType
from validator.app.config import Config
from validator.db.database import PSQLDB
from validator.infrastructure.minio_client import async_minio_client
from validator.side_tournament import advance
from validator.side_tournament import clean
from validator.side_tournament import copy_stage
from validator.side_tournament import embed_job
from validator.side_tournament import enrol
from validator.side_tournament import evals
from validator.side_tournament import extensions
from validator.side_tournament import pool
from validator.side_tournament import reveal
from validator.side_tournament import review
from validator.side_tournament import rounds
from validator.side_tournament import scan
from validator.tournament.models import RoundStatus
from validator.tournament.models import TournamentStatus
from validator.tournament.models import TrainingStatus
from validator.tournament.models import generate_round_id
from validator.tournament.notifications import send_to_discord


logger = get_logger(__name__)

_OPERATOR_ALERTED: set[str] = set()  # process-local: a restart alerts again, which is fine for a stuck final

# Off by default: merging this changes nothing in prod until the variable is set to "true".
SIDE_TOURNAMENT_ENABLED_ENV = "SIDE_TOURNAMENT_ENABLED"

# --- Tunables. Every one is an open decision; the value is the plan's default. ---------------------------------------------
SIDE_CYCLE_INTERVAL_SECONDS = 300  # D11 default, waits on WanderingWeights
SIDE_ENROL_WINDOW_HOURS = 72.0  # D11 default, waits on WanderingWeights: the deadline is created_at + this
SIDE_REVEAL_GRACE_HOURS = (
    12.0  # D11 default, waits on WanderingWeights: an entrant not revealed this long after the deadline is out
)
SIDE_STAGE_GRACE_HOURS = (
    6.0  # D11 default, waits on WanderingWeights: a miner not cleaned and scanned this long after the draw is out
)
SIDE_REVIEW_HOLD_HOURS = 0.0  # D11 default, waits on WanderingWeights: how long round 1 waits, after the draw, for a held review
SIDE_FINAL_STAGE_HOURS = 12.0  # D11 default, waits on WanderingWeights: run_final_step is not called past this after R3's evals
# Whether an undecided cut may also use the pool's final split once the spare split is used up (extensions.reserve_ids).
# False holds the final split out for the final against the boss; week 1 has no boss and may set it (not wired yet).
SIDE_FINAL_SPLIT_FOR_EXTENSIONS = False
# plan section 2 step 12: R1-R3 here; the final (round SIDE_FINAL_ROUND_NUMBER) is run by final.run_final_step
SIDE_ROUND_NUMBERS = tuple(n for n in rounds.SIDE_ROUND_NUMBERS if n != evals.SIDE_FINAL_ROUND_NUMBER)
SIDE_REVIEW_PASS = review.ALLOWED
SIDE_REVIEW_EXCLUDED = review.EXCLUDED

_TRAINING_DONE = frozenset({TrainingStatus.SUCCESS.value, TrainingStatus.FAILURE.value})
_EVALUATION_DONE = frozenset({"success", "failure"})


def side_tournament_enabled() -> bool:
    return os.getenv(SIDE_TOURNAMENT_ENABLED_ENV, "false").strip().lower() in ("1", "true", "yes", "on")


class EmbeddingScanUnavailable(RuntimeError):
    """The embedding half of the smuggling scan cannot run here. The miner stays unscanned (fail closed), never unchecked."""


@dataclass
class PoolSource:
    """The Affine build the pool is drawn from: every candidate question with its gold answer, and the train file's ids."""

    build_id: int
    candidates: list[pool.Candidate]
    train_ids: set[str]


# --- Injectable edges: the parts that need the network, a GPU or the bucket. Tests replace them. ----------------------------


async def _fetch_build(config: Config, build_id: int | None):
    from validator.infrastructure.content_service import call_content_service
    from validator.tasks.datasets.affine_grpo_data import parse_affine_grpo_build

    if build_id is None:
        response = await call_content_service(service_cst.GET_AFFINE_GRPO_DATA_ENDPOINT, config.keypair)
    else:
        response = await call_content_service(
            service_cst.GET_AFFINE_GRPO_PINNED_DATA_ENDPOINT, config.keypair, params={"build_id": build_id}
        )
    return parse_affine_grpo_build(response)


async def load_rollout_chunks(
    config: Config, build_id: int, ids: set[str], chunk_rows: int = 500
) -> Iterator[dict[str, list[str]]]:
    """The public rollouts (the train file's "rollouts" column, a list of {output, reward, round}) of the question ids in `ids`,
    as an iterator of {question id: [output, ...]} dicts of at most chunk_rows ids each, read from the memory-mapped train file
    a slice at a time, so the whole column is never held. The build is the pool's pinned one."""
    from validator.side_tournament.round_test_set import question_id
    from validator.tasks.datasets.preparation import download_and_load_dataset
    from validator.tasks.models import FileFormat

    build = await _fetch_build(config, build_id)
    train_ds = await download_and_load_dataset(build.train_s3_url, FileFormat.S3, expected_sha256=build.train_sha256)

    def chunks() -> Iterator[dict[str, list[str]]]:
        out: dict[str, list[str]] = {}
        for start in range(0, len(train_ds), 1000):
            batch = train_ds[start : start + 1000]
            for extra, rollouts in zip(batch["extra"], batch["rollouts"], strict=True):
                qid = question_id(extra)
                if qid is None or qid not in ids:
                    continue
                if isinstance(rollouts, str):
                    try:
                        rollouts = json.loads(rollouts)
                    except json.JSONDecodeError:
                        continue
                texts = [str(r["output"]) for r in rollouts or [] if isinstance(r, dict) and r.get("output")]
                if texts:
                    out.setdefault(qid, []).extend(texts)
                if len(out) >= chunk_rows:
                    yield out
                    out = {}
        if out:
            yield out

    return chunks()


async def load_pool_source(config: Config, build_id: int | None = None) -> PoolSource:
    """The latest Affine build (or build_id) with its train and test rows (D1 default: draw from train plus the eligible test
    pool). The pool and the round tasks must come from the same build; rounds.create_side_round_task refuses a task whose
    build differs, so a build that moved on between the draw and round 1 holds the tournament (retried each cycle)."""
    from validator.side_tournament.round_test_set import extra_dict
    from validator.side_tournament.round_test_set import question_id
    from validator.tasks.datasets.preparation import download_and_load_dataset
    from validator.tasks.models import FileFormat

    build = await _fetch_build(config, build_id)
    train_ds = await download_and_load_dataset(build.train_s3_url, FileFormat.S3, expected_sha256=build.train_sha256)
    test_ds = await download_and_load_dataset(build.test_s3_url, FileFormat.S3, expected_sha256=build.test_sha256)
    candidates: dict[str, pool.Candidate] = {}
    train_ids: set[str] = set()
    for name, ds in (("test", test_ds), ("train", train_ds)):
        for prompt, extra in zip(ds["prompt"], ds["extra"], strict=True):
            qid = question_id(extra)
            if qid is None:
                continue
            if name == "train":
                train_ids.add(qid)
            if qid not in candidates:
                answer = extra_dict(extra).get("answer", "")
                candidates[qid] = pool.Candidate(id=qid, prompt=str(prompt), answer=str(answer))
    return PoolSource(build_id=build.build_id, candidates=list(candidates.values()), train_ids=train_ids)


async def pin_build(config: Config, build_id: int) -> None:
    """Pin the pool's Affine build on the content service so retention keeps it for the round tasks (idempotent). The pin
    is not released when the tournament ends yet: an operator unpins it (AFFINE_GRPO_UNPIN_ENDPOINT)."""
    from validator.infrastructure.content_service import post_content_service

    await post_content_service(service_cst.AFFINE_GRPO_PIN_ENDPOINT.format(build_id=build_id), config.keypair)


async def load_extension_records(config: Config, build_id: int, task, question_ids: list[str]) -> list[dict]:
    """The test records of an extension's questions, cut from the pool's build and written as prep writes a round task's
    test file (round_test_set.question_rows, the task's GRPO columns, change_to_json_format)."""
    from validator.side_tournament.round_test_set import question_rows
    from validator.tasks.datasets.preparation import change_to_json_format
    from validator.tasks.datasets.preparation import columns_for_split
    from validator.tasks.datasets.preparation import download_and_load_dataset
    from validator.tasks.datasets.preparation import pick_columns_to_sample
    from validator.tasks.datasets.preparation import standardize_grpo_column_names
    from validator.tasks.models import FileFormat

    build = await _fetch_build(config, build_id)
    train_ds = await download_and_load_dataset(build.train_s3_url, FileFormat.S3, expected_sha256=build.train_sha256)
    test_ds = await download_and_load_dataset(build.test_s3_url, FileFormat.S3, expected_sha256=build.test_sha256)
    rows = standardize_grpo_column_names(question_rows(train_ds, test_ds, set(question_ids), "extension questions"), task)
    return change_to_json_format(rows, columns_for_split(task, pick_columns_to_sample(task, rows), rows), task)


async def read_object(object_key: str) -> bytes:
    with tempfile.TemporaryDirectory() as scratch:
        path = os.path.join(scratch, "object")
        await async_minio_client.download_file(service_cst.BUCKET_NAME, object_key, path)
        with open(path, "rb") as f:
            return f.read()


async def run_embedding_scan_job(
    tournament_id: str, hotkey: str, rows: list[dict], pool_questions: list[dict], psql_db: PSQLDB | None = None
) -> list[str]:
    """Ids of rows whose chunks embed near a pool question (stage 2 of the scan). rows are the n-gram survivors,
    pool_questions a list of {"id", "question"}.

    Runs ops/tools/side_tournament/scan_embed.py as a pod on the GRPO evaluator image, holding an eval GPU reservation
    (embed_job.py). Any failure (no capacity, pod error, unusable result) raises EmbeddingScanUnavailable: the miner stays
    unscanned, is retried next cycle and, after SIDE_STAGE_GRACE_HOURS, is dropped from the tournament. Fails closed."""
    if psql_db is None:
        raise EmbeddingScanUnavailable("no database for the embedding scan ledger")
    try:
        return await embed_job.run_embedding_scan(tournament_id, hotkey, rows, pool_questions, psql_db)
    except embed_job.EmbedJobError as e:
        raise EmbeddingScanUnavailable(str(e)) from e


# --- Helpers ---------------------------------------------------------------------------------------------------------


def _utc(value: datetime) -> datetime:
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def enrol_deadline(created_at: datetime) -> datetime:
    return _utc(created_at) + timedelta(hours=SIDE_ENROL_WINDOW_HOURS)


def _live(submissions: list[dict]) -> list[dict]:
    return [s for s in submissions if not s.get("rejected_at")]


class _Run:
    """What one step loads at most once: the pool source and the n-gram index."""

    def __init__(self, tournament_id: str, config: Config):
        self.tournament_id = tournament_id
        self.config = config
        self.db = config.psql_db
        self._source: PoolSource | None = None
        self._index: scan.PoolIndex | None = None
        self.pool_rows: list[dict] = []

    async def source(self) -> PoolSource:
        if self._source is None:
            build_ids = {row["build_id"] for row in self.pool_rows}
            self._source = await load_pool_source(self.config, next(iter(build_ids)) if len(build_ids) == 1 else None)
        return self._source

    async def rollout_chunks(self, ids: set[str]) -> Iterator[dict[str, list[str]]]:
        """The public rollouts of these question ids, from the pool's build (see load_rollout_chunks)."""
        build_ids = {row["build_id"] for row in self.pool_rows}
        return await load_rollout_chunks(self.config, next(iter(build_ids)), ids)

    async def index(self) -> scan.PoolIndex:
        if self._index is None:
            source = await self.source()
            ids = {row["question_id"] for row in self.pool_rows}
            self._index = scan.PoolIndex.build((c.prompt, c.answer) for c in source.candidates if c.id in ids)
        return self._index


# --- Stages ----------------------------------------------------------------------------------------------------------------


async def _reveal_stage(run: _Run, deadline: datetime, now: datetime) -> list[dict]:
    """Reveal what is left; reject what is still unrevealed after the grace. Returns the submissions as they stand."""
    tid = run.tournament_id
    submissions = await side_sql.get_side_submissions(tid, run.db)
    if any(not s.get("revealed_at") and not s.get("rejected_at") for s in submissions):
        await reveal.reveal_side_tournament(tid, run.db, deadline, now)
        submissions = await side_sql.get_side_submissions(tid, run.db)
    if now >= deadline + timedelta(hours=SIDE_REVEAL_GRACE_HOURS):
        for s in submissions:
            if not s.get("revealed_at") and not s.get("rejected_at"):
                logger.warning(f"Rejecting {s['hotkey']} in {tid}: answers not revealed within {SIDE_REVEAL_GRACE_HOURS} h")
                await side_sql.mark_side_submission_rejected(tid, s["hotkey"], "answers not revealed in time", run.db)
        submissions = await side_sql.get_side_submissions(tid, run.db)
    return submissions


async def _draw_pool(run: _Run) -> bool:
    """Draw and store the pool; the seed is made here, after the last reveal. False when it cannot be drawn now."""
    tid = run.tournament_id
    try:
        source = await load_pool_source(run.config, None)
        await pin_build(run.config, source.build_id)
        seed = pool.derive_seed(pool.make_seed(), tid)
        splits = pool.draw_pool(source.candidates, seed)
    except Exception as e:  # noqa: BLE001 - content service down, too few questions: retried next cycle
        logger.error(f"Side tournament {tid}: the pool cannot be drawn yet: {e}")
        return False
    await side_sql.insert_side_pool(tid, seed, source.build_id, pool.pool_rows(splits), run.db)
    run._source = source
    logger.info(f"Side tournament {tid}: pool drawn from build {source.build_id}, {len(pool.pool_ids(splits))} questions")
    return True


async def _clean_one(run: _Run, submission: dict) -> None:
    tid, hotkey = run.tournament_id, submission["hotkey"]
    source = await run.source()
    answers = clean.parse_answers(await read_object(submission["answers_object_key"]))
    pool_ids = {row["question_id"] for row in run.pool_rows}
    cleaned, report = clean.clean_answers(answers, source.train_ids, pool_ids)
    await reveal.upload_cleaned_answers(tid, hotkey, cleaned, run.db)
    dropped_clean = report.dropped_invalid_schema + report.dropped_unknown_id + report.dropped_blob
    await side_sql.mark_side_submission_cleaned(tid, hotkey, report.dropped_pool, dropped_clean, run.db)
    logger.info(f"Cleaned {hotkey} in {tid}: {report.rows_submitted} rows, {report.cleaned} kept")


async def _scan_one(run: _Run, submission: dict) -> None:
    tid, hotkey = run.tournament_id, submission["hotkey"]
    rows = clean.parse_answers(await read_object(reveal.cleaned_object_key(tid, hotkey)))
    keyed = scan.keyed_rows(rows)  # one key per row: several rows of one question id are judged one by one
    report = scan.scan_ngram(keyed, await run.index(), hotkey)
    dropped = set(report.dropped_ngram_ids)
    survivors = [row for row in keyed if row["id"] not in dropped]
    source = await run.source()
    ids = {row["question_id"] for row in run.pool_rows}
    questions = [{"id": c.id, "question": c.prompt} for c in source.candidates if c.id in ids]
    scan.apply_embed_flags(report, await run_embedding_scan_job(tid, hotkey, survivors, questions, run.db))
    if report.dropped_scan:
        await reveal.upload_cleaned_answers(tid, hotkey, list(scan.keep_rows(rows, report)), run.db)
    await side_sql.mark_side_submission_scanned(tid, hotkey, report.dropped_scan, run.db)
    logger.info(f"Scanned {hotkey} in {tid}: {report.summary(max_examples=0)}")


async def _per_miner(stage: str, run: _Run, submissions: list[dict], step) -> None:
    """Run a stage for each miner; one miner's failure is logged and retried next cycle, never blocking the others."""
    for submission in submissions:
        with LogContext(node_hotkey=submission["hotkey"]):
            try:
                await step(run, submission)
            except Exception as e:  # noqa: BLE001
                logger.warning(f"Side {stage} of {submission['hotkey']} in {run.tournament_id} failed, retrying later: {e}")


def _ready(s: dict) -> bool:
    return bool(s.get("scanned_at")) and s.get("code_review") in SIDE_REVIEW_PASS


async def _prepare_miners(run: _Run, now: datetime) -> list[str] | None:
    """Clean, scan and review the live miners. The hotkeys that play round 1 when it can start now, else None."""
    tid = run.tournament_id
    live = _live(await side_sql.get_side_submissions(tid, run.db))
    await _per_miner("clean", run, [s for s in live if not s.get("cleaned_at")], _clean_one)
    live = _live(await side_sql.get_side_submissions(tid, run.db))
    await _per_miner("scan", run, [s for s in live if s.get("cleaned_at") and not s.get("scanned_at")], _scan_one)
    live = _live(await side_sql.get_side_submissions(tid, run.db))

    drawn_at = _utc(await side_sql.get_side_pool_drawn_at(tid, run.db) or now)
    if now >= drawn_at + timedelta(hours=SIDE_STAGE_GRACE_HOURS):
        for s in live:
            if not s.get("scanned_at"):
                logger.warning(f"Rejecting {s['hotkey']} in {tid}: cleaning and scan did not finish in time")
                await side_sql.mark_side_submission_rejected(tid, s["hotkey"], "cleaning and scan did not finish in time", run.db)
        live = _live(await side_sql.get_side_submissions(tid, run.db))
    elif any(not s.get("scanned_at") for s in live):
        return None

    if any(s.get("scanned_at") for s in live):
        await review.review_side_submissions(tid, run.db, run.config.discord_url)
        live = _live(await side_sql.get_side_submissions(tid, run.db))
        if not copy_stage.already_run(live):
            try:
                await copy_stage.run_copy_check(tid, live, run.db, read_object, run.rollout_chunks, run.config.discord_url)
            except Exception as e:  # noqa: BLE001 - answers or rollouts unreadable: nobody plays unchecked, retried next cycle
                logger.warning(f"Side tournament {tid}: the copy check could not run, retrying later: {e}")
                return None
            live = _live(await side_sql.get_side_submissions(tid, run.db))
    held = [s for s in live if s.get("scanned_at") and s.get("code_review") not in SIDE_REVIEW_PASS | SIDE_REVIEW_EXCLUDED]
    if held and now < drawn_at + timedelta(hours=SIDE_REVIEW_HOLD_HOURS):
        return None
    for s in held:
        logger.warning(f"Side tournament {tid}: {s['hotkey']} is held in code review ({s.get('code_review')}); not in round 1")
    return [s["hotkey"] for s in live if _ready(s)]


async def _round_task_id(tid: str, round_number: int, db) -> str | None:
    tasks = await tournament_sql.get_tournament_tasks(generate_round_id(tid, round_number), db)
    return str(tasks[0].task_id) if tasks else None


async def _round_settled(task_id: str, db) -> bool:
    """Every player's training is over and every successful one has a finished evaluation."""
    trainings = await tournament_sql.get_training_status_for_task(task_id, db)
    if not trainings or any(status not in _TRAINING_DONE for status in trainings.values()):
        return False
    succeeded = {hotkey for hotkey, status in trainings.items() if status == TrainingStatus.SUCCESS.value}
    done = {
        row["hotkey"]
        for row in await task_sql.get_task_evaluation_rows(UUID(task_id), db)
        if row["evaluation_status"] in _EVALUATION_DONE
    }
    return succeeded <= done


async def _round_cut(run: _Run, round_number: int) -> advance.CutResult | None:
    """The round's settled cut, or None while an extension of it is planned or evaluated (extensions.round_cut)."""
    task_id = await _round_task_id(run.tournament_id, round_number, run.db)
    return await extensions.round_cut(
        run.tournament_id,
        round_number,
        task_id,
        run.config,
        load_records=load_extension_records,
        final_split_available=SIDE_FINAL_SPLIT_FOR_EXTENSIONS,
    )


async def _start_round(run: _Run, round_number: int, hotkeys: list[str]) -> str:
    tid = run.tournament_id
    try:
        created = await rounds.create_side_round_task(tid, round_number, hotkeys, run.config)
    except rounds.SideRoundError as e:
        logger.error(f"Side tournament {tid}: round {round_number} cannot be created yet: {e}")
        return f"round{round_number}-hold"
    # Each player's own cleaned answers; upload_cleaned_answers set them on the tasks that existed at clean time (none).
    for hotkey in created.players:
        url = async_minio_client.get_public_url(service_cst.BUCKET_NAME, reveal.cleaned_object_key(tid, hotkey))
        await task_sql.set_answers_url(str(created.task.task_id), hotkey, url, run.db)
    await tournament_sql.update_round_status(created.round_id, RoundStatus.ACTIVE, run.db)
    return f"round{round_number}-created"


async def _rounds_and_final(run: _Run, r1_hotkeys: list[str] | None, final_step, now: datetime) -> str:
    tid, db = run.tournament_id, run.db
    for n in SIDE_ROUND_NUMBERS:
        task_id = await _round_task_id(tid, n, db)
        if task_id is None:
            if n == 1:
                hotkeys = r1_hotkeys
            else:
                cut = await _round_cut(run, n - 1)
                if cut is None:
                    return f"round{n - 1}-extension"
                hotkeys = cut.advanced
            if not hotkeys:
                logger.error(f"Side tournament {tid}: nobody to play round {n}")
                return f"round{n}-empty"
            return await _start_round(run, n, hotkeys)
        if not await side_sql.get_side_evals(tid, n, db):
            if not await _round_settled(task_id, db):
                return f"round{n}-training"
            try:
                await evals.collect_round_evals(tid, n, db)
            except evals.SideEvalError as e:
                logger.error(f"Side tournament {tid}: round {n} evals cannot be collected: {e}")
                return f"round{n}-hold"
            await tournament_sql.update_round_status(generate_round_id(tid, n), RoundStatus.COMPLETED, db)
            return f"round{n}-evals"
    last = SIDE_ROUND_NUMBERS[-1]
    cut = await _round_cut(run, last)
    if cut is None:
        return f"round{last}-extension"
    # run_final_step takes the round 3 placings, best first: [winner, runner-up]; the runner-up is 2nd by mean (cut.runner_up).
    finalists = cut.advanced[:1] + ([cut.runner_up] if cut.advanced and cut.runner_up else [])
    if not finalists:
        logger.error(f"Side tournament {tid}: nobody reached the final")
        return "final-empty"
    # The final's clock starts when round 3's last eval set (its last extension, if any) was first stored.
    started = await side_sql.get_side_round_evaluated_at(tid, await extensions.last_eval_key(tid, last, db), db)
    if started is not None and now > _utc(started) + timedelta(hours=SIDE_FINAL_STAGE_HOURS):
        # run_final_step retries failed training, evals and gates for ever: past the deadline an operator takes over.
        message = (
            f"Side tournament {tid}: the final has not finished {SIDE_FINAL_STAGE_HOURS} h after round 3; it needs an operator"
        )
        logger.error(message)
        if tid not in _OPERATOR_ALERTED and run.config.discord_url:
            _OPERATOR_ALERTED.add(tid)
            try:
                await send_to_discord(run.config.discord_url, message)
            except Exception as e:  # noqa: BLE001 - the log line is the record
                logger.error(f"Failed to send the side final alert: {e}")
        return "final-needs-operator"
    if await final_step(tid, finalists, run.config):
        await tournament_sql.update_tournament_status(tid, TournamentStatus.COMPLETED.value, db)
        return "completed"
    return "final"


async def run_side_tournament_step(tournament_id: str, config: Config, now: datetime | None = None) -> str:
    """Advance one side tournament by one step; returns the stage it worked on (for logs and tests)."""
    from validator.side_tournament.final import (
        run_final_step,  # written separately; imported late so this module loads without it
    )

    now = _utc(now or datetime.now(timezone.utc))
    db = config.psql_db
    tournament = await tournament_sql.get_tournament(tournament_id, db)
    if tournament is None or tournament.tournament_type != TournamentType.AFFINE_ANSWERS:
        return "skipped"
    if tournament.status == TournamentStatus.PENDING:
        await tournament_sql.activate_pending_tournament(tournament_id, db)
    elif tournament.status != TournamentStatus.ACTIVE:
        return "skipped"
    deadline = enrol_deadline(tournament.created_at)
    if now < deadline:
        await enrol.enrol_side_tournament(tournament_id, config, db, deadline, now)
        return "enrol"

    run = _Run(tournament_id, config)
    submissions = await _reveal_stage(run, deadline, now)
    if any(not s.get("revealed_at") and not s.get("rejected_at") for s in submissions):
        return "reveal"
    if not _live(submissions):
        logger.warning(f"Side tournament {tournament_id} has no entrant left; completing it")
        await tournament_sql.update_tournament_status(tournament_id, TournamentStatus.COMPLETED.value, db)
        return "empty"

    run.pool_rows = await side_sql.get_side_pool(tournament_id, db)
    if not run.pool_rows:
        if not await _draw_pool(run):
            return "pool-hold"
        return "pool"

    r1_hotkeys: list[str] | None = None
    if await _round_task_id(tournament_id, 1, db) is None:
        r1_hotkeys = await _prepare_miners(run, now)
        if r1_hotkeys is None:
            return "prepare"
        if not r1_hotkeys:
            logger.warning(f"Side tournament {tournament_id}: no miner is ready for round 1; completing it")
            await tournament_sql.update_tournament_status(tournament_id, TournamentStatus.COMPLETED.value, db)
            return "empty"
    return await _rounds_and_final(run, r1_hotkeys, run_final_step, now)


async def run_side_tournament_cycle(config: Config) -> None:
    """One pass over every pending or active side tournament. One tournament raising does not stop the others."""
    for status in (TournamentStatus.PENDING, TournamentStatus.ACTIVE):
        for tournament in await tournament_sql.get_tournaments_with_status(status, config.psql_db):
            if tournament.tournament_type != TournamentType.AFFINE_ANSWERS:
                continue
            with LogContext(tournament_id=tournament.tournament_id):
                try:
                    stage = await run_side_tournament_step(tournament.tournament_id, config)
                    logger.info(f"Side tournament {tournament.tournament_id}: {stage}")
                except Exception as e:  # noqa: BLE001
                    logger.error(f"Side tournament {tournament.tournament_id} step failed: {e}", exc_info=True)


async def process_side_tournaments(config: Config) -> None:
    """The validator's loop: runs run_side_tournament_cycle every SIDE_CYCLE_INTERVAL_SECONDS. Does nothing, and keeps
    sleeping, while SIDE_TOURNAMENT_ENABLED is not true (checked each pass)."""
    while True:
        try:
            if side_tournament_enabled():
                await run_side_tournament_cycle(config)
        except Exception as e:  # noqa: BLE001
            logger.error(f"Error in the side tournament cycle: {e}", exc_info=True)
        finally:
            await asyncio.sleep(SIDE_CYCLE_INTERVAL_SECONDS)

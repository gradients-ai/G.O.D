"""Driver of the Cascade tournament (TournamentType.CASCADE): one periodic cycle advances every
active side tournament by one step. The stage is derived from the database on every call, never from memory, so a cycle can
run every few minutes and again after a validator restart, and a step that already happened does nothing.

The cascade (stages.py, decisions of 2027-01-01 and 2027-01-02): round 1 IF (every entrant, no cap), round 2 maths
(round 1's top 9), the code round (the final, round 4: round 2's top 3). Every entrant submits once, before round 1: one
repo (script) at one commit, whose answers/<stage>/*.json are its answers (repo_answers.py; one side_submission_answers
row per stage that has files). The cheap checks (clean, scan, copy check) run on every entry before round 1; the Claude
code review runs after round 1, on its top 9 only. No boss plays a round: the code round's winner meets the boss's
stored benchmark scores (the crown, final.py). Relay: every player of a round starts from the same start model, the
previous round's winner (side_round_results).

Stages, in order (what in the database says the stage is done; the returned names are for logs and tests):

  enrol        before the deadline (tournament created_at + SIDE_ENROL_WINDOW_HOURS): enrol.enrol_side_tournament records each
               entrant's repo and commit. A pending tournament is activated first.        done: the deadline has passed
  reveal       reveal.reveal_entry_answers per entrant: its repo at its commit, each stage's files checked and stored. An
               entrant whose repo is still unreadable SIDE_REVEAL_GRACE_HOURS after the deadline is rejected.
                                                                      done: every live entrant's repo read (revealed_at)
  pool         one pool per stage (pool.draw_stage_pool), each with its own seed from one secret made only now, after the
               last reveal. The source of a stage's questions is load_stage_source.    done: side_pool has every stage's rows
  clean, scan  per stage file: clean.clean_answers against the stage's pool (answers are never graded; a row keeps the
               miner's own "score" when it gave a number), then the n-gram scan on the stage's own
               index (scan.build_stage_index, scan.STAGE_SCAN), the crown benchmarks' n-gram scan (contamination.scan_rows) and
               the embedding scan on the stage's own ledger shard
               (embed_job.SCAN_SHARDS). Files run SIDE_PREP_CONCURRENCY at a time, streamed from disk (the runner
               never holds a file's rows); a file over clean.MAX_ANSWERS_ROWS, or whose clean or scan passes
               SIDE_ANSWERS_FILE_BUDGET_SECONDS, is rejected with the reason. A stage file not cleaned and scanned
               SIDE_STAGE_GRACE_HOURS after the draw is rejected, and none is started after it (fail closed: the entrant
               plays without it).                                               done: side_submission_answers.scanned_at
  copy check   copy_stage.run_stage_copy_check once per stage, with the stage's constants, on that stage's checked files;
               a copier is held (code_review needs_review) until an operator resolves it. Then
               contamination.apply_benchmark_holds: an entry with heavy crown benchmark matches (answers rows or repo
               files) is held the same way.
  roster       round 1 is created only when the roster is complete (_roster_complete): every stage file is settled and
               every live entrant is ready, excluded, or held past SIDE_REVIEW_HOLD_HOURS after the draw.
  r1           start model stored (side_sql.start_side_round) -> round task (rounds.create_side_round_task, every ready
               entrant from the start model, each with its IF answers file; 2 x H100, 1 h) -> trainings and evaluations ->
               evals.collect_round_evals -> terms (r1-terms: round_terms.run_terms_step, every player's 450 MCQ items,
               no cap) -> cut (round_cut.round_cut on the round scores, the mean over 750 questions: top 9) -> review
               (_review_field: the code review of round 1's top 9, review.review_side_submissions and
               review.review_side_stages for those hotkeys; a caught one is replaced by the next in the ranking, reviewed
               too, until 9 are clean or round 1 is exhausted; a held one waits SIDE_REVIEW_HOLD_HOURS after round 1's
               evals) -> publish (_publish_round: winner = the first in the ranking whose repo is full weights,
               advancers = the reviewed field).        done: side_round_results.published_at
               Then, beside the later rounds, one step per cycle of the round 1 winner's rule-cost audit
               (_rule_cost_audit: round_terms.run_rule_cost_step), information only: never a score, never waited on.
  r2           the same for round 1's reviewed field (2 x H100, 2 h; r2-terms: the held-out IF accuracy of up to 9), cut to
               the top 3 (already reviewed: nobody new).
  final        final.run_final_step each cycle with round 2's three advancers, from round 2's published start for the next
               round, until it returns True; then the tournament completes. It is never stopped for time: past
               final_stage_hours() after round 2 was published the operators are alerted once and the final keeps
               running; an operator may conclude or fail it (ops/tools/side_tournament/final_operator.py) only while
               no benchmark run of it is live (final.live_benchmark_runs); a verdict it records completes the
               tournament.
A round's score is one number (score_terms.py): round 1 the mean over its 750 questions (the IF test's 300 and the 450 MCQ
items, each counting 1), round 2 and the final their stage's test score plus fixed weights times held-out accuracies. The
terms of every player of the round are evaluated and stored before its cut (round_terms), and the cut, the winner and the
final's challenger all rank by that score alone (advance.rank: ties by the test mean, then a draw seeded by the stage
pool's seed). No paired test, no extra questions, no pass/fail regression check.
Round tasks go through the normal task evaluation of the lifecycle (their per-question losses are what collect_round_evals
reads), so lifecycle is deliberately not told to skip them.

A miner that fails a stage drops out (rejected with a reason), plays without that stage's answers, or is held; it never
blocks the others.
"""

import asyncio
import dataclasses
import json
import math
import os
import tempfile
import time
from collections.abc import Collection
from collections.abc import Iterable
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from uuid import UUID

from huggingface_hub import HfApi
from huggingface_hub.errors import RepositoryNotFoundError

import validator.db.sql.side_tournament as side_sql
import validator.db.sql.tasks as task_sql
import validator.db.sql.tournaments as tournament_sql
import validator.infrastructure.service_constants as service_cst
from core.constants.credentials import HUGGINGFACE_TOKEN
from core.constants.credentials import RAYONLABS_HF_USERNAME
from core.logging import LogContext
from core.logging import get_logger
from core.models.tournament_models import TournamentType
from validator.app.config import Config
from validator.db.database import PSQLDB
from validator.infrastructure.minio_client import async_minio_client
from validator.scoring.constants import EMISSION_BURN_HOTKEY
from validator.side_tournament import advance
from validator.side_tournament import clean
from validator.side_tournament import contamination
from validator.side_tournament import copy_stage
from validator.side_tournament import embed_job
from validator.side_tournament import enrol
from validator.side_tournament import evals
from validator.side_tournament import gates
from validator.side_tournament import pool
from validator.side_tournament import prep_worker
from validator.side_tournament import publish
from validator.side_tournament import reveal
from validator.side_tournament import review
from validator.side_tournament import round_cut
from validator.side_tournament import round_terms
from validator.side_tournament import rounds
from validator.side_tournament import scan
from validator.side_tournament import stage_rules
from validator.side_tournament import stages
from validator.tasks.quant_input_repo import full_model_rejection
from validator.tournament.models import RoundStatus
from validator.tournament.models import TournamentStatus
from validator.tournament.models import TrainingStatus
from validator.tournament.models import generate_round_id
from validator.tournament.notifications import send_to_discord


logger = get_logger(__name__)

_OPERATOR_ALERTED: set[str] = set()  # process-local: a restart alerts again, which is fine for a slow final
_POOL_HOLD_ALERTED: set[str] = set()  # tournaments whose pool hold on a set too small was alerted (process-local)

# Off by default: merging this changes nothing in prod until the variable is set to "true".
SIDE_TOURNAMENT_ENABLED_ENV = "SIDE_TOURNAMENT_ENABLED"

# --- Tunables. Every one is an open decision; the value is the plan's default. ---------------------------------------------
SIDE_CYCLE_INTERVAL_SECONDS = 300  # D11 default, waits on WanderingWeights
SIDE_ENROL_WINDOW_HOURS = 72.0  # D11 default, waits on WanderingWeights: the deadline is created_at + this
SIDE_REVEAL_GRACE_HOURS = (
    12.0  # D11 default, waits on WanderingWeights: an entrant whose repo is unread this long after the deadline is out
)
SIDE_STAGE_GRACE_HOURS = (
    6.0  # D11 default, waits on WanderingWeights: a stage file not cleaned and scanned this long after the draw is rejected
)
# Decision Q7 default (6 h), waits on WanderingWeights: round 1 waits this long after the draw for a copy check hold, and
# round 2 this long after round 1's evals for a held code review (the held miner is then replaced by the next).
SIDE_REVIEW_HOLD_HOURS = review.Q7_REVIEW_HOLD_HOURS
# One stage file's clean, and its scan, each stop after this long: the file is then rejected with a reason
# (clean.AnswersTooSlow), never retried. With clean.MAX_ANSWERS_ROWS it bounds what one entrant's file can cost.
SIDE_ANSWERS_FILE_BUDGET_SECONDS = float(os.getenv("SIDE_ANSWERS_FILE_BUDGET_SECONDS", "5400"))
# Stage files cleaned (or scanned) at once: a slow file does not hold up the others.
SIDE_PREP_CONCURRENCY = max(1, int(os.getenv("SIDE_PREP_CONCURRENCY", "4")))
# Bounded retries of one stage file (process-local counts, as the Lium failure counts): a file the copy check could not
# read this many times is rejected with the reason. Only that file: the stage's check and round 1 go on with the others.
SIDE_FILE_ATTEMPTS = 3
_COPY_FILE_FAILURES: dict[tuple[str, str, str], int] = {}  # (tournament, stage, hotkey) -> copy check read failures
_COPY_STAGE_FAILURES: dict[tuple[str, str], int] = {}  # (tournament, stage) -> copy check failures not of one file
# (tournament, stage, hotkey) -> the last error of the file's clean or scan: a file still unsettled at the stage grace is
# rejected with it, so the reason says what held it (the embedding scan down reads as that, not as a slow file).
_FILE_LAST_ERROR: dict[tuple[str, str, str], str] = {}
# The final's time budget after round 2 is published (final_stage_hours): an alert, never a stop (WanderingWeights
# 2027-01-01: a benchmark is never stopped before it is done). Past it the operators are told once and run_final_step keeps
# being called; an operator may conclude or fail the final (ops/tools/side_tournament/final_operator.py) only while no
# benchmark run of it is live. It is the sum of bot estimates of the final's steps (none has a time limit), with a margin;
# env SIDE_FINAL_STAGE_HOURS overrides it. Estimates (to be replaced by measured times):
SIDE_FINAL_STAGE_HOURS_ENV = "SIDE_FINAL_STAGE_HOURS"
SIDE_FINAL_EVAL_HOURS = 2.0  # the sharded code eval of the finalists on the final split
SIDE_FINAL_GATE_HOURS = 3.0  # the finalists' held-out IF and maths term evals (at once) and the start model's, for the crown hold
SIDE_FINAL_VERIFY_HOURS = 1.0  # the Runpod re-run of the crown benchmarks' slice (lium.slice_agrees)
SIDE_FINAL_BUDGET_MARGIN = 1.25
SIDE_REVIEW_PASS = review.ALLOWED
SIDE_REVIEW_EXCLUDED = review.EXCLUDED

# The cascade: the rounds the driver plays itself (R1 IF, R2 maths), then the final (code) that final.run_final_step plays.
CASCADE_ROUNDS: tuple[stages.StageSpec, ...] = tuple(item for item in stages.CASCADE if not item.is_final)
FINAL_STAGE: stages.StageSpec = next(item for item in stages.CASCADE if item.is_final)
SIDE_ROUND_NUMBERS = tuple(item.round_number for item in CASCADE_ROUNDS)  # (1, 2)
# The boss (final.BOSS_HOTKEY, the same constant) plays no round (WanderingWeights, 2027-01-01); a row of it is never a
# player, an advancer or a round winner.
BOSS_HOTKEY = EMISSION_BURN_HOTKEY
# Round 1's start model: the task's own model. TODO(C9): from week 2 the previous champion's final model, once the verdict
# stores it (side_final_verdicts has no champion model column yet).
BASE_START_MODEL = rounds.BASE_START_MODEL

_TRAINING_DONE = frozenset({TrainingStatus.SUCCESS.value, TrainingStatus.FAILURE.value})
_EVALUATION_DONE = frozenset({"success", "failure"})


def side_tournament_enabled() -> bool:
    return os.getenv(SIDE_TOURNAMENT_ENABLED_ENV, "false").strip().lower() in ("1", "true", "yes", "on")


class EmbeddingScanUnavailable(RuntimeError):
    """The embedding half of the smuggling scan cannot run here. The stage file stays unscanned (fail closed), never
    unchecked."""


@dataclass
class PoolSource:
    """A stage's question set: every candidate question with its reference text (maths: the gold answer), the ids of its
    questions file (known_ids: an answers row on any other id is dropped), and where it came from: the frozen stage file
    set (source_ref). build_id (side_pool.build_id) is None: no stage reads a live Affine build."""

    build_id: int | None
    candidates: list[pool.Candidate]
    known_ids: set[str]
    source_ref: str | None = None
    pool_excluded: frozenset[str] = frozenset()  # ids the pool draw never takes (code: its audit's, pool_audit_exclusions)
    # benchmark n-grams common in the set (our template phrases): the stage's answers scan ignores them (contamination)
    benchmark_common: frozenset[int] = frozenset()
    # the (prompt, id) of every row with an id whose normalised prompt another id shares (round_test_set.prompt_twins):
    # a drawn id's twins leave the week's answers as they leave its train file
    shared_prompts: tuple[tuple[str, str], ...] = ()


# --- Injectable edges: the parts that need the network, a GPU or the bucket. Tests replace them. ----------------------------


async def load_rollout_chunks(
    config: Config, source_ref: str | None, ids: set[str], chunk_rows: int = 500
) -> Iterator[dict[str, list[str]]]:
    """The public rollouts (the maths questions file's "rollouts" column, a list of {output, reward, round}; empty on a row
    without any) of the question ids in `ids`, as an iterator of {question id: [output, ...]} dicts of at most chunk_rows
    ids each, read from the memory-mapped questions file a slice at a time, so the whole column is never held. The file is
    the maths stage's frozen set (stage_data.stage_files), which must be source_ref (the maths pool's) when given, else
    ValueError."""
    from validator.side_tournament import stage_data
    from validator.side_tournament.round_test_set import question_id

    stage = stages.Stage.MATHS
    column = stages.spec(stage).rollouts_column or "rollouts"
    files = await stage_data.stage_files(stage)
    if source_ref is not None and source_ref != files.source_ref:
        raise ValueError(f"The maths pool was drawn from {source_ref}, the stage's question set is {files.source_ref}")
    train_ds = await stage_data.load_stage_dataset(files)
    key = stages.question_id_key(stage)

    def chunks() -> Iterator[dict[str, list[str]]]:
        out: dict[str, list[str]] = {}
        for start in range(0, len(train_ds), 1000):
            batch = train_ds[start : start + 1000]
            for extra, rollouts in zip(batch["extra"], batch[column], strict=True):
                qid = question_id(extra, key)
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


async def load_stage_manifest_source(config: Config, stage: stages.Stage) -> PoolSource:
    """A stage's question set from its frozen stage file set (stage_data.stage_files: the manifest pinned by sha256, every
    file checked against its hash). Every question of the stage's one questions file is a candidate, its texts the scan's
    (scan.pool_texts: maths the prompt and the gold answer, IF the prompt and the constraint arguments, code the legend and
    the tests); known_ids are the file's; pool_excluded the ids its pinned
    pool audit keeps out of the draw (code; stage_data.pool_audit_exclusions) and, for IF and maths, the questions
    overlapping IFEval, maths, BeyondAIME or MMLU-Pro (contamination.question_set_check). Raises
    stages.StageDatasetNotConfigured (a NotImplementedError) while the stage has no version, DataFetchError while the set
    or its pinned audit cannot be read or does not match: the pool stage holds with the reason."""
    from validator.side_tournament import stage_data

    stage = stages.as_stage(stage)
    files = await stage_data.stage_files(stage)
    questions_ds = await stage_data.load_stage_dataset(files)
    pool_excluded = await stage_data.pool_audit_exclusions(files)
    return await asyncio.to_thread(
        pool_source_of_rows,
        stage,
        zip(questions_ds["prompt"], questions_ds["extra"], strict=True),
        files.source_ref,
        pool_excluded,
    )


def pool_source_of_rows(
    stage: stages.Stage | str,
    rows: Iterable[tuple[object, object]],
    source_ref: str | None,
    audit_excluded: Collection[str] = frozenset(),
) -> PoolSource:
    """A stage's PoolSource from the (prompt, extra) rows of its questions file: every question with an id is a candidate
    (its first row, in file order) and a known id; pool_excluded is audit_excluded plus, for IF and maths,
    the questions overlapping a crown benchmark (contamination.question_set_check); each candidate carries its extra's
    test_strength and tier (pool.candidate_tags: the code draw is stratified, a train_only question never drawn);
    shared_prompts the rows whose
    normalised prompt another id shares (round_test_set.prompt_twins). The pool draw and
    ops/tools/side_tournament/recompute_pool_draw.py both build their candidates here."""
    from validator.side_tournament.round_test_set import normalised_prompt
    from validator.side_tournament.round_test_set import question_id

    stage = stages.as_stage(stage)
    key = stages.question_id_key(stage)
    candidates: dict[str, pool.Candidate] = {}
    by_prompt: dict[str, dict[str, str]] = {}
    for prompt, extra in rows:
        qid = question_id(extra, key)
        if qid is not None:
            by_prompt.setdefault(normalised_prompt(prompt), {}).setdefault(qid, str(prompt))
        if qid is not None and qid not in candidates:
            question, answer = scan.pool_texts(stage, str(prompt), extra)
            candidates[qid] = pool.Candidate(id=qid, prompt=question, answer=answer, **pool.candidate_tags(extra))
    bench = contamination.question_set_check(stage, [(c.id, c.prompt) for c in candidates.values()], source_ref)
    return PoolSource(
        build_id=None,
        candidates=list(candidates.values()),
        known_ids=set(candidates),
        source_ref=source_ref,
        pool_excluded=frozenset(audit_excluded) | bench.pool_excluded,
        benchmark_common=bench.common,
        shared_prompts=tuple((text, qid) for ids in by_prompt.values() if len(ids) > 1 for qid, text in ids.items()),
    )


class TermSourceUnavailable(RuntimeError):
    """A file a round's score term reads later (round 1's MCQ term: the harder source's pinned local copy) is missing or
    not the pinned one."""


def check_term_sources() -> None:
    """Round 1's MCQ term's harder source (bcst.MCQ_TERM_HARD_SOURCE: SuperGPQA, env SIDE_SUPERGPQA_PATH, or GPQA, env
    SIDE_GPQA_PATH) is there and is the pinned file; TermSourceUnavailable otherwise. Run before the pools are drawn, so a
    missing file holds the draw with the pool-hold alert instead of being found when round 1's term evals start, after
    every entrant has trained."""
    from ops.tools.benchmarks import constants as bcst
    from ops.tools.benchmarks import gpqa
    from ops.tools.benchmarks import supergpqa

    if not any(term.benchmark == gates.MCQ_TERM for term in stages.spec(stages.Stage.IF).score_terms):
        return
    check = {"supergpqa": supergpqa.check_file, "gpqa": gpqa.check_file}[gates.mcq_sources()[1]]
    try:
        check()
    except (gpqa.GpqaUnavailableError, supergpqa.SuperGpqaUnavailableError) as e:
        raise TermSourceUnavailable(f"round 1's MCQ term ({bcst.MCQ_TERM_HARD_SOURCE}) cannot read its source: {e}") from e


async def load_stage_source(config: Config, stage: stages.Stage | str) -> PoolSource:
    """A stage's question set (IF, maths and code alike): its frozen stage file set (load_stage_manifest_source)."""
    return await load_stage_manifest_source(config, stages.as_stage(stage))


async def load_pool_source(config: Config, stage: stages.Stage | str = stages.DEFAULT_STAGE) -> PoolSource:
    """The question set a pool is drawn from: the stage's frozen file set (the legacy single-stage path: maths)."""
    return await load_stage_source(config, stage)


async def load_stage_records(config: Config, task, question_ids: list[str], stage: str = stages.Stage.MATHS.value) -> list[dict]:
    """The test records of some of a stage's questions (a held-out gate's), cut from the stage's question set and written
    as prep writes a round task's test file (round_test_set.question_rows, the task's GRPO columns, change_to_json_format),
    from the stage file set the task was made from (task.ds is its source_ref, else ValueError)."""
    from validator.side_tournament import stage_data
    from validator.side_tournament.round_test_set import question_rows
    from validator.tasks.datasets.preparation import change_to_json_format
    from validator.tasks.datasets.preparation import columns_for_split
    from validator.tasks.datasets.preparation import pick_columns_to_sample
    from validator.tasks.datasets.preparation import standardize_grpo_column_names

    stage = stages.as_stage(stage)
    files = await stage_data.stage_files(stage)
    if getattr(task, "ds", None) != files.source_ref:
        raise ValueError(f"The {stage.value} task was made from {task.ds}, the stage's question set is {files.source_ref}")
    questions_ds = await stage_data.load_stage_dataset(files)
    key = stages.question_id_key(stage)
    # The stage files carry the raw "extra" column (stage_task); a task read back from the database names the standard
    # column (extra_data) instead, which would leave "extra" unrenamed and the ids dropped from the records.
    raw = task.model_copy(update={"extra_column": "extra"})
    picked = question_rows(questions_ds, set(question_ids), "held-out questions", key=key, stage=stage.value)
    rows = standardize_grpo_column_names(picked, raw)
    return change_to_json_format(rows, columns_for_split(task, pick_columns_to_sample(task, rows), rows), task)


async def run_embedding_scan_job(
    tournament_id: str,
    hotkey: str,
    rows: list[dict],
    pool_questions: list[dict],
    psql_db: PSQLDB | None = None,
    stage: str | None = None,
) -> list[str]:
    """Ids of rows whose chunks embed near a pool question (stage 2 of the scan). rows are the n-gram survivors of one
    stage file, pool_questions that stage's pool as a list of {"id", "question"}.

    Runs ops/tools/side_tournament/scan_embed.py as a pod on the GRPO evaluator image, holding an eval GPU reservation
    (embed_job.py). Any failure (no capacity, pod error, unusable result) raises EmbeddingScanUnavailable: the stage file
    stays unscanned, is retried next cycle and, after SIDE_STAGE_GRACE_HOURS, is rejected. Fails closed. Each stage has its
    own ledger row and threshold (embed_job.scan_ledger_key, scan.STAGE_SCAN)."""
    if psql_db is None:
        raise EmbeddingScanUnavailable("no database for the embedding scan ledger")
    try:
        return await embed_job.run_embedding_scan(tournament_id, hotkey, rows, pool_questions, psql_db, stage=stage)
    except embed_job.EmbedJobError as e:
        raise EmbeddingScanUnavailable(f"{stage or 'answers'}: {e}") from e


async def clean_stage_file(
    raw_path: str, known_ids: set[str], pool_ids: set[str], out_path: str, deadline: float | None = None
) -> clean.CleanReport:
    """Clean a stage file against its known and pool ids, streamed and off the event loop (prep_worker.clean_file); no
    row is graded. Raises clean.AnswersFormatError when the file is not an answers file or over clean.MAX_ANSWERS_ROWS,
    clean.AnswersTooSlow past deadline (time.monotonic()): the caller rejects it. Other errors leave the file uncleaned
    (retried)."""
    _, reports = await asyncio.to_thread(prep_worker.clean_file, raw_path, known_ids, pool_ids, out_path, deadline=deadline)
    return reports.clean


async def check_winner_model(repo: str) -> tuple[str | None, str | None]:
    """(hub revision, rejection) of a round winner's trained repo: the revision the next round starts from, or why the repo
    cannot be a start model (not full weights, D10; missing). Other hub errors raise: retried next cycle."""
    try:
        rejection = await full_model_rejection(repo)
    except RepositoryNotFoundError:
        return None, "the repo does not exist"
    if rejection is not None:
        return None, rejection
    info = await asyncio.to_thread(HfApi(token=HUGGINGFACE_TOKEN).model_info, repo)
    return info.sha, None


# --- Helpers ---------------------------------------------------------------------------------------------------------


def _utc(value: datetime) -> datetime:
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def enrol_deadline(created_at: datetime) -> datetime:
    return _utc(created_at) + timedelta(hours=SIDE_ENROL_WINDOW_HOURS)


def _live(submissions: list[dict]) -> list[dict]:
    return [s for s in submissions if not s.get("rejected_at")]


def _open(row: dict) -> bool:
    """A stage file still in play (not rejected)."""
    return not row.get("rejected_at")


def _checked(row: dict) -> bool:
    """A stage file through clean and scan (a rejected one is settled too, see _settled)."""
    return bool(row.get("scanned_at")) and _open(row)


def _settled(row: dict) -> bool:
    return _checked(row) or not _open(row)


def _output_repo(expected_repo_name: str) -> str:
    return f"{RAYONLABS_HF_USERNAME}/{expected_repo_name}"


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _final_module():
    """final.py, imported late so this module loads without it (tests replace it)."""
    from validator.side_tournament import final

    return final


class _Run:
    """What one step loads at most once: each stage's pool rows, question set and n-gram index."""

    def __init__(self, tournament_id: str, config: Config):
        self.tournament_id = tournament_id
        self.config = config
        self.db = config.psql_db
        self.pool_rows: dict[str, list[dict]] = {}
        self._sources: dict[str, PoolSource] = {}
        self._indexes: dict[str, scan.PoolIndex] = {}
        self._benchmark_indexes: dict[str, contamination.BenchmarkIndex] = {}

    def pool_ids(self, stage: str) -> set[str]:
        return {row["question_id"] for row in self.pool_rows.get(stage, [])}

    async def dropped_ids(self, stage: str) -> set[str]:
        """The ids whose answers rows are dropped this week: the stage's pool ids and their prompt twins (the same
        question under another id), as the round's train file drops them (round_test_set.side_round_split)."""
        from validator.side_tournament.round_test_set import prompt_twins

        ids = self.pool_ids(stage)
        return ids | prompt_twins((await self.source(stage)).shared_prompts, ids)

    def _source_ref(self, stage: str) -> str | None:
        refs = {row.get("source_ref") for row in self.pool_rows.get(stage, [])}
        return next(iter(refs)) if len(refs) == 1 else None

    async def source(self, stage: str) -> PoolSource:
        if stage not in self._sources:
            self._sources[stage] = await load_stage_source(self.config, stage)
        return self._sources[stage]

    async def rollout_chunks(self, ids: set[str]) -> Iterator[dict[str, list[str]]]:
        """The public rollouts of these question ids, from the maths pool's file set (only the maths set has rollouts)."""
        return await load_rollout_chunks(self.config, self._source_ref(stages.Stage.MATHS.value), ids)

    async def question_texts(self, stage: str) -> dict[str, str]:
        """question id -> prompt of the stage's set (the copy check removes a question's own words from its answers)."""
        return {c.id: c.prompt for c in (await self.source(stage)).candidates}

    async def pool_candidates(self, stage: str) -> list[pool.Candidate]:
        ids = self.pool_ids(stage)
        return [c for c in (await self.source(stage)).candidates if c.id in ids]

    async def index(self, stage: str) -> scan.PoolIndex:
        """The stage's n-gram index over its pool (scan.build_stage_index); the question set without its train_only
        questions gives the boilerplate filter its document frequencies (the thresholds were tuned on the human problems:
        thousands of synthetic rows would dilute them)."""
        if stage not in self._indexes:
            source = await self.source(stage)
            self._indexes[stage] = scan.build_stage_index(
                stage,
                ((c.prompt, c.grading_extra()) for c in await self.pool_candidates(stage)),
                ((c.prompt, c.grading_extra()) for c in source.candidates if c.tier != pool.TIER_TRAIN_ONLY),
            )
        return self._indexes[stage]

    async def benchmark_index(self, stage: str) -> contamination.BenchmarkIndex:
        """The crown benchmarks' n-gram index without the stage set's own common phrases (contamination)."""
        if stage not in self._benchmark_indexes:
            common = (await self.source(stage)).benchmark_common
            index = await asyncio.to_thread(contamination.benchmark_index)
            self._benchmark_indexes[stage] = index.without(common)
        return self._benchmark_indexes[stage]


async def _entries(run: _Run) -> dict[str, dict]:
    """The live entrants (side_submissions not rejected), by hotkey."""
    return {s["hotkey"]: s for s in _live(await side_sql.get_side_submissions(run.tournament_id, run.db))}


async def _stage_files(run: _Run, entries: dict[str, dict], stage: str | None = None) -> list[dict]:
    """The stage files (side_submission_answers rows) of the live entrants; stage None: every stage's."""
    rows = await side_sql.get_side_submission_answers(run.tournament_id, run.db, stage=stage)
    return [row for row in rows if row["hotkey"] in entries]


# --- Before round 1: reveal, pools, clean, scan, copy check, per stage ---------------------------------------------------


async def _reveal_stage(run: _Run, deadline: datetime, now: datetime) -> bool:
    """Read every live entrant's answers files from its repo at its commit (reveal.reveal_entry_answers), once per
    entrant. An entrant whose repo still cannot be read SIDE_REVEAL_GRACE_HOURS after the deadline is rejected (its code
    cannot be trained either). True when none is pending."""
    tid = run.tournament_id

    def unread(entries: dict[str, dict]) -> list[dict]:
        return [s for s in entries.values() if not s.get("revealed_at")]

    pending = unread(await _entries(run))
    if not pending:
        return True
    tokens = {p.hotkey: p.github_token for p in await tournament_sql.get_tournament_participants(tid, run.db)}
    for submission in pending:
        with LogContext(node_hotkey=submission["hotkey"]):
            try:
                await reveal.reveal_entry_answers(tid, submission, tokens.get(submission["hotkey"]), run.db)
            except Exception as e:  # noqa: BLE001 - one entrant never blocks the others; retried next cycle
                logger.warning(f"Side reveal of the answers of {submission['hotkey']} in {tid} failed: {e}")
    pending = unread(await _entries(run))
    if pending and now >= deadline + timedelta(hours=SIDE_REVEAL_GRACE_HOURS):
        for submission in pending:
            reason = "the training repo could not be read at its commit in time"
            logger.warning(f"Rejecting {submission['hotkey']} in {tid}: {reason}")
            await side_sql.mark_side_submission_rejected(tid, submission["hotkey"], reason, run.db)
        return True
    return not pending


async def _draw_pools(run: _Run) -> str | None:
    """Draw and store every stage pool not drawn yet, each with its own seed from one secret made here, after the last
    reveal, with the sha256 of the ids the draw left out and of the candidate ids it drew from. The seeds stay secret
    until the tournament is completed (then GET /v1/cascade/pool-seeds publishes them). None when every pool is drawn;
    'pool' once drawn now; 'pool-hold' when a stage's questions cannot be loaded."""
    tid = run.tournament_id
    missing = [item for item in stages.CASCADE if not run.pool_rows.get(item.stage.value)]
    if not missing:
        return None
    if any(item.stage == stages.Stage.IF for item in missing):
        try:
            await asyncio.to_thread(check_term_sources)
        except TermSourceUnavailable as e:  # missing or not the pinned file: held and alerted, retried every cycle
            await _alert_pool_hold(run, stages.Stage.IF.value, [m.stage.value for m in missing], e, fix=_term_source_env())
            return "pool-hold"
    secret = pool.make_seed()
    drawn = []
    for item in missing:
        try:
            source = await load_stage_source(run.config, item.stage)
            if item.stage == stages.Stage.IF:
                source = await _guard_maths_overlap(run, source)
            seed = pool.derive_seed(secret, tid, item.stage)
            drawn.append(
                (item, source, seed, pool.draw_stage_pool(source.candidates, seed, item.stage, exclude=source.pool_excluded))
            )
        except pool.InsufficientCandidatesError as e:  # the pinned set cannot give these splits: no retry fixes it
            await _alert_pool_hold(run, item.stage.value, [m.stage.value for m in missing], e)
            return "pool-hold"
        except Exception as e:  # noqa: BLE001 - bucket down, set or pool audit missing: retried
            logger.error(f"Side tournament {tid}: the {item.stage.value} pool cannot be drawn yet: {e}")
            return "pool-hold"
    for item, source, seed, splits in drawn:  # inserted only once every missing stage could be drawn
        stage = item.stage.value
        await side_sql.insert_side_pool(
            tid, seed, source.build_id, pool.pool_rows(splits), run.db, stage=stage, source_ref=source.source_ref,
            pool_excluded_sha256=pool.excluded_ids_sha256(source.pool_excluded),
            candidates_sha256=pool.candidate_ids_sha256(source.candidates),
        )  # fmt: skip
        run._sources[stage] = source
        logger.info(f"Side tournament {tid}: {stage} pool drawn ({source.source_ref}), "
                    f"{len(pool.pool_ids(splits))} questions")  # fmt: skip
    return "pool"


def maths_overlap_ids(if_candidates: list[pool.Candidate], maths_prompts: Iterable[str]) -> set[str]:
    """The checkable IF questions whose base prompt (the prompt before its last blank line: the rule sentences follow it)
    overlaps a maths pool question: equal normalised text or a shared run of 14 words
    (build_checkable_if.overlapping). The IF build drops such base prompts; one found at the draw means the maths set was
    pinned again after the IF build."""
    from ops.tools.side_tournament.build_checkable_if import overlap_index
    from ops.tools.side_tournament.build_checkable_if import overlapping

    checkable = [c for c in if_candidates if c.checkable]
    if not checkable:
        return set()
    index = overlap_index(maths_prompts)
    return {c.id for c in checkable if overlapping(c.prompt.rpartition("\n\n")[0] or c.prompt, index)}


async def _guard_maths_overlap(run: _Run, source: PoolSource) -> PoolSource:
    """The IF source with every checkable question that overlaps the maths stage's pinned set in pool_excluded (never
    drawn), and the operators alerted: the IF pool must then be rebuilt against the pinned maths set."""
    if not any(c.checkable for c in source.candidates):
        return source
    maths = await run.source(stages.Stage.MATHS.value)
    overlap = await asyncio.to_thread(maths_overlap_ids, source.candidates, [c.prompt for c in maths.candidates])
    if not overlap:
        return source
    message = (
        f"Side tournament {run.tournament_id}: {len(overlap)} checkable IF questions overlap the pinned maths set "
        f"({maths.source_ref}); they are left out of the IF draw. Rebuild the IF pool against the pinned maths set "
        "(ops/tools/side_tournament/build_checkable_if.py)."
    )
    await gates.alert_operators(run.config, message)
    return dataclasses.replace(source, pool_excluded=source.pool_excluded | frozenset(overlap))


def _term_source_env() -> str:
    """The env var of the MCQ term's harder source file."""
    from ops.tools.benchmarks import constants as bcst

    return {"supergpqa": bcst.SUPERGPQA_PATH_ENV, "gpqa": bcst.GPQA_PATH_ENV}.get(bcst.MCQ_TERM_HARD_SOURCE, "its file")


async def _alert_pool_hold(run: _Run, stage: str, held: list[str], error: Exception, fix: str | None = None) -> None:
    """Log and (once per tournament and process) send to the operators that the stage's pool cannot be drawn from its
    pinned set with its split sizes (or, fix given, that a file a term reads is missing: fix names it), so no pool is
    drawn (every missing stage's pool is inserted only once all draw)."""
    tid = run.tournament_id
    what = f"the {stage} pool cannot be drawn from its pinned set" if fix is None else "no pool can be drawn yet"
    fix = fix or f"the set or {stages.POOL_SPLITS_ENV.format(stage=stage.upper())}"
    message = (
        f"Side tournament {tid}: {what}: {error}. No pool is drawn "
        f"(held: {', '.join(held)}) until {fix} is fixed; retried every cycle."
    )
    logger.error(message)
    if tid in _POOL_HOLD_ALERTED or not run.config.discord_url:
        return
    _POOL_HOLD_ALERTED.add(tid)
    try:
        await send_to_discord(run.config.discord_url, message)
    except Exception as e:  # noqa: BLE001 - the log line is the record
        logger.error(f"Failed to send the side pool-hold alert: {e}")


async def _reject_file(run: _Run, row: dict, reason: str) -> None:
    tid, hotkey, stage = run.tournament_id, row["hotkey"], row["stage"]
    logger.warning(f"Rejecting the {stage} file of {hotkey} in {tid}: {reason}")
    await side_sql.mark_side_answers_rejected(tid, hotkey, stage, reason, run.db)


def _budget_deadline() -> float:
    return time.monotonic() + SIDE_ANSWERS_FILE_BUDGET_SECONDS


async def _clean_one(run: _Run, row: dict) -> None:
    """Clean one stage file, streamed (prep_worker.clean_file): the raw file is read a row at a time and the cleaned file
    written piece by piece, so memory never holds the file. A file that is not an answers file, is over
    clean.MAX_ANSWERS_ROWS, or is still being cleaned after SIDE_ANSWERS_FILE_BUDGET_SECONDS is rejected with the
    reason."""
    tid, hotkey, stage = run.tournament_id, row["hotkey"], row["stage"]
    source = await run.source(stage)
    with tempfile.TemporaryDirectory(prefix="side-clean-") as scratch:
        raw_path = await reveal.download_to(row["answers_object_key"], os.path.join(scratch, "raw.json"))
        out_path = os.path.join(scratch, "cleaned.json")
        try:
            report = await clean_stage_file(
                raw_path, source.known_ids, await run.dropped_ids(stage), out_path, deadline=_budget_deadline()
            )
        except clean.AnswersTooSlow as e:
            await _reject_file(run, row, f"cleaning took over {SIDE_ANSWERS_FILE_BUDGET_SECONDS:g} s ({e})")
            return
        except clean.AnswersFormatError as e:
            await _reject_file(run, row, str(e))
            return
        await reveal.upload_stage_file(tid, hotkey, stage, out_path)
    dropped_clean = report.dropped_invalid_schema + report.dropped_unknown_id + report.dropped_blob
    await side_sql.mark_side_answers_cleaned(tid, hotkey, stage, report.dropped_pool, dropped_clean, run.db)
    logger.info(f"Cleaned the {stage} file of {hotkey} in {tid}: {report.rows_submitted} rows, {report.cleaned} kept")


def scan_stage_file(
    path: str,
    index: scan.PoolIndex,
    benchmark_index: contamination.BenchmarkIndex,
    hotkey: str,
    survivors_path: str,
    deadline: float | None = None,
    max_rows: int = clean.MAX_ANSWERS_ROWS,
) -> tuple[scan.MinerScanReport, contamination.RowsReport]:
    """The CPU half of a stage file's scan, streamed from the cleaned file at path: the pool n-gram scan and the crown
    benchmark scan of every row (keyed by position, scan.keyed_rows), and the rows neither dropped written to
    survivors_path (a JSON list, for the embedding job). Memory is one row and the dropped ids. clean.AnswersTooSlow at
    deadline (time.monotonic()), clean.AnswersFormatError for a file over max_rows rows."""
    report = scan.MinerScanReport(hotkey=hotkey)
    bench = contamination.RowsReport()
    with open(survivors_path, "w", encoding="utf-8") as out:
        out.write("[")
        kept = 0
        for row in scan.iter_keyed_rows(scan.RowsFile(path)):
            if report.rows_scanned >= max_rows:
                raise clean.AnswersFormatError(f"the cleaned file {clean.too_many_rows_reason(max_rows)}")
            if deadline is not None and time.monotonic() > deadline:
                raise clean.AnswersTooSlow(f"the scan passed the file's time budget after {report.rows_scanned} rows")
            row_report = scan.scan_ngram([row], index)
            row_bench = contamination.scan_rows([row], benchmark_index)
            report.rows_scanned += 1
            bench.rows_scanned += 1
            report.dropped_ngram_ids.extend(row_report.dropped_ngram_ids)
            if row_bench.dropped_ids and not row_report.dropped_ngram_ids:
                report.dropped_benchmark_ids.extend(row_bench.dropped_ids)
            bench.dropped_ids.extend(row_bench.dropped_ids)
            bench.by_benchmark.update(row_bench.by_benchmark)
            if not row_report.dropped_ngram_ids and not row_bench.dropped_ids:
                out.write(("," if kept else "") + json.dumps(row, ensure_ascii=False))
                kept += 1
        out.write("]")
    report.dropped_ngram = len(report.dropped_ngram_ids)
    return report, bench


async def _scan_one(run: _Run, row: dict) -> None:
    """Scan one stage file, streamed from disk (scan_stage_file, then the embedding job on the survivors' file): the
    tournament runner never holds the file's rows. A scan still running after SIDE_ANSWERS_FILE_BUDGET_SECONDS rejects
    the file with the reason."""
    tid, hotkey, stage = run.tournament_id, row["hotkey"], row["stage"]
    index, benchmark_index = await run.index(stage), await run.benchmark_index(stage)
    questions = scan.embed_pool_questions(stage, ((c.id, c.prompt) for c in await run.pool_candidates(stage)))
    with tempfile.TemporaryDirectory(prefix="side-scan-") as scratch:
        path = await reveal.download_to(reveal.cleaned_object_key(tid, hotkey, stage), os.path.join(scratch, "cleaned.json"))
        survivors = os.path.join(scratch, "survivors.json")
        try:
            report, bench = await asyncio.to_thread(
                scan_stage_file, path, index, benchmark_index, hotkey, survivors, _budget_deadline()
            )
        except clean.AnswersTooSlow as e:
            await _reject_file(run, row, f"the scan took over {SIDE_ANSWERS_FILE_BUDGET_SECONDS:g} s ({e})")
            return
        except clean.AnswersFormatError as e:
            await _reject_file(run, row, str(e))
            return
        flagged = await run_embedding_scan_job(tid, hotkey, scan.RowsFile(survivors), questions, run.db, stage=stage)
        scan.apply_embed_flags(report, flagged)
        if report.dropped_scan:
            kept = os.path.join(scratch, "kept.json")
            await asyncio.to_thread(reveal.write_rows, kept, scan.keep_rows(scan.RowsFile(path), report))
            await reveal.upload_stage_file(tid, hotkey, stage, kept)
    await side_sql.mark_side_answers_scanned(tid, hotkey, stage, report.dropped_scan, run.db, benchmark_scan=bench.record())
    logger.info(f"Scanned the {stage} file of {hotkey} in {tid}: {report.summary(max_examples=0)}")


async def _per_file(
    step_name: str, run: _Run, rows: list[dict], step, now: datetime | None = None, stop_at: datetime | None = None
) -> None:
    """Run a step for each stage file, SIDE_PREP_CONCURRENCY at a time; one file's failure is logged and retried next
    cycle, never blocking the others. No file is started once now plus the time spent here reaches stop_at (the stage
    grace: the file is then rejected)."""
    limit = asyncio.Semaphore(SIDE_PREP_CONCURRENCY)
    started = time.monotonic()

    async def one(row: dict) -> None:
        async with limit:
            if stop_at is not None and now is not None and now + timedelta(seconds=time.monotonic() - started) >= stop_at:
                return
            with LogContext(node_hotkey=row["hotkey"]):
                try:
                    await step(run, row)
                    _FILE_LAST_ERROR.pop((run.tournament_id, row["stage"], row["hotkey"]), None)
                except Exception as e:  # noqa: BLE001
                    _FILE_LAST_ERROR[(run.tournament_id, row["stage"], row["hotkey"])] = f"{step_name}: {e}"[:300]
                    logger.warning(
                        f"Side {step_name} of the {row['stage']} file of {row['hotkey']} in {run.tournament_id} failed, "
                        f"retrying later: {e}"
                    )

    # the smallest files first (rows submitted): a few large or slow files never hold up the small ones
    ordered = sorted(rows, key=lambda row: (row.get("rows_submitted") or 0, row["hotkey"]))
    await asyncio.gather(*(one(row) for row in ordered))


READY, HELD, EXCLUDED, UNREVIEWED = "ready", "held", "excluded", "unreviewed"


def _own_files(entry: dict, files: list[dict]) -> list[dict]:
    """The entrant's stage files still in play (a rejected file is not played and not looked at)."""
    return [row for row in files if row["hotkey"] == entry["hotkey"] and _open(row)]


def _entry_reviewed(entry: dict) -> bool:
    """The entry's own commit has a code review: a status not left by the copy check (an operator's skip of a copy check
    hold keeps the copy check's reason and is no review of the code)."""
    status = entry.get("code_review")
    if status is None:
        return False
    return not (status in SIDE_REVIEW_PASS and review.is_copy_check_hold(entry.get("code_review_reason") or ""))


def _standing(entry: dict, files: list[dict]) -> str:
    """Where an entrant stands before round 1 (no code review yet, only the copy check): excluded when an operator agreed
    with a flag, held while a copy check hold (or any other hold) waits for an operator, else ready."""
    own = _own_files(entry, files)
    if entry.get("code_review") in SIDE_REVIEW_EXCLUDED or any(row.get("code_review") in SIDE_REVIEW_EXCLUDED for row in own):
        return EXCLUDED
    if entry.get("code_review") in review.HELD:
        return HELD
    return READY


def _review_standing(entry: dict, files: list[dict]) -> str:
    """Where an entrant stands for round 2 and the final, after the code review: excluded when an operator agreed with a
    flag on the entry or a stage, ready when the entry's review and every stage file's review pass
    (review.stage_review_passed), held while a review (or a copy check hold) waits for an operator, unreviewed while a
    review has not run yet."""
    own = _own_files(entry, files)
    if entry.get("code_review") in SIDE_REVIEW_EXCLUDED or any(row.get("code_review") in SIDE_REVIEW_EXCLUDED for row in own):
        return EXCLUDED
    if _entry_reviewed(entry) and entry["code_review"] in SIDE_REVIEW_PASS:
        if all(review.stage_review_passed(entry, row) for row in own):
            return READY
    if entry.get("code_review") in review.HELD or any(
        row.get("code_review") in review.HELD and row.get("code_review_commit") == review.stage_commit(entry, row) for row in own
    ):
        return HELD
    return UNREVIEWED


def _roster_complete(entries: dict[str, dict], files: list[dict], now: datetime, drawn_at: datetime) -> bool:
    """Round 1 may be created: every stage file is checked or rejected, and every live entrant is ready, excluded, or
    held past SIDE_REVIEW_HOLD_HOURS after the draw (it then does not play). The lesson of a round created with one
    player: never start while a check of someone is still running."""
    if not all(_settled(row) for row in files):
        return False
    held = [entry for entry in entries.values() if _standing(entry, files) == HELD]
    return not held or now >= drawn_at + timedelta(hours=SIDE_REVIEW_HOLD_HOURS)


async def _copy_checks(
    run: _Run, entries: dict[str, dict], now: datetime | None = None, grace_end: datetime | None = None
) -> bool:
    """The copy check of each stage (copy_stage.run_stage_copy_check, the stage's constants), once, on that stage's
    checked files, each file within SIDE_ANSWERS_FILE_BUDGET_SECONDS. False when one could not run (retried). Failures
    are bounded and fail closed for the file concerned only: a file the check cannot read (copy_stage.CopyFileFailed) is
    rejected at once when it is at fault (a row over the cap, over the budget), else after SIDE_FILE_ATTEMPTS failures;
    a check that fails otherwise (rollouts, the database) SIDE_FILE_ATTEMPTS times and past the stage grace (grace_end)
    rejects the stage files it would have checked, which are then played without answers. Nobody plays unchecked
    answers, and the round is never held for good."""
    tid = run.tournament_id
    for item in stages.CASCADE:
        stage = item.stage.value
        rows = await _stage_files(run, entries, stage)
        checked = [row for row in rows if _checked(row)]
        if not checked or any(row.get("copy_checked_at") for row in rows):
            continue  # nothing to compare, or already run: the question set is not loaded for it

        try:
            with tempfile.TemporaryDirectory(prefix="side-copy-") as scratch:
                path = os.path.join(scratch, "answers.json")

                async def load_answers(hotkey: str, stage: str = stage, path: str = path) -> scan.RowsFile:
                    # one miner's file at a time, on disk: copy_stage.compact_rows streams it before the next is loaded
                    await reveal.download_to(reveal.cleaned_object_key(tid, hotkey, stage), path)
                    return scan.RowsFile(path)

                await copy_stage.run_stage_copy_check(
                    tid,
                    stage,
                    list(entries.values()),
                    rows,
                    run.db,
                    load_answers,
                    run.rollout_chunks,
                    question_texts=await run.question_texts(stage),
                    discord_url=run.config.discord_url,
                    file_budget_s=SIDE_ANSWERS_FILE_BUDGET_SECONDS,
                )
        except copy_stage.CopyFileFailed as e:
            key = (tid, stage, e.hotkey)
            _COPY_FILE_FAILURES[key] = _COPY_FILE_FAILURES.get(key, 0) + 1
            if e.permanent or _COPY_FILE_FAILURES[key] >= SIDE_FILE_ATTEMPTS:
                row = next(r for r in rows if r["hotkey"] == e.hotkey)
                await _reject_file(run, row, f"the copy check could not read the file: {e.reason}")
            else:
                logger.warning(f"Side tournament {tid}: the {stage} copy check could not read a file, retrying later: {e}")
            return False  # the next cycle checks the stage again, without a rejected file
        except Exception as e:  # noqa: BLE001 - rollouts or the database: nobody plays unchecked, retried next cycle
            key = (tid, stage)
            _COPY_STAGE_FAILURES[key] = _COPY_STAGE_FAILURES.get(key, 0) + 1
            if _COPY_STAGE_FAILURES[key] == SIDE_FILE_ATTEMPTS:  # before any honest file is dropped for it
                logger.error(f"Side tournament {tid}: the {stage} copy check failed {SIDE_FILE_ATTEMPTS} times: {e}")
                await _notify(
                    run,
                    f"Side tournament {tid}: the {stage} copy check cannot run ({type(e).__name__}: {e}), "
                    f"{SIDE_FILE_ATTEMPTS} times in a row. If it still cannot run when the stage's grace ends"
                    + (f" ({grace_end.isoformat()})" if grace_end is not None else "")
                    + ", every file of the stage is rejected. Check the database and the rollouts store.",
                )
            if _COPY_STAGE_FAILURES[key] >= SIDE_FILE_ATTEMPTS and now is not None and grace_end is not None and now >= grace_end:
                for row in checked:
                    await _reject_file(run, row, f"the {stage} copy check could not run in time ({type(e).__name__}: {e})")
            else:
                logger.warning(f"Side tournament {tid}: the {stage} copy check could not run, retrying later: {e}")
            return False
        entries.update(await _entries(run))  # a hold changes code_review, which the next stage's check reads
    return True


async def _prepare_miners(run: _Run, now: datetime) -> list[str] | None:
    """Clean, scan and copy check every live entrant's stage files (the cheap checks; the code review comes after round
    1). The hotkeys that play round 1 once the roster is complete (_roster_complete), else None."""
    tid = run.tournament_id
    entries = await _entries(run)
    drawn_at = _utc(await side_sql.get_side_pool_drawn_at(tid, run.db) or now)
    grace_end = drawn_at + timedelta(hours=SIDE_STAGE_GRACE_HOURS)
    for item in stages.CASCADE:
        stage = item.stage.value
        files = await _stage_files(run, entries, stage)
        await _per_file(
            "clean", run, [r for r in files if r.get("revealed_at") and not r.get("cleaned_at") and _open(r)], _clean_one,
            now=now, stop_at=grace_end,
        )  # fmt: skip
        files = await _stage_files(run, entries, stage)
        await _per_file(
            "scan", run, [r for r in files if r.get("cleaned_at") and not r.get("scanned_at") and _open(r)], _scan_one,
            now=now, stop_at=grace_end,
        )  # fmt: skip

    files = await _stage_files(run, entries)
    unsettled = [row for row in files if not _settled(row)]
    if unsettled:
        if now < grace_end:
            return None
        for row in unsettled:
            reason = "cleaning and scan did not finish in time"
            last = _FILE_LAST_ERROR.get((tid, row["stage"], row["hotkey"]))
            reason += f" (last try: {last})" if last else " (no try failed: not reached before the stage grace ended)"
            logger.warning(f"Rejecting the {row['stage']} file of {row['hotkey']} in {tid}: {reason}")
            await side_sql.mark_side_answers_rejected(tid, row["hotkey"], row["stage"], reason, run.db)
        files = await _stage_files(run, entries)

    # No code review here: it runs after round 1 on its top stages.R2_FIELD (_review_field).
    if not await _copy_checks(run, entries, now, grace_end):
        return None
    # a benchmark hold (like the copy check) keeps the entry out of the roster
    await contamination.apply_benchmark_holds(tid, entries, await _stage_files(run, entries), run.db, run.config.discord_url)
    entries = await _entries(run)
    files = await _stage_files(run, entries)  # the copy checks and benchmark holds wrote to them
    if not _roster_complete(entries, files, now, drawn_at):
        return None
    standing = {hotkey: _standing(entry, files) for hotkey, entry in entries.items()}
    for hotkey, state in standing.items():
        if state == HELD:
            reviews = {row["stage"]: row.get("code_review") for row in files if row["hotkey"] == hotkey and _open(row)}
            logger.warning(
                f"Side tournament {tid}: {hotkey} is held (entry {entries[hotkey].get('code_review')}, stages {reviews}); "
                "not in round 1"
            )
    return [hotkey for hotkey, state in standing.items() if state == READY]


async def _answers_urls(run: _Run, stage: str, hotkeys: list[str], reviewed: bool) -> dict[str, str]:
    """hotkey -> the public url of its checked answers file of this stage; a player without one (the stage left out, or
    its file rejected) trains without answers. reviewed (round 2 and the final): only a file whose stage review passed
    (review.stage_review_passed); round 1 (no review yet): a file not excluded by an operator."""
    entries = await _entries(run)

    def playable(row: dict) -> bool:
        if reviewed:
            return review.stage_review_passed(entries[row["hotkey"]], row)
        return row.get("code_review") not in SIDE_REVIEW_EXCLUDED

    checked = {row["hotkey"] for row in await _stage_files(run, entries, stage) if _checked(row) and playable(row)}
    return {
        hotkey: async_minio_client.get_public_url(
            service_cst.BUCKET_NAME, reveal.cleaned_object_key(run.tournament_id, hotkey, stage)
        )
        for hotkey in hotkeys
        if hotkey in checked
    }


# --- Rounds --------------------------------------------------------------------------------------------------------------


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


async def _round_cut(run: _Run, round_number: int) -> advance.CutResult:
    """The round's cut (round_cut.round_cut: the top advance.ROUND_KEEP by round score)."""
    return await round_cut.round_cut(run.tournament_id, round_number, run.db)


async def _start_round(run: _Run, item: stages.StageSpec, players: list[str], start: tuple[str, str | None]) -> str:
    """Store the round's start model (the first stored stands), then create its task for the players (no boss), every
    one from that start model, each with its checked answers file of the stage (round 2: reviewed)."""
    tid, n, stage = run.tournament_id, item.round_number, item.stage.value
    result = await side_sql.start_side_round(tid, n, stage, start[0], run.db, start_model_revision=start[1])
    start_repo = result["start_model_repo"]
    answers_urls = await _answers_urls(run, stage, players, reviewed=n != CASCADE_ROUNDS[0].round_number)
    try:
        created = await rounds.create_side_round_task(
            tid, n, list(players), run.config, start_model_repo=start_repo, answers_urls=answers_urls
        )
    except rounds.SideRoundError as e:
        logger.error(f"Side tournament {tid}: round {n} cannot be created yet: {e}")
        return f"r{n}-hold"
    await tournament_sql.update_round_status(created.round_id, RoundStatus.ACTIVE, run.db)
    return f"r{n}-created"


def _ranking(cut: advance.CutResult) -> list[str]:
    """The round's players best first: the cut's advancers in their order, then everyone else in the cut's ranking."""
    advanced = [h for h in cut.advanced if h != BOSS_HOTKEY]
    rest = [m.hotkey for m in cut.miners if m.hotkey not in advanced and m.hotkey != BOSS_HOTKEY]
    return [*advanced, *rest]


async def _review_field(run: _Run, n: int, cut: advance.CutResult, now: datetime) -> list[str] | None:
    """The round's field for the next round: its top ROUND_KEEP[n] by the cut whose code review passed, best first, or None
    while that is not known yet (call again next cycle).

    Walks the round's ranking (_ranking): a miner not reviewed yet is reviewed (the entry's commit and every stage
    commit, review.review_side_submissions and review.review_side_stages for those hotkeys only); an excluded one, a
    rejected entry, or one held past SIDE_REVIEW_HOLD_HOURS after the round's evals is replaced by the next, who is
    reviewed too; a hold still in its window keeps its place and the field waits for the operator. A review error is a
    hold (decision Q7): fails closed. After round 1 this is the code review of its top stages.R2_FIELD; after round 2 everyone was
    reviewed already, so it only drops an entrant an operator excluded since."""
    tid, keep = run.tournament_id, advance.ROUND_KEEP[n]
    ranking = _ranking(cut)
    evaluated_at = await side_sql.get_side_round_evaluated_at(tid, n, run.db)
    window_open = evaluated_at is None or now < _utc(evaluated_at) + timedelta(hours=SIDE_REVIEW_HOLD_HOURS)
    reviewed_now: set[str] = set()
    field_: list[str] = []
    waiting: list[str] = []
    for _ in range(len(ranking) + 1):
        entries = await _entries(run)
        files = await _stage_files(run, entries)
        field_, waiting = [], []  # waiting: held in the window, or not reviewed yet; each keeps its place
        for hotkey in ranking:
            if len(field_) + len(waiting) >= keep:
                break
            entry = entries.get(hotkey)
            if entry is None:
                continue  # rejected since the round
            state = _review_standing(entry, files)
            if state == READY:
                field_.append(hotkey)
            elif state == UNREVIEWED or (state == HELD and window_open):
                waiting.append(hotkey)
        todo = [h for h in waiting if h not in reviewed_now and _review_standing(entries[h], files) == UNREVIEWED]
        if not todo:
            break
        # The reviews are stored: a later cycle or a restart reviews nobody twice.
        await review.review_side_submissions(tid, run.db, run.config.discord_url, hotkeys=set(todo))
        await review.review_side_stages(tid, run.db, run.config.discord_url, hotkeys=set(todo))
        reviewed_now.update(todo)
    if waiting:
        logger.warning(f"Side tournament {tid}: round {n}'s field waits for the code review of {waiting}")
        return None
    passed_over = [h for h in ranking[: ranking.index(field_[-1]) + 1] if h not in field_] if field_ else list(ranking)
    if passed_over:
        logger.warning(f"Side tournament {tid}: {passed_over} of round {n} are out after the code review; the next moved up")
    return field_


def winner_candidates(field_: list[str], ranking: list[str]) -> list[str]:
    """Who may win the round, in the order they are tried (DP3): the reviewed advancers in the round's ranking
    (round_cut.round_ranking: by round score, ties by test mean, then the seeded draw), best first. The boss plays no
    round."""
    advancers = set(field_)
    return [h for h in dict.fromkeys(ranking) if h in advancers and h != BOSS_HOTKEY]


async def _notify(run: _Run, message: str) -> None:
    logger.info(message)
    if run.config.discord_url:
        try:
            await send_to_discord(run.config.discord_url, message)
        except Exception as e:  # noqa: BLE001 - the log line and the round result are the record
            logger.error(f"Failed to send the side round line: {e}")


async def _round_terms(run: _Run, n: int, task_id: str) -> bool:
    """One step of the round's score terms (round_terms.run_terms_step) for every player with a test vector: True once all
    are stored. Round 1: every entrant, no cap; round 2: up to 9."""
    tid, db = run.tournament_id, run.db
    vectors = await evals.get_round_vectors(tid, n, db)
    players: dict[str, str] = {}
    for hotkey in vectors:
        name = None if hotkey == BOSS_HOTKEY else await task_sql.get_expected_repo_name(UUID(task_id), hotkey, db)
        if name:
            players[hotkey] = _output_repo(name)
    means = {hotkey: _mean(vectors[hotkey]) for hotkey in players}
    sizes = {hotkey: len(vectors[hotkey]) for hotkey in players}
    parts = None
    item = stages.spec(stages.stage_of_round(n))
    if item.stage in pool.CHECKABLE_STAGES:
        candidates = (await run.source(item.stage.value)).candidates
        checkable = {c.id for c in candidates if c.checkable}
        tail = {c.id for c in candidates if c.tail}
        if checkable:  # information only (the cut reads the one mean): a plan that does not line up stores no parts
            plan = [qid for shard in await side_sql.get_side_eval_sets(tid, n, db) for qid in shard["question_ids"]]
            try:
                parts = {hotkey: round_terms.test_parts(plan, vectors[hotkey], checkable, tail) for hotkey in players}
            except ValueError as e:
                logger.error(f"Side round {n} of {tid}: no checkable / plain parts stored: {e}")
    elif item.ruled_share > 0:  # maths: the ruled and plain parts of the test split (information only)
        parts = await stage_rules.logged_round_test_parts(tid, n, {hotkey: vectors[hotkey] for hotkey in players}, db)
    return await round_terms.run_terms_step(tid, n, players, means, run.config, test_parts=parts, test_sizes=sizes)


async def _publish_round(run: _Run, item: stages.StageSpec, task_id: str, result: dict, field_: list[str]) -> str:
    """Pick the round's winner and publish the round once (side_sql.publish_side_round_result).

    field_ is the round's reviewed advancers (_review_field). Candidates (winner_candidates) are tried in the round's
    ranking (by round score): the first whose trained repo is full weights (its hub revision is pinned)
    wins, and its model is every player's start model in the next round. No regression check runs. Nobody qualifies:
    carried forward (the next round starts from this round's start model). The advancers advance either way, but a
    candidate whose repo is not full weights (an adapter, D10: full weights only) fails the round and is not carried to the
    next one. (An adapter upload's eval already fails, single_grpo_absolute FULL_WEIGHTS_ONLY_REASON, so it has no vector
    and is not in the cut; this check is the relay's own.)"""
    tid, n, db = run.tournament_id, item.round_number, run.db
    ranking = await round_cut.round_ranking(tid, n, db)
    tried: list[dict] = []
    winner: tuple[str, str, str | None] | None = None
    for hotkey in winner_candidates(field_, ranking):
        repo = _output_repo(await task_sql.get_expected_repo_name(UUID(task_id), hotkey, db))
        try:
            revision, rejection = await check_winner_model(repo)
        except Exception as e:  # noqa: BLE001 - hub error: not the candidate's fault, retried next cycle
            logger.warning(f"Side round {n} of {tid}: cannot check {repo} yet: {e}")
            return f"r{n}-hold"
        tried.append(dict(hotkey=hotkey, repo=repo, revision=None if rejection else revision, rejected=rejection))
        if rejection is None:
            winner = (hotkey, repo, revision)
            break
    published = await side_sql.publish_side_round_result(
        tid,
        n,
        db,
        winner_hotkey=winner[0] if winner else None,
        winner_repo=winner[1] if winner else None,
        winner_revision=winner[2] if winner else None,
        advanced_hotkeys=[h for h in field_ if h not in {t["hotkey"] for t in tried if t["rejected"]}],
        candidates_tried=tried,
    )
    if published:
        stage = item.stage.value
        if winner:
            line = f"winner {winner[0]}, {winner[1]}@{winner[2]}: every player of the next round starts from it"
        else:
            line = f"nobody had a full-weights model; the next round starts from {result['start_model_repo']} again"
        await _notify(run, f"Side tournament {tid}: round {n} ({stage}) published, {line}. Advancing: {', '.join(field_)}")
    return f"r{n}-published"


async def _final(run: _Run, last: dict, final_step, now: datetime) -> str:
    """The final (code round): round 2's advancers (its top stages.FINAL_FIELD, reviewed), from round 2's published start
    for the next round (its winner, or its start carried forward), then the crown of the best of them by round score against
    the boss's stored scores (final.run_final_step)."""
    tid, db = run.tournament_id, run.db
    n = last["round_number"]
    finalists = [h for h in last.get("advanced_hotkeys") or [] if h != BOSS_HOTKEY][: stages.FINAL_FIELD]
    if not finalists:
        logger.error(f"Side tournament {tid}: nobody reached the final")
        return "final-empty"
    start_repo, start_revision = side_sql.next_start_model(last)
    start = await side_sql.start_side_round(
        tid, FINAL_STAGE.round_number, FINAL_STAGE.stage.value, start_repo, db, start_model_revision=start_revision
    )
    verdict = await side_sql.get_side_final_verdict(tid, db)
    if verdict is not None:  # recorded by the final or by an operator
        await publish.await_sign_off(tid, verdict.get("winner_hotkey"), db)
        return "awaiting-sign-off"
    budget = final_stage_hours()
    over_budget = now > _utc(last["published_at"]) + timedelta(hours=budget)
    if over_budget and tid not in _OPERATOR_ALERTED and not await _crown_held(tid, db):
        # An alert, not a stop: the final keeps running (a benchmark is never stopped for time). run_final_step retries
        # failed training, evals and gates for ever, so an operator may end a final that cannot finish, once nothing of
        # it is running (final_operator refuses while a benchmark run is live).
        _OPERATOR_ALERTED.add(tid)
        message = (
            f"Side tournament {tid}: the final has not finished {budget} h after round {n}. It keeps running; if it cannot "
            f"finish, an operator may end it once no benchmark run of it is live: "
            f"python -m ops.tools.side_tournament.final_operator show|conclude|fail {tid}"
        )
        logger.error(message)
        if run.config.discord_url:
            try:
                await send_to_discord(run.config.discord_url, message)
            except Exception as e:  # noqa: BLE001 - the log line is the record
                logger.error(f"Failed to send the side final alert: {e}")
    answers_urls = await _answers_urls(run, FINAL_STAGE.stage.value, finalists, reviewed=True)
    if await final_step(tid, finalists, run.config, start_model_repo=start["start_model_repo"], answers_urls=answers_urls):
        verdict = await side_sql.get_side_final_verdict(tid, db)
        await publish.await_sign_off(tid, (verdict or {}).get("winner_hotkey"), db)
        return "awaiting-sign-off"
    return "final-over-budget" if over_budget else "final"


def tb2_hours() -> float:
    """Bot estimate of the TB2 crown runs on Lium: each model on a rental of its own, the challenger's and the boss
    reference's at once (background runs, gates._tb2_step), then each one's verification on a second rental
    (lium.tb2_verify_estimate_s)."""
    from validator.side_tournament import lium

    return (lium.tb2_run_estimate_s() + lium.tb2_verify_estimate_s()) / 3600


def final_stage_hours(environ: dict[str, str] | None = None) -> float:
    """The final's time budget in hours (SIDE_FINAL_STAGE_HOURS when set, a positive number), an alert threshold only: the
    finalists' training (FINAL_FIELD at once on the box: SIDE_FINAL_HOURS per wave), the code eval, the held-out term evals, then
    the crown benchmarks, whose two branches run at once: every Lium attempt of the crown runner at its estimate
    (lium.LIUM_RUN_ESTIMATE_S) and the Runpod slice, and TB2 when it runs (tb2_hours); the longer counts. Times
    SIDE_FINAL_BUDGET_MARGIN. A retry after a failure (gates.retry_delay_s) and a parked benchmark are not in it: those
    alert on their own."""
    environ = os.environ if environ is None else environ
    override = (environ.get(SIDE_FINAL_STAGE_HOURS_ENV) or "").strip()
    if override:
        try:
            value = float(override)
        except ValueError:
            value = float("nan")
        if math.isfinite(value) and value > 0:
            return value
        logger.error(f"{SIDE_FINAL_STAGE_HOURS_ENV}={override!r} is not a positive number of hours: the computed budget is used")
    from ops.tools.benchmarks import constants as bcst
    from validator.side_tournament import lium
    from validator.tournament import gpu_requirements as gpu

    at_once = max(1, gpu.SIDE_BOX_GPU_COUNT // gpu.SIDE_FINAL_GPU_REQUIREMENT.gpu_count)
    training = math.ceil(stages.FINAL_FIELD / at_once) * gpu.SIDE_FINAL_HOURS
    crown = lium.LIUM_ATTEMPTS * lium.LIUM_RUN_ESTIMATE_S / 3600 + SIDE_FINAL_VERIFY_HOURS
    tb2 = tb2_hours() if bcst.GATE_TB2_ENABLED else 0.0
    steps = training + SIDE_FINAL_EVAL_HOURS + SIDE_FINAL_GATE_HOURS + max(crown, tb2)
    return round(steps * SIDE_FINAL_BUDGET_MARGIN, 2)


async def _crown_held(tournament_id: str, db) -> bool:
    """The final's crown is held for human review (final.crown_hold_status): the hold has its own alert, so the budget
    alert (final_stage_hours) is not sent."""
    try:
        return await _final_module().crown_hold_status(tournament_id, db) is not None
    except Exception as e:  # noqa: BLE001 - unreadable: the operator alert stands
        logger.warning(f"Side tournament {tournament_id}: the crown hold could not be read: {e}")
        return False


async def _rule_cost_audit(run: _Run, result: dict) -> None:
    """One step of the round 1 winner's rule-cost audit (round_terms.run_rule_cost_step), information only: it runs beside
    the later rounds, never holds them, and does nothing once stored, without a winner or when it is off."""
    if not round_terms.RULE_COST_AUDIT_ENABLED or not result.get("winner_hotkey") or not result.get("winner_repo"):
        return
    try:
        await round_terms.run_rule_cost_step(run.tournament_id, result["winner_hotkey"], result["winner_repo"], run.config)
    except Exception as e:  # noqa: BLE001 - run_rule_cost_step never raises; belt and braces, the rounds go on
        logger.error(f"Side tournament {run.tournament_id}: the rule-cost audit step failed: {e}")


async def _rounds_and_final(run: _Run, r1_players: list[str] | None, final_step, now: datetime) -> str:
    tid, db = run.tournament_id, run.db
    previous: dict | None = None
    for item in CASCADE_ROUNDS:
        n = item.round_number
        result = await side_sql.get_side_round_result(tid, n, db)
        if result is not None and result.get("published_at"):
            previous = result
            if n == round_terms.RULE_COST_ROUND:
                await _rule_cost_audit(run, result)
            continue
        task_id = await _round_task_id(tid, n, db)
        if task_id is None:
            if previous is None:
                players, start = r1_players, (BASE_START_MODEL, None)
            else:
                players = [h for h in previous.get("advanced_hotkeys") or [] if h != BOSS_HOTKEY]
                start = side_sql.next_start_model(previous)
            if not players:
                logger.error(f"Side tournament {tid}: nobody to play round {n}")
                return f"r{n}-empty"
            return await _start_round(run, item, players, start)
        if not await side_sql.get_side_evals(tid, n, db):
            if not await _round_settled(task_id, db):
                return f"r{n}-training"
            try:
                await evals.collect_round_evals(tid, n, db)
            except evals.SideEvalError as e:
                logger.error(f"Side tournament {tid}: round {n} evals cannot be collected: {e}")
                return f"r{n}-hold"
            await tournament_sql.update_round_status(generate_round_id(tid, n), RoundStatus.COMPLETED, db)
            return f"r{n}-evals"
        if not await _round_terms(run, n, task_id):
            return f"r{n}-terms"
        cut = await _round_cut(run, n)
        field_ = await _review_field(run, n, cut, now)
        if field_ is None:
            return f"r{n}-review"
        if result is None:  # a round task with no start row (created outside the driver): store the task's start
            result = await side_sql.start_side_round(tid, n, item.stage.value, BASE_START_MODEL, db)
        return await _publish_round(run, item, task_id, result, field_)
    return await _final(run, previous, final_step, now)


async def run_side_tournament_step(tournament_id: str, config: Config, now: datetime | None = None) -> str:
    """Advance one side tournament by one step; returns the stage it worked on (for logs and tests)."""
    final = _final_module()
    now = _utc(now or datetime.now(timezone.utc))
    db = config.psql_db
    tournament = await tournament_sql.get_tournament(tournament_id, db)
    if tournament is None or tournament.tournament_type != TournamentType.CASCADE:
        return "skipped"
    if tournament.status == TournamentStatus.PENDING:
        await tournament_sql.activate_pending_tournament(tournament_id, db)
    elif tournament.status != TournamentStatus.ACTIVE:
        return "skipped"
    if tournament.winner_hotkey:
        return "awaiting-sign-off"  # played out: the human sign-off completes it (publish.await_sign_off)
    deadline = enrol_deadline(tournament.created_at)
    if now < deadline:
        await enrol.enrol_side_tournament(tournament_id, config, db, deadline, now)
        return "enrol"

    run = _Run(tournament_id, config)
    if not await _reveal_stage(run, deadline, now):
        return "reveal"
    if not await _entries(run):
        logger.warning(f"Side tournament {tournament_id} has no entrant left; it waits for the sign-off")
        await publish.await_sign_off(tournament_id, None, db)
        return "empty"

    run.pool_rows = {
        item.stage.value: await side_sql.get_side_pool(tournament_id, db, stage=item.stage.value) for item in stages.CASCADE
    }
    drawn = await _draw_pools(run)
    if drawn is not None:
        return drawn

    r1_players: list[str] | None = None
    if await _round_task_id(tournament_id, CASCADE_ROUNDS[0].round_number, db) is None:
        r1_players = await _prepare_miners(run, now)
        if r1_players is None:
            return "prepare"
        if not r1_players:
            logger.warning(f"Side tournament {tournament_id}: no miner is ready for round 1; it waits for the sign-off")
            await publish.await_sign_off(tournament_id, None, db)
            return "empty"
    return await _rounds_and_final(run, r1_players, final.run_final_step, now)


async def run_side_tournament_cycle(config: Config) -> None:
    """One pass over every pending or active side tournament. One tournament raising does not stop the others. First the
    latest completed tournament's winner repo is published (publish.py, the main tournaments' rule)."""
    await publish.publish_completed_winner(config)
    for status in (TournamentStatus.PENDING, TournamentStatus.ACTIVE):
        for tournament in await tournament_sql.get_tournaments_with_status(status, config.psql_db):
            if tournament.tournament_type != TournamentType.CASCADE:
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

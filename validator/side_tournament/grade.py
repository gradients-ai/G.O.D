"""Per-row grading of a stage's cleaned answers: grade, don't drop (decision 2026-12-26).

Every answer row is graded with its stage's grader and keeps its score under stages.ANSWER_ROW_SCORE_KEY ("score"), so a
wrong answer stays in the file the miner's script trains on, scored (off-policy GRPO needs the wrong rows too). Only rows
on a pool question and smuggling or encoded rows are dropped (clean.py, scan.py); grading never drops a row.

    stage   grader (the stage's reward function, run on the row's own question)      question extra it reads
    maths   validator.tasks.rewards.math_answer:math_boxed_answer_reward               answer (the gold \\boxed{} content)
    if      validator.tasks.rewards.if_checks:if_constraints_reward                    instruction_ids, kwargs, content
    code    validator.tasks.rewards.code_tests:code_tests_reward                       tests (stdin/stdout)

The graders are the round's reward functions, so a row's score is what the round's reward would give that completion.
Nothing a miner wrote is graded in the calling process (the validator's tournament runner):

  code         the rows are miners' programs: they run only in the code grader (validator.evaluation.code_grader,
               code_grading_runner(): `docker run --network none`), CODE_JOB_ROWS rows per CodeGradingJob (at most
               CODE_JOB_ROWS_PER_QUESTION of one question, the rows round-robin over their questions), each answers
               row a test row of its own with one sample, its score 1 - that row's per-example loss. One job at a time,
               in turn with the other files' jobs for the grader slot; once a file's jobs held the slot for
               CODE_FILE_GRADE_BUDGET_S the rows left keep no score (rows_not_graded) and the file is kept. No runner
               configured: GraderUnavailable. A runner that fails, or a job the grader could not grade: GraderFailed.
  maths, if    the stage's reward runs in one child process per call (multiprocessing spawn; its main thread, where
               math-verify's signal timeouts work), batch_rows rows per message, each batch bounded by
               CHILD_BATCH_TIMEOUT_S (the import by CHILD_START_TIMEOUT_S). A timeout kills the child; a timeout, a crash
               or a grader that raises is GraderFailed; a reward that cannot be imported there is GraderUnavailable.

Either way the call raises and no row is left half graded as 0: the driver then leaves the file uncleaned and retries.
A `grader` passed by the caller (tests) runs in the calling process, for any stage. A miner's own "score" key is never
kept: clean.clean_answers rebuilds every row.

The call per stage, after clean and before the scan (driver._clean_one, through driver.grade_answers):

    report = grade.grade_rows(stage, cleaned, question_extras)     # question id -> pool.Candidate.grading_extra()
    -> side_sql.mark_side_answers_cleaned(..., rows_scored=report.rows_scored, mean_row_score=report.mean_score)

A caller grading one file in several pieces (prep_worker.py) opens one grading(stage) session and calls its grade() per
piece, so the child process or the runner is set up once per file.
"""

import asyncio
import concurrent.futures
import importlib
import json
import multiprocessing
import os
import time
from collections import Counter
from collections.abc import Callable
from collections.abc import Iterator
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass

from validator.side_tournament import stages


SCORE_KEY = stages.ANSWER_ROW_SCORE_KEY
GRADE_BATCH_ROWS = 64  # rows per grader call of maths and IF (one message to the grading child)
CODE_JOB_ROWS = 1024  # answers rows per code grader container (one CodeGradingJob)
# Rows of one question in one code job at most: code_tests runs a question's rows one after another (its row lock), so
# this bounds a job's longest chain, and so its bound (code_job_timeout_seconds), whatever the file holds (D8: no cap on
# rows per id in a file). A file's rows are put into jobs round-robin over their questions (code_jobs).
CODE_JOB_ROWS_PER_QUESTION = 64
# A code answers file's grading time: the time its jobs hold the grader slot (GradingOutput.held_seconds; waiting for the
# slot is not counted, so a file queued behind other entrants' files is not cut short by them). No job of the file
# starts once it has used this: its rows left keep no score (GradeReport.rows_not_graded, stored with the file as
# side_submission_answers.rows_not_graded), as docs/miner_cascade.md states. The file itself is kept.
CODE_FILE_GRADE_BUDGET_S = float(os.getenv("SIDE_CODE_FILE_GRADE_BUDGET_SECONDS", "3600"))
CHILD_START_TIMEOUT_S = 300.0  # the grading child's start: spawn, imports, the reward's import (math-verify, sympy)
CHILD_BATCH_TIMEOUT_S = 600.0  # one batch of GRADE_BATCH_ROWS rows in the grading child
CHILD_STOP_TIMEOUT_S = 10.0
CODE_JOB_REPO = "side-answers"  # the repo label of a code answers job (the grader checks the generation is of it)
CODE_JOB_SEED_KEY = "side-answers"

# "module:function" of each stage's grader: the reward function body itself, not its RewardFunction factory.
STAGE_GRADERS: dict[stages.Stage, str] = {
    stages.Stage.MATHS: "validator.tasks.rewards.math_answer:math_boxed_answer_reward",
    stages.Stage.IF: "validator.tasks.rewards.if_checks:if_constraints_reward",
    stages.Stage.CODE: "validator.tasks.rewards.code_tests:code_tests_reward",
}
# Stages whose rows are programs: graded in the code grader only, never in a process of the validator.
SANDBOXED_STAGES = frozenset({stages.Stage.CODE})

Grader = Callable[..., list[float]]  # grader(completions, extra_data=[...]) -> one score per completion


class GraderUnavailable(RuntimeError):
    """The stage's grader cannot run: its reward cannot be imported (a dependency such as math-verify is missing), or no
    code grader is configured."""


class GradingTimedOut(RuntimeError):
    """The file's grading passed its time budget (Grading.deadline): the file is rejected, not retried."""


class GraderFailed(RuntimeError):
    """The grader ran and did not grade: it raised, crashed, ran past its bound, or returned no usable result. An
    infrastructure failure, never a row's 0."""


@dataclass
class GradeReport:
    rows: int = 0
    rows_scored: int = 0
    rows_correct: int = 0  # score >= 1.0
    rows_without_question: int = 0  # no extra for the row's id: kept, not scored
    rows_not_graded: int = 0  # code: not graded within the file's grading time (CODE_FILE_GRADE_BUDGET_S): kept, not scored
    grading_seconds: float = 0.0  # code: the time the file's jobs held the grader slot
    score_sum: float = 0.0

    @property
    def mean_score(self) -> float | None:
        """The mean score of the scored rows (side_submission_answers.mean_row_score); None when none was scored."""
        return self.score_sum / self.rows_scored if self.rows_scored else None


def _load(spec: str) -> Grader:
    module, _, name = spec.partition(":")
    return getattr(importlib.import_module(module), name)


def stage_grader(stage: stages.Stage | str) -> Grader:
    """The stage's reward function, imported here. Only for a stage whose rows are not programs: a code row is never run
    in this process (ValueError)."""
    stage = stages.as_stage(stage)
    if stage in SANDBOXED_STAGES:
        raise ValueError(f"The {stage.value} stage is graded in the code grader only, never in this process")
    try:
        return _load(STAGE_GRADERS[stage])
    except (ImportError, AttributeError) as e:
        raise GraderUnavailable(f"The {stage.value} grader {STAGE_GRADERS[stage]} is not available: {e}") from e


def _extra(extra) -> dict | None:
    if isinstance(extra, str):
        try:
            extra = json.loads(extra)
        except ValueError:
            return None
    return extra if isinstance(extra, dict) else None


def _score(value) -> float:
    """A grader's score clipped to [0, 1]; anything unusable is 0.0."""
    try:
        score = float(value)
    except (TypeError, ValueError):
        return 0.0
    return min(1.0, max(0.0, score)) if score == score else 0.0


# --- maths and IF: the reward in a child process ----------------------------------------------------------------------


def _child_main(conn, spec: str) -> None:
    """The grading child: import the reward, then grade each (completions, extras) batch it is sent until None."""
    try:
        function = _load(spec)
    except (ImportError, AttributeError) as e:
        conn.send(("unavailable", f"{type(e).__name__}: {e}"))
        return
    conn.send(("ready", None))
    while True:
        message = conn.recv()
        if message is None:
            return
        completions, extras = message
        try:
            conn.send(("ok", list(function(completions, extra_data=extras))))
        except Exception as e:  # noqa: BLE001 - reported to the parent, which raises GraderFailed
            conn.send(("error", f"{type(e).__name__}: {e}"))


class _ChildGrader:
    """A stage's reward in a spawned child process; each call is one batch, bounded by batch_timeout_s."""

    def __init__(self, stage: stages.Stage, start_timeout_s: float, batch_timeout_s: float):
        self.stage = stage
        self.batch_timeout_s = batch_timeout_s
        context = multiprocessing.get_context("spawn")
        self._conn, child_conn = context.Pipe()
        self._process = context.Process(
            target=_child_main, args=(child_conn, STAGE_GRADERS[stage]), name=f"side-grade-{stage.value}"
        )
        self._process.start()
        child_conn.close()
        try:
            kind, detail = self._receive(start_timeout_s, "start")
        except BaseException:
            self.close()
            raise
        if kind == "unavailable":
            self.close()
            raise GraderUnavailable(f"The {stage.value} grader {STAGE_GRADERS[stage]} is not available: {detail}")
        if kind != "ready":
            self.close()
            raise GraderFailed(f"The {stage.value} grading child did not start: {kind} {detail}")

    def _receive(self, timeout_s: float, what: str):
        if not self._conn.poll(timeout_s):
            self._kill()
            raise GraderFailed(f"The {self.stage.value} grading child ran past {timeout_s:.0f} s ({what}); killed")
        try:
            return self._conn.recv()
        except (EOFError, OSError) as e:
            self._process.join(CHILD_STOP_TIMEOUT_S)
            raise GraderFailed(
                f"The {self.stage.value} grading child died ({what}, exit code {self._process.exitcode}): {e!r}"
            ) from e

    def __call__(self, completions: list[str], extra_data: list[dict]) -> list:
        try:
            self._conn.send((completions, extra_data))
        except (OSError, ValueError) as e:
            self._kill()
            raise GraderFailed(f"The {self.stage.value} grading child cannot be sent a batch: {e!r}") from e
        kind, detail = self._receive(self.batch_timeout_s, f"a batch of {len(completions)} rows")
        if kind != "ok":
            raise GraderFailed(f"The {self.stage.value} grader failed on a batch: {detail}")
        return detail

    def _kill(self) -> None:
        if self._process.is_alive():
            self._process.kill()
        self._process.join(CHILD_STOP_TIMEOUT_S)

    def close(self) -> None:
        if self._process.is_alive():
            try:
                self._conn.send(None)
            except (OSError, ValueError):
                pass
            self._process.join(CHILD_STOP_TIMEOUT_S)
        self._kill()
        self._conn.close()


# --- code: the code grader's `--network none` container ----------------------------------------------------------------


def _code_runner():
    """The configured code grading runner (validator.evaluation.code_grader); GraderUnavailable when there is none."""
    from validator.evaluation import code_grader

    try:
        return code_grader.code_grading_runner()
    except code_grader.CodeGraderNotConfigured as e:
        raise GraderUnavailable(f"The code stage needs the code grader: {e}") from e


def code_job(completions: list[str], extras: list[dict], cpus: int):
    """The CodeGradingJob of one batch of code answers rows: each row a test row (its question's extra, its tests) with
    one sample, the row's completion, in the fields a generate-only pod would have reported for it."""
    from core.models.dataset_models import GrpoDatasetType
    from validator.evaluation import code_grading
    from validator.evaluation import constants as vcst
    from validator.evaluation import grpo_generation
    from validator.tasks.datasets.constants import STANDARD_GRPO_EXTRA_COLUMN
    from validator.tasks.datasets.constants import STANDARD_GRPO_PROMPT_COLUMN
    from validator.tasks.rewards.code_tests import code_tests_reward_function

    close = vcst.GRPO_REASONING_CLOSE_TAG
    rows = [
        grpo_generation.GrpoEvalRow(prompt=f"answers row {index}", extra=extra, extra_raw=json.dumps(extra, sort_keys=True))
        for index, extra in enumerate(extras)
    ]
    settings = grpo_generation.generation_settings().model_copy(update={"samples_per_prompt": 1})
    generation = code_grading.CodeGeneration(
        repo=CODE_JOB_REPO,
        seed_key=CODE_JOB_SEED_KEY,
        is_finetune=False,
        chat_template_sha256="none",
        prompts_sha256=code_grading.prompts_sha256([row.prompt for row in rows]),
        settings=settings,
        prompt_opens_reasoning=[False] * len(rows),
        samples=[
            [
                code_grading.GeneratedSample(
                    answer=grpo_generation.answer_text(completion),
                    closed_reasoning=close in completion,
                    capped=False,
                    seed=grpo_generation.sample_seed(CODE_JOB_SEED_KEY, index, 0),
                )
            ]
            for index, completion in enumerate(completions)
        ],
    )
    dataset_type = GrpoDatasetType(
        field_prompt=STANDARD_GRPO_PROMPT_COLUMN,
        extra_column=STANDARD_GRPO_EXTRA_COLUMN,
        reward_functions=[code_tests_reward_function(1.0)],
    )
    return code_grading.CodeGradingJob(
        repo=CODE_JOB_REPO,
        dataset_type=dataset_type,
        rows=rows,
        generation=generation,
        cpus=cpus,
        grading_timeout_seconds=code_job_timeout_seconds([row.extra_raw for row in rows], cpus),
    )


def code_job_timeout_seconds(extras_raw: list[str], cpus: int) -> float:
    """The bound of a code answers job: code_grading.grading_timeout_seconds of its rows, or more when rows share a
    question: code_tests runs the rows of one question (the same tests) one after another, never at once, so the longest
    such chain takes its rows' sample budgets end to end whatever the CPUs."""
    from validator.evaluation import code_grading
    from validator.evaluation import constants as vcst
    from validator.tasks.rewards.code_tests import SAMPLE_BUDGET_S

    chain = max(Counter(extras_raw).values(), default=0)
    return max(code_grading.grading_timeout_seconds(len(extras_raw), cpus), chain * SAMPLE_BUDGET_S * vcst.CODE_GRADING_HEADROOM)


def _job_scores(output, n_rows: int) -> list[float]:
    from validator.evaluation.grpo_scoring import GrpoEvalSuccess

    if output.evaluation_error is not None or output.result is None:
        raise GraderFailed(f"The code grader could not grade the answers rows: {output.evaluation_error or 'no result'}")
    try:
        result = GrpoEvalSuccess.model_validate(output.result)
    except ValueError as e:
        raise GraderFailed(f"The code grader returned an unreadable result: {e}") from e
    if len(result.per_example_losses) != n_rows:
        raise GraderFailed(f"The code grader gave {len(result.per_example_losses)} scores for {n_rows} rows")
    return [1.0 - loss for loss in result.per_example_losses]


def _question_key(extra: dict) -> str:
    return json.dumps(extra, sort_keys=True)  # the job's extra_raw: what code_tests' row lock and the bound go by


def round_robin(pending: list[tuple[dict, dict]]) -> list[tuple[dict, dict]]:
    """The rows in turn over their questions: every question's first row (in file order), then every second, ..."""
    rank: Counter = Counter()
    keyed = []
    for index, item in enumerate(pending):
        key = _question_key(item[1])
        keyed.append((rank[key], index, item))
        rank[key] += 1
    return [item for *_, item in sorted(keyed, key=lambda entry: entry[:2])]


def code_jobs(pending: list[tuple[dict, dict]]) -> list[list[tuple[dict, dict]]]:
    """The code jobs of rows, round-robin over their questions (round_robin), each at most CODE_JOB_ROWS rows and at most
    CODE_JOB_ROWS_PER_QUESTION rows of one question."""
    jobs: list[list[tuple[dict, dict]]] = []
    current: list[tuple[dict, dict]] = []
    counts: Counter = Counter()
    for item in round_robin(pending):
        key = _question_key(item[1])
        if len(current) >= CODE_JOB_ROWS or counts[key] >= CODE_JOB_ROWS_PER_QUESTION:
            jobs.append(current)
            current, counts = [], Counter()
        current.append(item)
        counts[key] += 1
    if current:
        jobs.append(current)
    return jobs


async def _grade_code_jobs(runner, batches: list[tuple[list[str], list[dict]]]) -> list[tuple[list[float], float | None]]:
    """Every batch as its own job, at once (the runner bounds its containers); the first failure cancels the rest. Per
    batch (scores, the seconds its job held the grader slot, None when the runner does not say)."""

    async def one(completions, extras):
        try:
            output = await runner.grade(code_job(completions, extras, runner.cpus))
        except GraderFailed:
            raise
        except Exception as e:  # noqa: BLE001 - any runner failure is the grader's, never the rows'
            raise GraderFailed(f"The code grader failed on {len(completions)} answers rows: {e}") from e
        return _job_scores(output, len(completions)), getattr(output, "held_seconds", None)

    tasks = [asyncio.ensure_future(one(completions, extras)) for completions, extras in batches]
    try:
        return await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


def _run_async(coroutine_factory):
    """Run a coroutine to its end from sync code, in a thread of its own when this thread already runs a loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coroutine_factory())
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(lambda: asyncio.run(coroutine_factory())).result()


# --- the session --------------------------------------------------------------------------------------------------------


class Grading:
    """One stage's grading session (grading()): grade() sets the scores of rows in place and adds them to report. The
    grading child or the code runner is set up on the first row to grade, so a file with none needs neither."""

    def __init__(
        self,
        stage: stages.Stage,
        grader: Grader | None,
        batch_rows: int,
        deadline: float | None = None,
        code_budget_s: float | None = None,
    ):
        self.stage = stage
        # time.monotonic() past which no new batch starts (GradingTimedOut); not for code rows, which have code_budget_s
        self.deadline = deadline
        self.code_budget_s = CODE_FILE_GRADE_BUDGET_S if code_budget_s is None else code_budget_s
        self.report = GradeReport()
        self._grader = grader
        self._batch_rows = max(1, batch_rows)
        self._child: _ChildGrader | None = None
        self._runner = None

    def _apply(self, batch: list[tuple[dict, dict]], scores) -> None:
        scores = list(scores)
        if len(scores) != len(batch):
            raise ValueError(f"The {self.stage.value} grader gave {len(scores)} scores for {len(batch)} rows")
        for (row, _), value in zip(batch, scores, strict=True):
            row[SCORE_KEY] = _score(value)
            self.report.rows_scored += 1
            self.report.rows_correct += row[SCORE_KEY] >= 1.0
            self.report.score_sum += row[SCORE_KEY]

    def _check_deadline(self) -> None:
        if self.deadline is not None and time.monotonic() > self.deadline:
            raise GradingTimedOut(f"grading passed its time budget after {self.report.rows_scored} rows")

    def _grade_code(self, pending: list[tuple[dict, dict]]) -> None:
        """One job at a time (code_jobs), each waiting its turn for the grader slot; none starts once the file's jobs
        held the slot for code_budget_s: those rows keep no score (rows_not_graded)."""
        for batch in code_jobs(pending):
            if self.report.grading_seconds >= self.code_budget_s:
                self.report.rows_not_graded += len(batch)
                continue
            if self._runner is None:
                self._runner = _code_runner()
            payload = [([row["completion"] for row, _ in batch], [extra for _, extra in batch])]
            started = time.monotonic()
            [(scores, held)] = _run_async(lambda: _grade_code_jobs(self._runner, payload))
            self.report.grading_seconds += time.monotonic() - started if held is None else held
            self._apply(batch, scores)

    def grade(self, rows: list[dict], question_extras: Mapping[str, object]) -> None:
        self.report.rows += len(rows)
        pending: list[tuple[dict, dict]] = []
        for row in rows:
            row.pop(SCORE_KEY, None)
            extra = _extra(question_extras.get(str(row["id"])))
            if extra is None:
                self.report.rows_without_question += 1
                continue
            pending.append((row, extra))
        if not pending:
            return
        if self._grader is None and self.stage in SANDBOXED_STAGES:
            self._grade_code(pending)
            return
        if self._grader is None and self._child is None:
            self._child = _ChildGrader(self.stage, CHILD_START_TIMEOUT_S, CHILD_BATCH_TIMEOUT_S)
        function = self._grader or self._child
        for start in range(0, len(pending), self._batch_rows):
            self._check_deadline()
            batch = pending[start : start + self._batch_rows]
            self._apply(batch, function([row["completion"] for row, _ in batch], extra_data=[extra for _, extra in batch]))

    def close(self) -> None:
        if self._child is not None:
            self._child.close()
            self._child = None


@contextmanager
def grading(
    stage: stages.Stage | str,
    grader: Grader | None = None,
    batch_rows: int = GRADE_BATCH_ROWS,
    deadline: float | None = None,
    code_budget_s: float | None = None,
) -> Iterator[Grading]:
    """A grading session for one stage file (see the module docstring for where each stage's rows are graded). deadline
    (time.monotonic()): no batch starts after it, GradingTimedOut instead; a running batch keeps its own timeout. Code
    rows have the file's grading time instead (code_budget_s, default CODE_FILE_GRADE_BUDGET_S): rows left when it is
    used keep no score (rows_not_graded), the file is kept."""
    session = Grading(stages.as_stage(stage), grader, batch_rows, deadline, code_budget_s)
    try:
        yield session
    finally:
        session.close()


def grade_rows(
    stage: stages.Stage | str,
    rows: list[dict],
    question_extras: Mapping[str, object],
    grader: Grader | None = None,
    batch_rows: int = GRADE_BATCH_ROWS,
) -> GradeReport:
    """Set rows[i]["score"] in place for every row whose question id has an extra (its question's grading data), graded by
    the stage's grader in batches. A row without one keeps no score and is counted in rows_without_question (clean has
    already dropped unknown ids, so this is a question whose data is missing). A grader that raises, fails or times out
    on a batch fails the whole call: a stage's file is stored either fully graded or not at all, and the caller retries."""
    with grading(stage, grader, batch_rows) as session:
        session.grade(rows, question_extras)
    return session.report

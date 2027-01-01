"""Per-row grading of a stage's cleaned answers: grade, don't drop (decision 2026-12-26).

Every answer row is graded with its stage's grader and keeps its score under stages.ANSWER_ROW_SCORE_KEY ("score"), so a
wrong answer stays in the file the miner's script trains on, scored (off-policy GRPO needs the wrong rows too). Only rows
on a pool question and smuggling or encoded rows are dropped (clean.py, scan.py); grading never drops a row.

    stage   grader (the stage's reward function, run on the row's own question)      question extra it reads
    maths   validator.tasks.rewards.math_answer:math_boxed_answer_reward               answer (the gold \\boxed{} content)
    if      validator.tasks.rewards.if_checks:if_constraints_reward                    instruction_ids, kwargs, content
    code    validator.tasks.rewards.code_tests:code_tests_reward                       tests (stdin/stdout)

The graders are the round's reward functions, so a row's score is what the round's reward would give that completion.
Each is imported on first use (GraderUnavailable when it cannot be, e.g. math-verify missing: the driver then leaves
the file uncleaned and retries); tests may pass their own grader. A miner's own "score" key is never kept:
clean.clean_answers rebuilds every row.

The call per stage, after clean and before the scan (driver._clean_one, through driver.grade_answers):

    report = grade.grade_rows(stage, cleaned, question_extras)     # question id -> pool.Candidate.grading_extra()
    -> side_sql.mark_side_answers_cleaned(..., rows_scored=report.rows_scored, mean_row_score=report.mean_score)
"""

import importlib
import json
from collections.abc import Callable
from collections.abc import Mapping
from dataclasses import dataclass

from validator.side_tournament import stages


SCORE_KEY = stages.ANSWER_ROW_SCORE_KEY
GRADE_BATCH_ROWS = 64  # rows per grader call (the code grader runs its tests in parallel within one call)

# "module:function" of each stage's grader: the reward function body itself, not its RewardFunction factory.
STAGE_GRADERS: dict[stages.Stage, str] = {
    stages.Stage.MATHS: "validator.tasks.rewards.math_answer:math_boxed_answer_reward",
    stages.Stage.IF: "validator.tasks.rewards.if_checks:if_constraints_reward",
    stages.Stage.CODE: "validator.tasks.rewards.code_tests:code_tests_reward",
}

Grader = Callable[..., list[float]]  # grader(completions, extra_data=[...]) -> one score per completion


class GraderUnavailable(RuntimeError):
    """The stage's grader cannot be imported (not built yet, or a dependency such as math-verify is missing)."""


@dataclass
class GradeReport:
    rows: int = 0
    rows_scored: int = 0
    rows_correct: int = 0  # score >= 1.0
    rows_without_question: int = 0  # no extra for the row's id: kept, not scored
    score_sum: float = 0.0

    @property
    def mean_score(self) -> float | None:
        """The mean score of the scored rows (side_submission_answers.mean_row_score); None when none was scored."""
        return self.score_sum / self.rows_scored if self.rows_scored else None


def stage_grader(stage: stages.Stage | str) -> Grader:
    module, _, name = STAGE_GRADERS[stages.as_stage(stage)].partition(":")
    try:
        return getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError) as e:
        raise GraderUnavailable(f"The {stages.as_stage(stage).value} grader {module}:{name} is not available: {e}") from e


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


def grade_rows(
    stage: stages.Stage | str,
    rows: list[dict],
    question_extras: Mapping[str, object],
    grader: Grader | None = None,
    batch_rows: int = GRADE_BATCH_ROWS,
) -> GradeReport:
    """Set rows[i]["score"] in place for every row whose question id has an extra (its question's grading data), graded by
    the stage's grader in batches. A row without one keeps no score and is counted in rows_without_question (clean has
    already dropped unknown ids, so this is a question whose data is missing). A grader that raises on a batch fails the
    whole call: a stage's file is stored either fully graded or not at all, and the caller retries."""
    grader = grader or stage_grader(stage)
    report = GradeReport(rows=len(rows))
    batch: list[tuple[dict, dict]] = []

    def flush() -> None:
        if not batch:
            return
        scores = grader([row["completion"] for row, _ in batch], extra_data=[extra for _, extra in batch])
        if len(scores) != len(batch):
            raise ValueError(f"The {stages.as_stage(stage).value} grader gave {len(scores)} scores for {len(batch)} rows")
        for (row, _), value in zip(batch, scores, strict=True):
            row[SCORE_KEY] = _score(value)
            report.rows_scored += 1
            report.rows_correct += row[SCORE_KEY] >= 1.0
            report.score_sum += row[SCORE_KEY]
        batch.clear()

    for row in rows:
        row.pop(SCORE_KEY, None)
        extra = _extra(question_extras.get(str(row["id"])))
        if extra is None:
            report.rows_without_question += 1
            continue
        batch.append((row, extra))
        if len(batch) >= batch_rows:
            flush()
    flush()
    return report

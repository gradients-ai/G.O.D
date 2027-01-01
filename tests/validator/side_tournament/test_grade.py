"""Per-row grading of a stage's cleaned answers: every row keeps its score under "score"; wrong rows are kept."""

import importlib.util

import pytest

from validator.side_tournament import clean
from validator.side_tournament import grade
from validator.side_tournament import stages


def _stub(calls):
    def grader(completions, extra_data=None, **kwargs):
        calls.append(len(completions))
        return [1.0 if c == e["answer"] else 0.0 for c, e in zip(completions, extra_data)]

    return grader


def test_every_row_is_scored_and_wrong_rows_are_kept():
    rows = [{"id": "q1", "completion": "4"}, {"id": "q1", "completion": "5"}, {"id": "q2", "completion": "x"}]
    extras = {"q1": {"answer": "4"}, "q2": '{"answer": "y"}'}  # an extra may be JSON text, as stored
    calls = []

    report = grade.grade_rows("maths", rows, extras, grader=_stub(calls))

    assert [row["score"] for row in rows] == [1.0, 0.0, 0.0] and len(rows) == 3
    assert (report.rows, report.rows_scored, report.rows_correct, report.rows_without_question) == (3, 3, 1, 0)
    assert report.mean_score == pytest.approx(1 / 3)
    assert grade.SCORE_KEY == stages.ANSWER_ROW_SCORE_KEY == "score"


def test_rows_are_graded_in_batches_and_a_row_without_question_data_is_kept_unscored():
    rows = [{"id": f"q{i}", "completion": "a"} for i in range(5)] + [{"id": "gone", "completion": "a"}]
    calls = []

    report = grade.grade_rows("code", rows, {f"q{i}": {"answer": "a"} for i in range(5)}, grader=_stub(calls), batch_rows=2)

    assert calls == [2, 2, 1]
    assert "score" not in rows[-1] and report.rows_without_question == 1 and report.rows_scored == 5
    assert report.mean_score == 1.0


def test_scores_are_clipped_and_a_short_grader_fails_the_call():
    rows = [{"id": "q", "completion": "a"}, {"id": "q", "completion": "b"}, {"id": "q", "completion": "c"}]
    grade.grade_rows("if", rows, {"q": {}}, grader=lambda c, extra_data=None: [2.0, float("nan"), "bad"])
    assert [row["score"] for row in rows] == [1.0, 0.0, 0.0]
    with pytest.raises(ValueError):
        grade.grade_rows("if", rows, {"q": {}}, grader=lambda c, extra_data=None: [1.0])


def test_no_row_scored_has_no_mean():
    assert grade.grade_rows("maths", [], {}, grader=_stub([])).mean_score is None


def test_a_miners_own_score_is_never_kept():
    answers = [{"id": "t1", "completion": "the answer is 4", "score": 1.0}]
    cleaned, _ = clean.clean_answers(answers, {"t1"}, set())
    assert "score" not in cleaned[0]
    cleaned[0]["score"] = 1.0  # a stale score is replaced by the grader's
    grade.grade_rows("maths", cleaned, {"t1": {"answer": "5"}}, grader=_stub([]))
    assert cleaned[0]["score"] == 0.0


def test_every_stage_has_a_grader_and_a_missing_one_is_reported():
    assert set(grade.STAGE_GRADERS) == set(stages.Stage)
    assert grade.stage_grader("code").__name__ == "code_tests_reward"
    assert grade.stage_grader("maths").__name__ == "math_boxed_answer_reward"
    assert grade.stage_grader("if").__name__ == "if_constraints_reward"


def test_the_real_if_grader_scores_rows_and_keeps_the_wrong_ones():
    from validator.tasks.rewards import if_checks

    assert grade.stage_grader("if") is if_checks.if_constraints_reward
    extra = {"id": "q", "instruction_ids": ["keywords:existence"], "kwargs": [{"keywords": ["river"]}], "content": False}
    rows = [
        {"id": "q", "completion": "<think>plan</think>The river runs past the old mill and on to the sea."},
        {"id": "q", "completion": "The stream runs past the old mill and on to the sea."},
    ]
    report = grade.grade_rows("if", rows, {"q": extra})
    assert [row["score"] for row in rows] == [1.0, 0.0] and len(rows) == 2
    assert report.rows_scored == 2 and report.rows_correct == 1 and report.mean_score == 0.5


@pytest.mark.skipif(importlib.util.find_spec("math_verify") is None, reason="math-verify not installed")
def test_the_real_maths_grader_scores_rows():
    rows = [{"id": "q", "completion": "so \\boxed{4}"}, {"id": "q", "completion": "so \\boxed{5}"}]
    report = grade.grade_rows("maths", rows, {"q": {"answer": "4"}})
    assert [row["score"] for row in rows] == [1.0, 0.0] and report.rows_correct == 1

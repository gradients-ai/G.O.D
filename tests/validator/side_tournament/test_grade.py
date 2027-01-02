"""Per-row grading of a stage's cleaned answers: every row keeps its score under "score"; wrong rows are kept. Code rows
are graded only in the code grader (a fake runner here), maths and IF rows in a child process."""

import asyncio
import importlib.util
import json
import multiprocessing
import os
import subprocess
import sys
import threading
import time

import pytest

from validator.evaluation import code_grader
from validator.evaluation import code_grading
from validator.evaluation import constants as vcst
from validator.evaluation.evaluators import grpo_absolute
from validator.evaluation.grpo_rewards import LoadedRewardFunction
from validator.side_tournament import clean
from validator.side_tournament import grade
from validator.side_tournament import stages
from validator.tasks.rewards import code_tests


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


def test_every_stage_has_a_grader_and_code_is_never_loaded_in_process():
    assert set(grade.STAGE_GRADERS) == set(stages.Stage)
    assert grade.STAGE_GRADERS[stages.Stage.CODE].endswith(":code_tests_reward")
    assert grade.stage_grader("maths").__name__ == "math_boxed_answer_reward"
    assert grade.stage_grader("if").__name__ == "if_constraints_reward"
    with pytest.raises(ValueError, match="code grader only"):
        grade.stage_grader("code")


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


# --- maths and IF: in a child process ---------------------------------------------------------------------------------


def _hang(completions, extra_data=None):
    time.sleep(3600)


def _crash(completions, extra_data=None):
    os._exit(7)


def _raise(completions, extra_data=None):
    raise RuntimeError("grader broke")


def _grade_with(monkeypatch, spec, **timeouts):
    monkeypatch.setitem(grade.STAGE_GRADERS, stages.Stage.IF, spec)
    for name, value in timeouts.items():
        monkeypatch.setattr(grade, name, value)
    rows = [{"id": "q", "completion": "a"}]
    return grade.grade_rows("if", rows, {"q": {}})


def test_the_default_if_grader_runs_in_a_child_not_in_this_process(monkeypatch):
    from validator.tasks.rewards import if_checks

    def in_process(*args, **kwargs):
        raise AssertionError("the IF reward ran in the validator process")

    monkeypatch.setattr(if_checks, "if_constraints_reward", in_process)  # the child imports its own, unpatched
    extra = {"id": "q", "instruction_ids": ["keywords:existence"], "kwargs": [{"keywords": ["river"]}], "content": False}
    rows = [{"id": "q", "completion": "The river runs."}, {"id": "q", "completion": "The stream runs."}]
    report = grade.grade_rows("if", rows, {"q": extra})
    assert [row["score"] for row in rows] == [1.0, 0.0] and report.rows_correct == 1
    assert not multiprocessing.active_children()


def test_a_hanging_grader_child_is_killed_and_the_call_raises(monkeypatch):
    started = time.monotonic()
    with pytest.raises(grade.GraderFailed, match="ran past 3 s"):
        _grade_with(monkeypatch, f"{__name__}:_hang", CHILD_BATCH_TIMEOUT_S=3.0)
    assert time.monotonic() - started < 60
    assert not multiprocessing.active_children()


def test_a_crashing_or_raising_grader_child_raises_never_a_zero(monkeypatch):
    with pytest.raises(grade.GraderFailed, match="exit code 7"):
        _grade_with(monkeypatch, f"{__name__}:_crash")
    with pytest.raises(grade.GraderFailed, match="grader broke"):
        _grade_with(monkeypatch, f"{__name__}:_raise")
    with pytest.raises(grade.GraderUnavailable):
        _grade_with(monkeypatch, "no_such_module_here:reward")
    assert not multiprocessing.active_children()


def test_a_file_with_nothing_to_grade_starts_no_child_and_needs_no_runner(monkeypatch):
    monkeypatch.delenv(vcst.CODE_GRADER_BACKEND_ENV, raising=False)
    assert grade.grade_rows("if", [{"id": "gone", "completion": "a"}], {}).rows_without_question == 1
    assert grade.grade_rows("code", [], {}).rows == 0


# --- code: through the code grader only -------------------------------------------------------------------------------


def _loss(answer: str) -> float:
    return 0.0 if "correct" in answer else 1.0


class FakeRunner:
    """A code grading runner that checks each job as the container would (check_generation, score_generation on the
    job's rows and settings) and grades a sample 1.0 when its answer says "correct"."""

    cpus = 4

    def __init__(self):
        self.jobs: list[code_grading.CodeGradingJob] = []

    async def grade(self, job: code_grading.CodeGradingJob) -> code_grading.CodeGradingOutput:
        self.jobs.append(job)
        await asyncio.sleep(0)
        code_grading.check_generation(job.generation, job.repo, job.rows)

        def stub_grade(chunks):
            return [[[1.0 - _loss(answer)] for answer in row] for chunk in chunks for row in chunk.completions]

        loaded = [LoadedRewardFunction(index=0, name="code_tests", weight=1.0, func=print, supports_extra=True)]
        entry = grpo_absolute.score_generation(
            job.repo, job.rows, job.dataset_type, loaded, job.generation.settings, job.generation.as_output(), stub_grade
        )
        return code_grading.CodeGradingOutput(result=entry)


@pytest.fixture
def no_program_runs_here(monkeypatch):
    """Fails the test when code_tests_reward is entered in this process (any thread: a profile hook on its code object;
    the function itself stays, so the job still carries its source) or when any subprocess is started here."""
    entered = []
    target = code_tests.code_tests_reward.__code__

    def profile(frame, event, arg):
        if event == "call" and frame.f_code is target:
            entered.append(threading.current_thread().name)

    def refuse(*args, **kwargs):
        raise AssertionError("a code answers row ran in the validator process")

    monkeypatch.setattr(subprocess, "Popen", refuse)
    previous = sys.getprofile()
    sys.setprofile(profile)
    threading.setprofile(profile)
    try:
        yield entered
    finally:
        sys.setprofile(previous)
        threading.setprofile(None)
    assert entered == [], f"code_tests_reward ran in-process in {entered}"


def test_code_rows_are_graded_only_through_the_code_grader(monkeypatch, no_program_runs_here):
    runner = FakeRunner()
    monkeypatch.setattr(code_grader, "code_grading_runner", lambda: runner)
    monkeypatch.setattr(grade, "CODE_JOB_ROWS", 2)
    extras = {"q1": {"tests": [{"input": "1", "output": "1"}]}, "q2": '{"tests": []}'}
    rows = [
        {"id": "q1", "completion": "<think>```python\nprint(0)\n```</think>correct ```python\nprint(1)\n```"},
        {"id": "q1", "completion": "wrong"},
        {"id": "gone", "completion": "correct"},
        {"id": "q2", "completion": "correct"},
        {"id": "q1", "completion": "<think>correct, in the reasoning only</think>no"},
    ]

    report = grade.grade_rows("code", rows, extras)

    assert [row.get("score") for row in rows] == [1.0, 0.0, None, 1.0, 0.0]
    assert (report.rows, report.rows_scored, report.rows_correct, report.rows_without_question) == (5, 4, 2, 1)
    assert [len(job.rows) for job in runner.jobs] == [2, 2]
    job = runner.jobs[0]
    assert code_tests.uses_code_tests_reward(job.dataset_type.reward_functions)
    assert job.rows[0].extra == extras["q1"] and job.generation.settings.samples_per_prompt == 1
    assert job.generation.samples[0][0].answer == "correct ```python\nprint(1)\n```"
    assert job.generation.samples[0][0].closed_reasoning
    assert job.grading_timeout_seconds == code_grading.grading_timeout_seconds(2, runner.cpus)
    assert runner.jobs[0].rows[1].extra == {"tests": []}  # stored JSON text, parsed; q2 before q1's second row (in turn)


def test_code_without_a_configured_grader_is_unavailable_and_runs_nothing(monkeypatch, no_program_runs_here):
    monkeypatch.delenv(vcst.CODE_GRADER_BACKEND_ENV, raising=False)
    rows = [{"id": "q", "completion": "```python\nprint(1)\n```"}]
    with pytest.raises(grade.GraderUnavailable, match="code grader"):
        grade.grade_rows("code", rows, {"q": {"tests": [{"input": "", "output": "1"}]}})
    assert "score" not in rows[0]
    monkeypatch.setenv(vcst.CODE_GRADER_BACKEND_ENV, "ssh-magic")  # a bad setting is unavailable too
    with pytest.raises(grade.GraderUnavailable):
        grade.grade_rows("code", rows, {"q": {"tests": []}})


class _Failing:
    cpus = 2

    def __init__(self, behaviour):
        self.behaviour = behaviour

    async def grade(self, job):
        if self.behaviour == "raise":
            raise RuntimeError("docker daemon gone")
        if self.behaviour == "error":
            return code_grading.CodeGradingOutput(evaluation_error="the grader's self-test failed")
        entry = await FakeRunner().grade(job)
        entry.result["per_example_losses"] = entry.result["per_example_losses"][:-1]
        return entry


@pytest.mark.parametrize("behaviour", ["raise", "error", "short"])
def test_a_code_grader_failure_raises_never_a_zero(monkeypatch, behaviour):
    monkeypatch.setattr(code_grader, "code_grading_runner", lambda: _Failing(behaviour))
    rows = [{"id": "q", "completion": "correct"}, {"id": "q", "completion": "x"}]
    with pytest.raises(grade.GraderFailed):
        grade.grade_rows("code", rows, {"q": {"tests": []}})
    assert not any("score" in row for row in rows)


def test_code_grading_works_from_inside_a_running_loop(monkeypatch):
    runner = FakeRunner()
    monkeypatch.setattr(code_grader, "code_grading_runner", lambda: runner)

    async def inside():
        return grade.grade_rows("code", [{"id": "q", "completion": "correct"}], {"q": {"tests": []}})

    assert asyncio.run(inside()).rows_correct == 1


def test_the_profile_hook_does_see_an_in_process_call(no_program_runs_here):
    """The guard of the two tests above is live: calling the reward here is recorded (then cleared for this test)."""
    code_tests.code_tests_reward(["no code block"], extra_data=[{"tests": []}])
    assert no_program_runs_here == ["MainThread"]
    no_program_runs_here.clear()


def test_a_code_job_whose_rows_share_a_question_is_bounded_by_the_longest_chain():
    """Review M3 (red team R4): rows of one question run one after another (the row lock), so 300 rows of one id take
    300 sample budgets whatever the CPUs; the bound used to assume one program per CPU and failed the job every time."""
    extra = {"tests": [{"input": "1\n", "output": "2\n"}]}
    same = grade.code_job(["```python\nprint(2)\n```"] * 300, [extra] * 300, cpus=16)
    assert same.grading_timeout_seconds >= 300 * code_tests.SAMPLE_BUDGET_S
    spread = [{"tests": [{"input": f"{i}\n", "output": f"{i}\n"}]} for i in range(300)]
    apart = grade.code_job(["```python\nprint(2)\n```"] * 300, spread, cpus=16)
    assert apart.grading_timeout_seconds == code_grading.grading_timeout_seconds(300, 16)


def test_a_failed_job_never_leaves_the_host_slot_held_by_its_cancelled_sibling(monkeypatch):
    """Review H1: a piece's first job fails while the second waits for the one grading slot (another file holds it); the
    second is cancelled and the loop closes. Once the other file gives its slot back, the slot must be free again."""
    code_grader._SLOTS.clear()
    slots = code_grader._slots(1)
    monkeypatch.setattr(code_grader, "_SLOT_POLL_SECONDS", 0.05)

    class SlotRunner:
        cpus = 2
        calls = 0

        async def grade(self, job):
            SlotRunner.calls += 1
            if SlotRunner.calls == 1:
                await asyncio.sleep(0.1)  # the sibling is waiting for the slot by now
                raise RuntimeError("the grader failed on this job")
            async with code_grader._HostSlot(slots, poll_seconds=0.05):
                raise AssertionError("never got the slot")

    assert slots.acquire(blocking=False)  # another file's job holds the only slot
    threading.Timer(0.4, slots.release).start()  # ... and gives it back after this loop is closed
    with pytest.raises(grade.GraderFailed):
        grade._run_async(lambda: grade._grade_code_jobs(SlotRunner(), [(["a"], [{}]), (["b"], [{}])]))
    deadline = time.monotonic() + 5
    while not slots.acquire(blocking=False):
        assert time.monotonic() < deadline, "the slot leaked"
        time.sleep(0.02)
    slots.release()


def test_code_jobs_take_the_rows_in_turn_over_questions_and_cap_each_question_per_job(monkeypatch):
    """Review M3 (D8: no cap on rows per id in a file): 2,048 rows of one slow question never make one job of hours."""
    slow = [({"id": "slow", "completion": "x"}, {"tests": [{"input": "", "output": "1"}]}) for _ in range(2048)]
    others = [({"id": f"q{i}", "completion": "x"}, {"tests": [{"input": str(i), "output": "1"}]}) for i in range(10)]
    jobs = grade.code_jobs(slow + others)
    assert sum(len(job) for job in jobs) == 2058
    assert {row["id"] for row, _ in jobs[0]} == {"slow", *(f"q{i}" for i in range(10))}  # every question in the first
    assert all(sum(row["id"] == "slow" for row, _ in job) <= grade.CODE_JOB_ROWS_PER_QUESTION for job in jobs)
    bound = max(grade.code_job_timeout_seconds([json.dumps(e, sort_keys=True) for _, e in job], 16) for job in jobs)
    assert bound <= grade.CODE_JOB_ROWS_PER_QUESTION * code_tests.SAMPLE_BUDGET_S * vcst.CODE_GRADING_HEADROOM + 1


class HeldRunner(FakeRunner):
    """Every job reports it held the grader slot for held_s seconds."""

    def __init__(self, held_s: float):
        super().__init__()
        self.held_s = held_s

    async def grade(self, job):
        output = await super().grade(job)
        return output.model_copy(update={"held_seconds": self.held_s})


def test_a_code_file_stops_at_its_grading_time_and_the_rows_left_keep_no_score(monkeypatch):
    runner = HeldRunner(1000.0)
    monkeypatch.setattr(code_grader, "code_grading_runner", lambda: runner)
    monkeypatch.setattr(grade, "CODE_JOB_ROWS_PER_QUESTION", 4)
    rows = [{"id": "slow", "completion": "correct"} for _ in range(40)] + [{"id": "q", "completion": "correct"}]
    extras = {"slow": {"tests": [{"input": "", "output": "1"}]}, "q": {"tests": []}}
    with grade.grading("code", code_budget_s=2500.0) as session:
        session.grade(rows, extras)
    report = session.report
    assert len(runner.jobs) == 3 and report.grading_seconds == 3000.0  # no job starts once 2,500 s are used
    assert report.rows_scored == 3 * 4 + 1 and report.rows_not_graded == 41 - 13  # 4 per job of one question, q in the first
    assert rows[-1]["score"] == 1.0  # the other question went in the first job (in turn)
    assert sum("score" not in row for row in rows) == report.rows_not_graded
    assert report.mean_score == 1.0  # the rows not graded are not in the mean


def test_a_code_file_with_no_grading_time_left_starts_no_job(monkeypatch):
    runner = FakeRunner()  # no held_seconds: the job's own wall time is counted
    monkeypatch.setattr(code_grader, "code_grading_runner", lambda: runner)
    with grade.grading("code", code_budget_s=0.0) as session:
        rows = [{"id": "q", "completion": "correct"}]
        session.grade(rows, {"q": {"tests": []}})
    assert runner.jobs == [] and session.report.rows_not_graded == 1 and "score" not in rows[0]


def test_grader_slots_are_handed_out_in_turn():
    slots = code_grader.FairSlots(1)
    assert slots.acquire(blocking=False)
    first, second = slots.enqueue(), slots.enqueue()
    assert not slots.acquire(blocking=False)  # a free slot is not taken past the waiters
    slots.release()
    assert first.granted and not second.granted
    assert not slots.cancel(second)  # leaves the queue
    slots.release()  # first's slot back: nobody waits, it is free
    assert slots.acquire(blocking=False)
    slots.release()
    with pytest.raises(ValueError):
        slots.release()


def test_files_graded_at_once_take_the_grader_slot_in_turn_job_by_job(monkeypatch):
    """Review M3: two files' jobs on one slot alternate; one file's next job never jumps the other's waiting one."""
    code_grader._SLOTS.clear()
    slots = code_grader._slots(1)
    order = []

    class SlotRunner(FakeRunner):
        async def grade(self, job):
            async with code_grader._HostSlot(slots, poll_seconds=0.01):
                order.append(job.rows[0].extra["file"])
                time.sleep(0.05)  # the container runs
                return await FakeRunner.grade(self, job)

    monkeypatch.setattr(grade, "CODE_JOB_ROWS", 1)

    def one_file(name):
        monkeypatch.setattr(code_grader, "code_grading_runner", lambda: SlotRunner())
        rows = [{"id": name, "completion": "correct"} for _ in range(4)]
        grade.grade_rows("code", rows, {name: {"tests": [], "file": name}})

    threads = [threading.Thread(target=one_file, args=(name,)) for name in ("a", "b")]
    for thread in threads:
        thread.start()
        time.sleep(0.02)
    for thread in threads:
        thread.join(30)
    assert sorted(order) == ["a"] * 4 + ["b"] * 4
    assert order[:2] == ["a", "b"] and all(order[i] != order[i + 1] for i in range(1, 6))

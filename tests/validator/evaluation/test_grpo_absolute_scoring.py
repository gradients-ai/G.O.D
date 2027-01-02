import json
import os
import sys
import time
import types
from pathlib import Path

import pytest

import core.constants as core_cst
import validator.evaluation.constants as vcst
from core.models.dataset_models import GrpoDatasetType
from core.models.payload_models import DockerEvaluationResults
from core.models.payload_models import EvaluationResultText
from core.models.reward_models import RewardFunction
from validator.evaluation.errors import EVALUATION_ERROR_RESULT_KEY
from validator.evaluation.errors import EvaluationInfraError
from validator.evaluation.errors import RepoEvaluationFailed
from validator.evaluation.evaluators import grpo_absolute
from validator.evaluation.evaluators import quant
from validator.evaluation.grpo_generation import GrpoGenerationFailure
from validator.evaluation.grpo_generation import GrpoGenerationJob
from validator.evaluation.grpo_generation import GrpoGenerationOutput
from validator.evaluation.grpo_generation import GrpoSample
from validator.evaluation.grpo_generation import rows_from_records
from validator.evaluation.grpo_generation import self_test_rows
from validator.evaluation.grpo_rewards import GradingFailed
from validator.evaluation.grpo_rewards import grade_in_workers
from validator.evaluation.grpo_rewards import load_reward_functions
from validator.evaluation.result_processing import process_evaluation_results
from validator.evaluation.result_processing import require_grpo_absolute_outputs
from validator.tasks.rewards import code_tests
from validator.tasks.rewards.code_tests import code_tests_reward_function
from validator.tasks.rewards.math_answer import math_answer_reward_function


BASE = "org/base"
REPO = "org/repo"
# 1.0 when the completion holds the row's answer.
ANSWER_FN = """def answer_reward(completions, extra_data=None, **kwargs):
    import json
    scores = []
    for completion, item in zip(completions, extra_data or [None] * len(completions)):
        if isinstance(item, str):
            item = json.loads(item)
        scores.append(1.0 if isinstance(item, dict) and str(item.get("answer")) in completion else 0.0)
    return scores
"""
DOUBLE_FN = """def double_reward(completions, **kwargs):
    return [2.0 for _ in completions]
"""
RAISES_ON_BAD = """def picky_reward(completions, **kwargs):
    if any("bad" in c for c in completions):
        raise ValueError("cannot grade this")
    return [1.0 for _ in completions]
"""
RECORDS = [
    {"prompt": "Q0", "extra_data": '{"answer": "10"}'},
    {"prompt": "Q1", "extra_data": '{"answer": "11"}'},
]


def _dataset_type(*functions: tuple[str, float]) -> GrpoDatasetType:
    return GrpoDatasetType(
        field_prompt="prompt",
        extra_column="extra_data",
        system_prompt="Solve it.",
        reward_functions=[RewardFunction(reward_func=source, reward_weight=weight) for source, weight in functions],
    )


def _sample(answer: str, capped: bool = False) -> GrpoSample:
    return GrpoSample(text=f"<think>working</think>The answer is {answer}", capped=capped)


def _output(samples: list[list[GrpoSample]], opens=None) -> GrpoGenerationOutput:
    return GrpoGenerationOutput(
        is_finetune=True,
        chat_template_sha256="a" * 64,
        prompt_opens_reasoning=opens or [False] * len(samples),
        samples=samples,
    )


# Row 0: 3 of 4 samples right; row 1: 1 of 4 right, and its last sample hit the cap while still thinking about "7".
SAMPLES = [
    [_sample("10"), _sample("10"), _sample("10"), _sample("9")],
    [_sample("11"), _sample("0"), _sample("0"), GrpoSample(text="<think>7 is the answer", capped=True)],
]


class Recorder:
    def __init__(self, outcome):
        self.outcome = outcome
        self.jobs: list[GrpoGenerationJob] = []

    def __call__(self, job: GrpoGenerationJob):
        self.jobs.append(job)
        return self.outcome


def _evaluate(dataset_type, outcome, rows=None):
    rows = rows or rows_from_records(RECORDS, dataset_type)
    loaded = load_reward_functions(dataset_type.reward_functions, self_test_rows(rows))
    generate = Recorder(outcome)

    def grade(chunks):
        return grade_in_workers(dataset_type.reward_functions, self_test_rows(rows), chunks, processes=0)

    result = grpo_absolute.evaluate_repo(REPO, BASE, rows, dataset_type, loaded, "task-1", generate, grade)
    return result, generate


def test_four_samples_per_prompt_are_asked_for_with_the_task_system_prompt():
    _, generate = _evaluate(_dataset_type((ANSWER_FN, 1.0)), _output(SAMPLES))

    (job,) = generate.jobs
    assert job.settings.samples_per_prompt == vcst.GRPO_EVAL_SAMPLES_PER_PROMPT == 4
    assert job.settings.max_new_tokens == 32768
    assert (job.repo, job.original_model, job.prompts, job.system_prompt, job.seed_key) == (
        REPO,
        BASE,
        ["Q0", "Q1"],
        "Solve it.",
        "task-1",
    )


def test_scalar_is_the_mean_sample_score_and_the_vector_one_minus_the_prompt_mean():
    result, _ = _evaluate(_dataset_type((ANSWER_FN, 1.0)), _output(SAMPLES))

    assert result["eval_loss"] == pytest.approx(4 / 8)
    assert result["per_example_losses"] == pytest.approx([1 - 3 / 4, 1 - 1 / 4])
    assert result["is_finetune"] is True
    assert result["final_raw_rewards"] == {"reward_func_0_weight_1.00": 0.5}
    assert result["final_weighted_rewards"] == {"reward_func_0_weight_1.00": 0.5}
    assert result["weights"] == {"reward_func_0_weight_1.00": 1.0}
    assert len(result["eval_set_fingerprint"]) == 32
    report = result["grpo"]
    assert (report["n_prompts"], report["samples_per_prompt"]) == (2, 4)
    # The capped sample was cut off inside its reasoning block: it is graded on its whole text, which is not empty.
    assert report["capped_rate"] == pytest.approx(1 / 8)
    # The capped sample never closed its reasoning block.
    assert report["capped_while_thinking_rate"] == pytest.approx(1 / 8)
    assert report["clipped_reward_rate"] == 0.0
    assert report["loop_rate"] == 0.0
    assert "vector_withheld_reason" not in report
    assert report["generation"]["enable_thinking"] is True


def test_a_looped_sample_scores_zero_even_with_the_right_answer_and_is_reported():
    looped = GrpoSample(text="<think>working</think>The answer is 10", capped=False, looped=True)
    samples = [[_sample("10"), _sample("10"), looped, looped], [_sample("11"), _sample("0"), _sample("0"), _sample("0")]]

    result, _ = _evaluate(_dataset_type((ANSWER_FN, 1.0)), _output(samples))

    assert result["eval_loss"] == pytest.approx(3 / 8)
    assert result["per_example_losses"] == pytest.approx([1 - 2 / 4, 1 - 1 / 4])
    assert result["final_raw_rewards"] == {"reward_func_0_weight_1.00": pytest.approx(3 / 8)}
    assert result["final_weighted_rewards"] == {"reward_func_0_weight_1.00": pytest.approx(3 / 8)}
    assert result["grpo"]["loop_rate"] == pytest.approx(2 / 8)
    assert result["grpo"]["capped_rate"] == 0.0
    assert result["grpo"]["generation"]["loop_stop"] == {
        "ngram_tokens": vcst.GRPO_EVAL_LOOP_NGRAM_TOKENS,
        "repeats": vcst.GRPO_EVAL_LOOP_REPEATS,
    }


def test_a_looped_sample_scores_zero_under_a_reward_that_pays_for_any_text():
    result, _ = _evaluate(_dataset_type((DOUBLE_FN, 1.0)), _output([[GrpoSample(text="x", capped=False, looped=True)] * 4] * 2))

    assert result["eval_loss"] == 0.0
    assert result["grpo"]["loop_rate"] == 1.0


def test_result_parses_and_passes_the_dispatchers_completeness_check():
    result, _ = _evaluate(_dataset_type((ANSWER_FN, 1.0)), _output(SAMPLES))

    processed = require_grpo_absolute_outputs(process_evaluation_results({REPO: result, "model_params_count": 7}))

    parsed = processed.results[REPO]
    assert isinstance(parsed, EvaluationResultText)
    assert parsed.eval_loss == pytest.approx(0.5)
    assert parsed.per_example_losses == pytest.approx([0.25, 0.75])
    assert parsed.grpo.capped_rate == pytest.approx(1 / 8)
    assert parsed.eval_set_fingerprint == result["eval_set_fingerprint"]
    assert processed.base_model_params_count == 7


def test_rewards_outside_zero_one_are_clipped_and_the_vector_is_still_emitted():
    result, _ = _evaluate(_dataset_type((ANSWER_FN, 0.5), (DOUBLE_FN, 0.5)), _output(SAMPLES))

    # DOUBLE_FN's 2.0 is clipped to 1.0: sample scores are 0.5 * answer + 0.5.
    assert result["eval_loss"] == pytest.approx(0.5 * 0.5 + 0.5)
    assert result["per_example_losses"] == pytest.approx([1 - (0.5 * 3 / 4 + 0.5), 1 - (0.5 * 1 / 4 + 0.5)])
    assert result["grpo"]["clipped_reward_rate"] == pytest.approx(0.5)
    assert result["final_raw_rewards"]["reward_func_1_weight_0.50"] == pytest.approx(2.0)
    assert sum(result["final_weighted_rewards"].values()) == pytest.approx(result["eval_loss"])
    processed = require_grpo_absolute_outputs(process_evaluation_results({REPO: result}))
    assert isinstance(processed.results[REPO], EvaluationResultText)


@pytest.mark.parametrize("weight", [2.0, 0.3, 0.5])
def test_a_weight_that_does_not_sum_to_one_is_normalised_not_charged_to_the_miner(weight):
    reference, _ = _evaluate(_dataset_type((ANSWER_FN, 1.0)), _output(SAMPLES))
    result, _ = _evaluate(_dataset_type((ANSWER_FN, weight)), _output(SAMPLES))

    assert result["eval_loss"] == pytest.approx(reference["eval_loss"])
    assert result["per_example_losses"] == pytest.approx(reference["per_example_losses"])
    # The results keys and the weights entry keep the task's weight as given.
    assert result["weights"] == {f"reward_func_0_weight_{weight:.2f}": weight}
    processed = require_grpo_absolute_outputs(process_evaluation_results({REPO: result}))
    assert isinstance(processed.results[REPO], EvaluationResultText)


def test_two_functions_weighted_two_and_two_score_as_half_and_half():
    reference, _ = _evaluate(_dataset_type((ANSWER_FN, 0.5), (ANSWER_FN, 0.5)), _output(SAMPLES))
    result, _ = _evaluate(_dataset_type((ANSWER_FN, 2.0), (ANSWER_FN, 2.0)), _output(SAMPLES))

    assert result["eval_loss"] == pytest.approx(reference["eval_loss"])
    assert result["per_example_losses"] == pytest.approx(reference["per_example_losses"])


RETURNS_SHORT_ON_BAD = """def short_reward(completions, **kwargs):
    if any("bad" in c for c in completions):
        return [1.0]
    return [1.0 for _ in completions]
"""
RETURNS_NAN_ON_BAD = """def nan_reward(completions, **kwargs):
    return [float("nan") if "bad" in c else 1.0 for c in completions]
"""


@pytest.mark.parametrize(
    "source,message",
    [
        (RAISES_ON_BAD, "raised ValueError: cannot grade this"),
        (RETURNS_SHORT_ON_BAD, "returned 1 values"),
        (RETURNS_NAN_ON_BAD, "non-finite"),
    ],
)
def test_a_reward_function_failing_on_a_repos_answers_is_an_evaluation_error_not_the_miners(source, message):
    samples = [[_sample("10")] * 4, [_sample("bad")] * 4]

    result, _ = _evaluate(_dataset_type((source, 1.0)), _output(samples))

    assert isinstance(result, dict) and set(result) == {EVALUATION_ERROR_RESULT_KEY}
    assert message in result[EVALUATION_ERROR_RESULT_KEY]
    processed = process_evaluation_results({REPO: result}).results[REPO]
    assert isinstance(processed, EvaluationInfraError)
    assert not isinstance(processed, RepoEvaluationFailed)


def test_whether_the_prompt_opened_the_reasoning_block_does_not_change_what_is_graded():
    samples = [[GrpoSample(text="10", capped=True)] * 4, [GrpoSample(text="x</think>11", capped=False)] * 4]

    opened, _ = _evaluate(_dataset_type((ANSWER_FN, 1.0)), _output(samples, opens=[True, True]))
    not_opened, _ = _evaluate(_dataset_type((ANSWER_FN, 1.0)), _output(samples, opens=[False, False]))

    # Row 0 never closed a block: graded on its whole text.
    assert opened["per_example_losses"] == not_opened["per_example_losses"] == [0.0, 0.0]
    assert opened["grpo"]["capped_while_thinking_rate"] == 0.5


def test_a_box_written_in_unfinished_reasoning_counts_with_the_math_reward(monkeypatch):
    stand_in = types.ModuleType("math_verify")
    stand_in.parse = lambda text: [text[len("\\boxed{") : -1]]
    stand_in.verify = lambda gold, predicted: gold == predicted
    monkeypatch.setitem(sys.modules, "math_verify", stand_in)
    dataset_type = _dataset_type((math_answer_reward_function().reward_func, 1.0))
    samples = [
        [GrpoSample(text="<think>so it is \\boxed{10}", capped=True)] * 4,
        [GrpoSample(text="<think>maybe \\boxed{11}</think>no, \\boxed{12}", capped=False)] * 4,
    ]

    result, _ = _evaluate(dataset_type, _output(samples))

    assert result["per_example_losses"] == [0.0, 1.0]


@pytest.mark.parametrize(
    "failure,expected",
    [
        (GrpoGenerationFailure(error="hub timed out", evaluation_error=True), {EVALUATION_ERROR_RESULT_KEY: "hub timed out"}),
        (GrpoGenerationFailure(error="model failed to load in vLLM: bad shapes", evaluation_error=False), "model failed"),
    ],
)
def test_generation_failures_keep_whose_fault_they_were(failure, expected):
    result, _ = _evaluate(_dataset_type((ANSWER_FN, 1.0)), failure)

    if isinstance(expected, dict):
        assert result == expected
    else:
        assert isinstance(result, str) and result.startswith(expected)


def test_a_wrong_sample_count_is_an_evaluation_error():
    result, _ = _evaluate(_dataset_type((ANSWER_FN, 1.0)), _output([SAMPLES[0][:3], SAMPLES[1]]))

    assert EVALUATION_ERROR_RESULT_KEY in result


def test_a_generation_process_that_wrote_nothing_is_an_evaluation_error(monkeypatch):
    monkeypatch.setattr(grpo_absolute, "run_process_tree", lambda command, timeout_seconds: -9)
    job = GrpoGenerationJob(
        repo=REPO, original_model=BASE, prompts=["Q"], seed_key="t", settings=grpo_absolute.generation_settings()
    )

    outcome = grpo_absolute.generate_in_subprocess(job)

    assert isinstance(outcome, GrpoGenerationFailure)
    assert outcome.evaluation_error is True
    assert "-9" in outcome.error


def test_generation_output_written_by_the_process_is_read_back(monkeypatch):
    def fake_run(command, timeout_seconds):
        Path(command[-1]).write_text(_output(SAMPLES).model_dump_json())
        assert json.loads(Path(command[-2]).read_text())["repo"] == REPO
        assert timeout_seconds == vcst.GRPO_EVAL_GENERATION_TIMEOUT_SECONDS + vcst.GRPO_EVAL_GENERATION_KILL_GRACE_SECONDS
        deadline = json.loads(Path(command[-2]).read_text())["deadline_unix"]
        assert deadline == pytest.approx(time.time() + vcst.GRPO_EVAL_GENERATION_TIMEOUT_SECONDS, abs=60)
        return 0

    monkeypatch.setattr(grpo_absolute, "run_process_tree", fake_run)
    job = GrpoGenerationJob(
        repo=REPO, original_model=BASE, prompts=["Q0", "Q1"], seed_key="t", settings=grpo_absolute.generation_settings()
    )

    assert grpo_absolute.generate_in_subprocess(job) == _output(SAMPLES)


def test_without_a_time_limit_the_generation_has_no_deadline_and_is_never_killed(monkeypatch):
    def fake_run(command, timeout_seconds):
        Path(command[-1]).write_text(_output(SAMPLES).model_dump_json())
        assert timeout_seconds is None
        assert json.loads(Path(command[-2]).read_text())["deadline_unix"] is None
        return 0

    monkeypatch.setenv(core_cst.GRPO_EVAL_NO_TIME_LIMIT_ENV, "1")
    monkeypatch.setattr(grpo_absolute, "run_process_tree", fake_run)
    job = GrpoGenerationJob(
        repo=REPO, original_model=BASE, prompts=["Q0", "Q1"], seed_key="t", settings=grpo_absolute.generation_settings()
    )

    assert grpo_absolute.generate_in_subprocess(job) == _output(SAMPLES)


def test_self_test_fails_before_any_model_when_a_function_cannot_run():
    dataset_type = _dataset_type(("def broken(completions, **kwargs):\n    import not_a_module\n    return []\n", 1.0))
    rows = rows_from_records(RECORDS, dataset_type)

    with pytest.raises(grpo_absolute.GrpoSelfTestFailed, match="not_a_module"):
        grpo_absolute.self_test(dataset_type.reward_functions, rows, dataset_type, processes=0)


@pytest.mark.parametrize("weights", [(0.0, 0.0), (float("inf"), 1.0)])
def test_self_test_fails_before_any_model_when_the_weights_cannot_be_normalised(weights):
    dataset_type = _dataset_type((ANSWER_FN, 1.0), (ANSWER_FN, 1.0))
    for function, weight in zip(dataset_type.reward_functions, weights):
        function.reward_weight = weight
    rows = rows_from_records(RECORDS, dataset_type)

    with pytest.raises(grpo_absolute.GrpoSelfTestFailed, match="reward weights"):
        grpo_absolute.self_test(dataset_type.reward_functions, rows, dataset_type, processes=0)


def test_self_test_grades_an_empty_answer_in_a_worker_before_any_model():
    # Validates on the rows' prompts, then fails on "" (an empty completion, or one that ends on </think>).
    source = """def empty_hating_reward(completions, **kwargs):
    if any(not c for c in completions):
        raise ValueError("empty answer")
    return [1.0 for _ in completions]
"""
    dataset_type = _dataset_type((source, 1.0))
    rows = rows_from_records(RECORDS, dataset_type)

    with pytest.raises(grpo_absolute.GrpoSelfTestFailed, match="empty answer"):
        grpo_absolute.self_test(dataset_type.reward_functions, rows, dataset_type, processes=1)


@pytest.mark.parametrize(
    "n_chunks,cpus,expected",
    [
        (125, 192, vcst.GRPO_EVAL_MAX_GRADING_PROCESSES),
        (125, 3, 3),
        (2, 192, 2),
        (0, 192, 1),
        (125, 0, 1),
    ],
)
def test_grading_processes_are_bounded_by_the_cap_the_cpus_and_the_chunks(n_chunks, cpus, expected):
    assert grpo_absolute.grading_processes(n_chunks, cpus) == expected


def test_available_cpus_follow_the_affinity_mask(monkeypatch):
    monkeypatch.setattr(grpo_absolute.os, "sched_getaffinity", lambda pid: {0, 1, 2}, raising=False)
    monkeypatch.setattr(grpo_absolute.os, "cpu_count", lambda: 192)

    assert grpo_absolute.available_cpus() == 3


def test_main_grades_with_the_bounded_process_count(monkeypatch, tmp_path):
    seen = []

    def grade(functions, rows, chunks, processes):
        seen.append(processes)
        return grade_in_workers(functions, rows, chunks, processes=0)

    monkeypatch.setattr(grpo_absolute, "available_cpus", lambda: 192)
    _run_main(monkeypatch, tmp_path, _dataset_type((ANSWER_FN, 1.0)), [REPO], grade=grade)

    # The self-test grades with one worker; the repo's 2 rows are one chunk, so one worker, not one per CPU.
    assert seen == [1, 1]


def test_the_generation_timeout_fires_before_either_backend_kills_the_pod():
    backend_limit = min(vcst.EVAL_RUNPOD_MAX_DURATION_SECONDS, vcst.EVAL_BASILICA_TIMEOUT)
    assert (
        vcst.GRPO_EVAL_GENERATION_TIMEOUT_SECONDS
        + vcst.GRPO_EVAL_GENERATION_KILL_GRACE_SECONDS
        + vcst.GRPO_EVAL_GENERATION_TIMEOUT_MARGIN_SECONDS
        <= backend_limit
    )


def test_a_process_past_its_timeout_is_killed_with_its_children(tmp_path):
    child_pid_file = tmp_path / "child.pid"
    # The parent starts a child that would outlive it, then both hang.
    script = (
        "import subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"open({str(child_pid_file)!r}, 'w').write(str(child.pid))\n"
        "time.sleep(60)\n"
    )
    started = time.monotonic()

    returncode = grpo_absolute.run_process_tree([sys.executable, "-c", script], timeout_seconds=2)

    assert returncode is None
    assert time.monotonic() - started < 30
    child_pid = int(child_pid_file.read_text())
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and _alive(child_pid):
        time.sleep(0.05)
    assert not _alive(child_pid)


def test_a_process_past_its_timeout_may_stop_children_in_their_own_group_before_it_is_killed(tmp_path):
    child_pid_file = tmp_path / "child.pid"
    # As single_grpo_absolute does with its engines: a child in its own session, stopped by the parent's SIGTERM handler.
    script = (
        "import os, signal, subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True)\n"
        f"open({str(child_pid_file)!r}, 'w').write(str(child.pid))\n"
        "def stop(signum, frame):\n"
        "    os.killpg(child.pid, signal.SIGKILL)\n"
        "    raise SystemExit(143)\n"
        "signal.signal(signal.SIGTERM, stop)\n"
        "time.sleep(60)\n"
    )

    assert grpo_absolute.run_process_tree([sys.executable, "-c", script], timeout_seconds=2) is None

    child_pid = int(child_pid_file.read_text())
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and _alive(child_pid):
        time.sleep(0.05)
    assert not _alive(child_pid)


def test_a_process_that_ignores_sigterm_is_killed_after_the_grace(monkeypatch):
    monkeypatch.setattr(grpo_absolute.vcst, "GRPO_EVAL_STOP_GRACE_SECONDS", 1)
    script = "import signal, time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\ntime.sleep(60)\n"
    started = time.monotonic()

    assert grpo_absolute.run_process_tree([sys.executable, "-c", script], timeout_seconds=1) is None
    assert time.monotonic() - started < 20


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # A killed child whose parent is gone is reaped by init; a zombie still answers kill(0) until then.
    try:
        with open(f"/proc/{pid}/stat") as stat:
            return stat.read().split(")")[-1].split()[0] != "Z"
    except (FileNotFoundError, ProcessLookupError):
        return False


def test_a_process_that_finishes_in_time_returns_its_status():
    assert grpo_absolute.run_process_tree([sys.executable, "-c", "raise SystemExit(3)"], timeout_seconds=30) == 3


def test_a_generation_that_times_out_is_an_evaluation_error(monkeypatch):
    monkeypatch.setattr(grpo_absolute, "run_process_tree", lambda command, timeout_seconds: None)
    job = GrpoGenerationJob(
        repo=REPO, original_model=BASE, prompts=["Q"], seed_key="t", settings=grpo_absolute.generation_settings()
    )

    outcome = grpo_absolute.generate_in_subprocess(job)

    assert isinstance(outcome, GrpoGenerationFailure)
    assert outcome.evaluation_error is True
    assert "killed" in outcome.error


def test_samples_unfinished_at_the_time_limit_score_zero_and_keep_their_place():
    # Row 0 finished; row 1 has one right sample and three cut off at the limit, one of them already holding the answer.
    unfinished = GrpoSample(text="<think>working</think>The answer is 11", capped=False, unfinished=True, n_tokens=9)
    samples = [
        [_sample("10"), _sample("10"), _sample("10"), _sample("9")],
        [_sample("11"), unfinished, unfinished.model_copy(update={"text": ""}), unfinished],
    ]

    result, _ = _evaluate(_dataset_type((ANSWER_FN, 1.0)), _output(samples))

    assert EVALUATION_ERROR_RESULT_KEY not in result
    assert result["eval_loss"] == pytest.approx(4 / 8)
    assert result["per_example_losses"] == pytest.approx([1 - 3 / 4, 1 - 1 / 4])
    assert result["grpo"]["unfinished_rate"] == pytest.approx(3 / 8)
    assert result["grpo"]["loop_rate"] == 0.0 and result["grpo"]["capped_rate"] == 0.0


def test_a_model_with_every_sample_unfinished_is_scored_zero_not_an_evaluation_error():
    unfinished = GrpoSample(text="x", capped=False, unfinished=True)

    result, _ = _evaluate(_dataset_type((DOUBLE_FN, 1.0)), _output([[unfinished] * 4] * 2))

    assert EVALUATION_ERROR_RESULT_KEY not in result
    assert result["eval_loss"] == 0.0
    assert result["per_example_losses"] == [1.0, 1.0]


def _run_main(monkeypatch, tmp_path, dataset_type, models, score_base=False, generate=None, grade=None, dataset_url=False):
    dataset = tmp_path / "test.json"
    dataset.write_text(json.dumps(RECORDS))
    results_path = tmp_path / "results.json"
    monkeypatch.setattr(quant, "CONTAINER_EVAL_RESULTS_PATH", str(results_path))
    monkeypatch.setattr(grpo_absolute, "record_base_model_params", lambda model: None)
    monkeypatch.setattr(
        grpo_absolute,
        "grade_in_workers",
        grade or (lambda functions, rows, chunks, processes: grade_in_workers(functions, rows, chunks, processes=0)),
    )
    generate = generate or Recorder(_output(SAMPLES))
    monkeypatch.setattr(grpo_absolute, "generate_in_subprocess", generate)
    if dataset_url:
        monkeypatch.delenv("DATASET", raising=False)
        monkeypatch.setenv("DATASET_URL", "https://bucket.example/test.json")
    else:
        monkeypatch.setenv("DATASET", str(dataset))
    monkeypatch.setenv("ORIGINAL_MODEL", BASE)
    monkeypatch.setenv("DATASET_TYPE", dataset_type.model_dump_json())
    monkeypatch.setenv("FILE_FORMAT", "json")
    monkeypatch.setenv("MODELS", ",".join(models))
    monkeypatch.setenv(core_cst.GRPO_EVAL_SEED_KEY_ENV, "task-1")
    if score_base:
        monkeypatch.setenv(core_cst.GRPO_SCORE_BASE_MODEL_ENV, "1")
    else:
        monkeypatch.delenv(core_cst.GRPO_SCORE_BASE_MODEL_ENV, raising=False)
    grpo_absolute.main()
    return json.loads(results_path.read_text()), generate


def test_main_writes_one_entry_per_repo(monkeypatch, tmp_path):
    results, generate = _run_main(monkeypatch, tmp_path, _dataset_type((ANSWER_FN, 1.0)), [REPO, "org/other"])

    assert [job.repo for job in generate.jobs] == [REPO, "org/other"]
    assert set(results) == {REPO, "org/other"}
    assert results[REPO]["eval_loss"] == pytest.approx(0.5)


def test_main_scores_the_base_under_its_reserved_key_when_asked(monkeypatch, tmp_path):
    results, generate = _run_main(monkeypatch, tmp_path, _dataset_type((ANSWER_FN, 1.0)), [REPO], score_base=True)

    assert [job.repo for job in generate.jobs] == [BASE, REPO]
    assert set(results) == {vcst.GRPO_BASE_REFERENCE_RESULT_KEY, REPO}


def test_main_scores_a_base_that_is_also_a_repo_once(monkeypatch, tmp_path):
    results, generate = _run_main(monkeypatch, tmp_path, _dataset_type((ANSWER_FN, 1.0)), [BASE], score_base=True)

    assert [job.repo for job in generate.jobs] == [BASE]
    assert results[vcst.GRPO_BASE_REFERENCE_RESULT_KEY] == results[BASE]


def test_main_exits_before_generating_when_the_self_test_fails(monkeypatch, tmp_path):
    dataset_type = _dataset_type(("def broken(completions, **kwargs):\n    raise RuntimeError('no')\n", 1.0))
    generate = Recorder(_output(SAMPLES))

    with pytest.raises(grpo_absolute.GrpoSelfTestFailed):
        _run_main(monkeypatch, tmp_path, dataset_type, [REPO], generate=generate)
    assert generate.jobs == []


def test_an_exception_escaping_evaluation_is_an_evaluation_error(monkeypatch, tmp_path):
    def explode(job):
        raise RuntimeError("our bug")

    results, _ = _run_main(monkeypatch, tmp_path, _dataset_type((ANSWER_FN, 1.0)), [REPO], generate=explode)

    assert results[REPO] == {EVALUATION_ERROR_RESULT_KEY: "RuntimeError: our bug"}


def test_incomplete_results_are_evaluation_errors_not_the_miners():
    base = {"is_finetune": True, "eval_loss": 0.5, "per_example_losses": [0.5], "eval_set_fingerprint": "f" * 32}
    report = {
        "n_prompts": 1,
        "samples_per_prompt": 4,
        "capped_rate": 0.0,
        "capped_while_thinking_rate": 0.0,
        "generation": grpo_absolute.generation_settings().model_dump(),
    }
    raw = {
        "no-report": dict(base),
        "no-fingerprint": {**base, "eval_set_fingerprint": None, "grpo": report},
        "no-vector": {**base, "per_example_losses": None, "grpo": report},
        "complete": {**base, "grpo": report},
    }

    processed = require_grpo_absolute_outputs(process_evaluation_results(raw))

    assert isinstance(processed, DockerEvaluationResults)
    assert not any(isinstance(result, RepoEvaluationFailed) for result in processed.results.values())
    assert {repo for repo, result in processed.results.items() if isinstance(result, EvaluationInfraError)} == {
        "no-report",
        "no-fingerprint",
        "no-vector",
    }
    assert isinstance(processed.results["complete"], EvaluationResultText)


def _math_dataset_type() -> GrpoDatasetType:
    return GrpoDatasetType(
        field_prompt="prompt", extra_column="extra_data", reward_functions=[math_answer_reward_function(reward_weight=1.0)]
    )


def test_self_test_passes_when_every_gold_answer_grades_as_correct():
    dataset_type = _math_dataset_type()
    records = [
        {"prompt": "Q0", "extra_data": '{"answer": "\\\\frac{1}{2}"}'},
        {"prompt": "Q1", "extra_data": '{"answer": "42"}'},
    ]

    loaded = grpo_absolute.self_test(dataset_type.reward_functions, rows_from_records(records, dataset_type), dataset_type, 0)
    assert len(loaded) == 1


@pytest.mark.parametrize(
    "extra",
    [
        pytest.param('{"gold": "42"}', id="answer-under-another-key"),
        pytest.param('{"answer": null}', id="no-answer"),
        pytest.param('"42"', id="not-a-dict"),
    ],
)
def test_self_test_fails_loudly_on_a_broken_gold_column(extra):
    dataset_type = _math_dataset_type()
    records = [{"prompt": "Q0", "extra_data": extra}, {"prompt": "Q1", "extra_data": extra}]

    with pytest.raises(grpo_absolute.GrpoSelfTestFailed, match=r"gold answer of test rows \[0, 1\]"):
        grpo_absolute.self_test(dataset_type.reward_functions, rows_from_records(records, dataset_type), dataset_type, 0)


def test_self_test_tolerates_a_minority_of_unreadable_gold_answers():
    dataset_type = _math_dataset_type()
    records = [
        {"prompt": "Q0", "extra_data": '{"answer": "42"}'},
        {"prompt": "Q1", "extra_data": '{"answer": "7"}'},
        {"prompt": "Q2", "extra_data": '{"answer": null}'},
    ]

    grpo_absolute.self_test(dataset_type.reward_functions, rows_from_records(records, dataset_type), dataset_type, 0)


def test_the_maths_stage_reward_passes_its_ruled_rows_gold_at_their_answer_only_credit():
    """math_rules_reward (the Cascade maths stage): a bare \\boxed{gold} follows no rule, so a ruled row passes the gold
    check at its answer_only; a plain row still needs 1.0, and a broken gold column still fails."""
    from validator.tasks.rewards.stage_rules import math_rules_reward_function

    dataset_type = GrpoDatasetType(
        field_prompt="prompt", extra_column="extra_data", reward_functions=[math_rules_reward_function(reward_weight=1.0)]
    )
    ruled = {"answer": "7", "instruction_ids": ["own:no_hedging"], "kwargs": [{}], "answer_only": 0.5, "ruled": True}
    records = [
        {"prompt": "Q0", "extra_data": json.dumps(ruled)},
        {"prompt": "Q1", "extra_data": json.dumps(dict(ruled, answer="9"))},
        {"prompt": "Q2", "extra_data": '{"answer": "42"}'},
    ]
    grpo_absolute.self_test(dataset_type.reward_functions, rows_from_records(records, dataset_type), dataset_type, 0)
    broken = [{"prompt": f"Q{i}", "extra_data": json.dumps(dict(ruled, answer=None))} for i in range(2)]
    with pytest.raises(grpo_absolute.GrpoSelfTestFailed, match=r"gold answer of test rows \[0, 1\]"):
        grpo_absolute.self_test(dataset_type.reward_functions, rows_from_records(broken, dataset_type), dataset_type, 0)


def test_gold_answer_check_applies_only_to_the_math_answer_reward():
    # ANSWER_FN pays for the answer anywhere in the text; with no gold answers it never grades 1.0, but it is not checked.
    dataset_type = _dataset_type((ANSWER_FN, 1.0))
    records = [{"prompt": "Q0", "extra_data": '{"gold": "1"}'}]

    grpo_absolute.self_test(dataset_type.reward_functions, rows_from_records(records, dataset_type), dataset_type, 0)


def test_grading_fits_in_the_margin_the_generation_timeout_leaves():
    assert vcst.GRPO_EVAL_GRADING_TIMEOUT_SECONDS < vcst.GRPO_EVAL_GENERATION_TIMEOUT_MARGIN_SECONDS


def test_a_grading_failure_escaping_the_repo_is_an_evaluation_error(monkeypatch, tmp_path):
    def grade(functions, rows, chunks, processes):
        if len(chunks) == 1 and chunks[0].completions == [["Q0", ""]]:
            return grade_in_workers(functions, rows, chunks, processes=0)  # the self-test probe
        raise GradingFailed("a grading worker died or could not start")

    results, _ = _run_main(monkeypatch, tmp_path, _dataset_type((ANSWER_FN, 1.0)), [REPO], grade=grade)

    assert EVALUATION_ERROR_RESULT_KEY in results[REPO]
    assert "GradingFailed" in results[REPO][EVALUATION_ERROR_RESULT_KEY]


@pytest.mark.parametrize("env_value,required", [(None, False), ("1", True)])
def test_main_asks_for_full_weights_only_when_the_dispatcher_says_so(monkeypatch, tmp_path, env_value, required):
    if env_value is None:
        monkeypatch.delenv(core_cst.GRPO_REQUIRE_FULL_WEIGHTS_ENV, raising=False)
    else:
        monkeypatch.setenv(core_cst.GRPO_REQUIRE_FULL_WEIGHTS_ENV, env_value)

    _, generate = _run_main(monkeypatch, tmp_path, _dataset_type((ANSWER_FN, 1.0)), [REPO])

    assert [job.require_full_weights for job in generate.jobs] == [required]


@pytest.mark.parametrize("cpus,processes,expected", [(32, 8, 4), (4, 4, 1), (1, 1, 1), (50, 8, 6), (8, 0, 8)])
def test_code_programs_share_the_cpus_out_over_the_workers(cpus, processes, expected):
    assert grpo_absolute.code_programs_per_worker(cpus, processes) == expected


def test_the_grading_time_arithmetic_uses_the_code_rewards_limits():
    assert code_tests.TEST_TIMEOUT_S * 2 == code_tests.SAMPLE_BUDGET_S
    worst_case = 500 * vcst.GRPO_EVAL_SAMPLES_PER_PROMPT * code_tests.SAMPLE_BUDGET_S
    assert worst_case / 40 <= vcst.GRPO_EVAL_GRADING_TIMEOUT_SECONDS < worst_case / 32


@pytest.mark.parametrize("with_code_reward", [False, True])
def test_main_hides_the_downloaded_test_set_and_shares_the_cpus_only_for_code_tasks(monkeypatch, tmp_path, with_code_reward):
    functions = [(ANSWER_FN, 1.0)] + ([(code_tests_reward_function().reward_func, 1.0)] if with_code_reward else [])
    downloaded = tmp_path / "downloaded.json"
    downloaded.write_text(json.dumps(RECORDS))
    monkeypatch.setattr(grpo_absolute, "_download_dataset", lambda url: str(downloaded))
    monkeypatch.setattr(grpo_absolute, "available_cpus", lambda: 12)
    monkeypatch.setenv(code_tests.PARALLEL_ENV, "")
    monkeypatch.delenv(code_tests.PARALLEL_ENV)
    seen_parallel = []

    def grade(functions, rows, chunks, processes):
        seen_parallel.append(os.environ.get(code_tests.PARALLEL_ENV))
        return grade_in_workers(functions, rows, chunks, processes=0)

    results, _ = _run_main(monkeypatch, tmp_path, _dataset_type(*functions), [REPO], grade=grade, dataset_url=True)

    assert REPO in results and EVALUATION_ERROR_RESULT_KEY not in results[REPO]
    assert downloaded.exists() is not with_code_reward
    # The self-test grades first, with the default; the repo's one chunk then gets one worker, so all 12 CPUs.
    assert seen_parallel[-1] == ("12" if with_code_reward else None)

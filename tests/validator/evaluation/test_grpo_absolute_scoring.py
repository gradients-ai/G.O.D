import json
import subprocess
from pathlib import Path

import pytest

import core.constants as core_cst
import validator.evaluation.constants as vcst
from core.models.dataset_models import GrpoDatasetType
from core.models.payload_models import DockerEvaluationResults
from core.models.payload_models import EvaluationResultText
from core.models.reward_models import RewardFunction
from validator.evaluation.errors import EVALUATION_ERROR_RESULT_KEY
from validator.evaluation.errors import RepoEvaluationFailed
from validator.evaluation.evaluators import grpo_absolute
from validator.evaluation.evaluators import quant
from validator.evaluation.grpo_generation import GrpoGenerationFailure
from validator.evaluation.grpo_generation import GrpoGenerationJob
from validator.evaluation.grpo_generation import GrpoGenerationOutput
from validator.evaluation.grpo_generation import GrpoSample
from validator.evaluation.grpo_generation import rows_from_records
from validator.evaluation.grpo_generation import self_test_rows
from validator.evaluation.grpo_rewards import grade_in_workers
from validator.evaluation.grpo_rewards import load_reward_functions
from validator.evaluation.result_processing import process_evaluation_results
from validator.evaluation.result_processing import require_grpo_absolute_outputs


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


# Row 0: 3 of 4 samples right; row 1: 1 of 4 right, and its last sample hit the cap while still thinking.
SAMPLES = [
    [_sample("10"), _sample("10"), _sample("10"), _sample("9")],
    [_sample("11"), _sample("0"), _sample("0"), GrpoSample(text="<think>11 is the answer", capped=True)],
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
    assert job.settings.max_new_tokens == 8192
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
    # The capped sample was cut off inside its reasoning block: its answer is empty and it scores 0 although "11"
    # appears in its thinking.
    assert report["capped_rate"] == pytest.approx(1 / 8)
    assert report["empty_answer_rate"] == pytest.approx(1 / 8)
    assert report["vector_withheld_reason"] is None
    assert report["generation"]["enable_thinking"] is True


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


def test_vector_is_withheld_when_a_sample_score_leaves_zero_one():
    result, _ = _evaluate(_dataset_type((ANSWER_FN, 0.5), (DOUBLE_FN, 0.5)), _output(SAMPLES))

    # Sample scores are 0.5 * answer + 0.5 * 2: 1.5 for a right sample.
    assert result["eval_loss"] == pytest.approx(0.5 * 0.5 + 1.0)
    assert result["per_example_losses"] is None
    assert "outside [0, 1]" in result["grpo"]["vector_withheld_reason"]
    processed = require_grpo_absolute_outputs(process_evaluation_results({REPO: result}))
    assert isinstance(processed.results[REPO], RepoEvaluationFailed)
    assert "outside [0, 1]" in str(processed.results[REPO])


def test_vector_is_withheld_when_weights_do_not_sum_to_one():
    result, _ = _evaluate(_dataset_type((ANSWER_FN, 0.5)), _output(SAMPLES))

    assert result["eval_loss"] == pytest.approx(0.25)
    assert result["per_example_losses"] is None
    assert "sum to 0.5" in result["grpo"]["vector_withheld_reason"]


def test_a_reward_function_raising_fails_the_repo_instead_of_scoring_zero():
    samples = [[_sample("10")] * 4, [_sample("bad")] * 4]

    result, _ = _evaluate(_dataset_type((RAISES_ON_BAD, 1.0)), _output(samples))

    assert isinstance(result, str)
    assert result == "reward function reward_func_0_weight_1.00 raised ValueError: cannot grade this"
    assert isinstance(process_evaluation_results({REPO: result}).results[REPO], RepoEvaluationFailed)


def test_a_prompt_that_opens_the_reasoning_block_is_split_with_it():
    samples = [[GrpoSample(text="10", capped=True)] * 4, [GrpoSample(text="x</think>11", capped=False)] * 4]

    result, _ = _evaluate(_dataset_type((ANSWER_FN, 1.0)), _output(samples, opens=[True, True]))

    # Row 0 never closed the block the template opened, so it has no answer.
    assert result["per_example_losses"] == [1.0, 0.0]
    assert result["grpo"]["empty_answer_rate"] == 0.5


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
    monkeypatch.setattr(grpo_absolute.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, returncode=-9))
    job = GrpoGenerationJob(
        repo=REPO, original_model=BASE, prompts=["Q"], seed_key="t", settings=grpo_absolute.generation_settings()
    )

    outcome = grpo_absolute.generate_in_subprocess(job)

    assert isinstance(outcome, GrpoGenerationFailure)
    assert outcome.evaluation_error is True
    assert "-9" in outcome.error


def test_generation_output_written_by_the_process_is_read_back(monkeypatch):
    def fake_run(command, check):
        Path(command[-1]).write_text(_output(SAMPLES).model_dump_json())
        assert json.loads(Path(command[-2]).read_text())["repo"] == REPO
        return subprocess.CompletedProcess(command, returncode=0)

    monkeypatch.setattr(grpo_absolute.subprocess, "run", fake_run)
    job = GrpoGenerationJob(
        repo=REPO, original_model=BASE, prompts=["Q0", "Q1"], seed_key="t", settings=grpo_absolute.generation_settings()
    )

    assert grpo_absolute.generate_in_subprocess(job) == _output(SAMPLES)


def test_self_test_fails_before_any_model_when_a_function_cannot_run():
    dataset_type = _dataset_type(("def broken(completions, **kwargs):\n    import not_a_module\n    return []\n", 1.0))
    rows = rows_from_records(RECORDS, dataset_type)

    with pytest.raises(grpo_absolute.GrpoSelfTestFailed, match="not_a_module"):
        grpo_absolute.self_test(dataset_type.reward_functions, rows, dataset_type, processes=0)


def _run_main(monkeypatch, tmp_path, dataset_type, models, score_base=False, generate=None):
    dataset = tmp_path / "test.json"
    dataset.write_text(json.dumps(RECORDS))
    results_path = tmp_path / "results.json"
    monkeypatch.setattr(quant, "CONTAINER_EVAL_RESULTS_PATH", str(results_path))
    monkeypatch.setattr(grpo_absolute, "record_base_model_params", lambda model: None)
    monkeypatch.setattr(
        grpo_absolute,
        "grade_in_workers",
        lambda functions, rows, chunks, processes: grade_in_workers(functions, rows, chunks, processes=0),
    )
    generate = generate or Recorder(_output(SAMPLES))
    monkeypatch.setattr(grpo_absolute, "generate_in_subprocess", generate)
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


def test_incomplete_results_are_failed_evaluations():
    base = {"is_finetune": True, "eval_loss": 0.5, "per_example_losses": [0.5], "eval_set_fingerprint": "f" * 32}
    report = {
        "n_prompts": 1,
        "samples_per_prompt": 4,
        "capped_rate": 0.0,
        "empty_answer_rate": 0.0,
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
    assert {repo for repo, result in processed.results.items() if isinstance(result, RepoEvaluationFailed)} == {
        "no-report",
        "no-fingerprint",
        "no-vector",
    }
    assert isinstance(processed.results["complete"], EvaluationResultText)

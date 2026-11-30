from uuid import uuid4

import pytest

import core.constants.docker as docker_cst
import validator.evaluation.constants as vcst
from core.models.dataset_models import FileFormat
from core.models.dataset_models import GrpoDatasetType
from core.models.payload_models import EvaluationResultText
from core.models.reward_models import RewardFunction
from validator.evaluation import docker_evaluation
from validator.evaluation import local_evaluation
from validator.evaluation import runpod
from validator.evaluation.basilica_deployments import create_basilica_eval_runner_source
from validator.evaluation.errors import EvaluationInfraError
from validator.evaluation.errors import RepoEvaluationFailed
from validator.evaluation.evaluators.grpo_absolute import generation_settings
from validator.tasks.datasets.constants import CONTAINER_EVAL_RESULTS_PATH


DATASET = "https://bucket.example/test_data.json"
BASE = "org/base"
REPO = "org/repo-a"
OTHER = "org/repo-b"
DATASET_TYPE = GrpoDatasetType(
    field_prompt="prompt",
    extra_column="extra_data",
    reward_functions=[RewardFunction(reward_func="def f(completions, **kwargs):\n    return [1.0]\n", reward_weight=1.0)],
)
WITHIN_BATCH_KWARGS = {
    "repos",
    "model_name",
    "task_type",
    "image",
    "source",
    "build_env_for_repo",
    "gpu_count",
    "gpu_models",
    "min_gpu_memory_gb",
    "storage",
    "task_id",
    "psql_db",
    "repo_to_hotkey",
    "deployment_ids_by_repo",
    "reserve_deployment_id",
}


def _complete_result(eval_loss: float) -> dict:
    return {
        "is_finetune": True,
        "eval_loss": eval_loss,
        "per_example_losses": [1 - eval_loss],
        "eval_set_fingerprint": "f" * 32,
        "final_raw_rewards": {"reward_func_0_weight_1.00": eval_loss},
        "final_weighted_rewards": {"reward_func_0_weight_1.00": eval_loss},
        "weights": {"reward_func_0_weight_1.00": 1.0},
        "grpo": {
            "n_prompts": 1,
            "samples_per_prompt": 4,
            "capped_rate": 0.0,
            "empty_answer_rate": 0.0,
            "generation": generation_settings().model_dump(),
        },
    }


async def _dispatch(monkeypatch, repo_results: dict, **kwargs):
    captured = {}
    normalised = []

    async def fake_load_eval_pair_state_for_models(*_args, **_kwargs):
        return {}, {REPO: "hk_a", OTHER: "hk_b"}

    async def fake_run_remote_eval_repos(**remote_kwargs):
        captured.update(remote_kwargs)
        return repo_results

    def recording_normalize(results):
        normalised.append(results)
        return results

    monkeypatch.setattr(docker_evaluation, "load_eval_pair_state_for_models", fake_load_eval_pair_state_for_models)
    monkeypatch.setattr(docker_evaluation, "run_remote_eval_repos", fake_run_remote_eval_repos)
    monkeypatch.setattr(docker_evaluation, "normalize_rewards_and_compute_loss", recording_normalize)
    task_id = uuid4()
    results = await docker_evaluation.run_evaluation_basilica_text(
        dataset=DATASET,
        models=[REPO, OTHER],
        original_model=BASE,
        dataset_type=DATASET_TYPE,
        file_format=FileFormat.S3,
        num_gpus=2,
        task_id=task_id,
        psql_db=object(),
        **kwargs,
    )
    return results, captured, normalised, task_id


@pytest.mark.asyncio
async def test_without_absolute_scoring_the_within_batch_request_is_unchanged(monkeypatch):
    raw = {REPO: {REPO: {"is_finetune": True, "eval_loss": 0.4}}, OTHER: {OTHER: {"is_finetune": True, "eval_loss": 0.6}}}

    results, captured, normalised, task_id = await _dispatch(monkeypatch, raw)

    assert set(captured) == WITHIN_BATCH_KWARGS
    assert captured["task_type"] == "grpo"
    assert captured["image"] == docker_cst.VALIDATOR_DOCKER_IMAGE
    assert captured["source"] == create_basilica_eval_runner_source(
        ["python", "-m", "validator.evaluation.evaluators.grpo"], CONTAINER_EVAL_RESULTS_PATH
    )
    assert captured["gpu_count"] == 2
    assert captured["gpu_models"] == vcst.BASILICA_GPU_MODELS
    assert captured["reserve_deployment_id"] is True
    assert captured["task_id"] == task_id
    assert captured["build_env_for_repo"](REPO) == {
        "ORIGINAL_MODEL": BASE,
        "DATASET_TYPE": DATASET_TYPE.model_dump_json(),
        "FILE_FORMAT": FileFormat.JSON.value,
        "TRANSFORMERS_ALLOW_TORCH_LOAD": "true",
        **vcst.HF_CONTAINER_ENV,
        "MODELS": REPO,
        "DATASET_URL": DATASET,
    }
    assert len(normalised) == 1
    assert {repo: result.eval_loss for repo, result in results.results.items()} == {REPO: 0.4, OTHER: 0.6}


@pytest.mark.asyncio
async def test_absolute_scoring_runs_the_new_evaluator_per_repo_without_normalisation(monkeypatch):
    raw = {REPO: {REPO: _complete_result(0.75)}, OTHER: {OTHER: _complete_result(0.25)}}

    results, captured, normalised, task_id = await _dispatch(monkeypatch, raw, absolute_scoring=True)

    assert normalised == []
    assert captured["task_type"] == vcst.GRPO_ABSOLUTE_EVAL_TASK_TYPE
    assert captured["task_type"] not in runpod.SEQUENTIAL_EVAL_TASK_TYPES
    assert captured["image"] == docker_cst.GRPO_EVALUATOR_DOCKER_IMAGE == "gradientsio/grpo-evaluator:basilica"
    assert captured["source"] == create_basilica_eval_runner_source(
        ["python", "-m", "validator.evaluation.evaluators.grpo_absolute"], CONTAINER_EVAL_RESULTS_PATH
    )
    assert captured["requeue_infra_errors"] is True
    assert captured["repos"] == [REPO, OTHER]
    env = captured["build_env_for_repo"](OTHER)
    assert env["MODELS"] == OTHER
    assert env["DATASET_URL"] == DATASET
    assert env["DATASET_TYPE"] == DATASET_TYPE.model_dump_json()
    assert env[docker_cst.GRPO_EVAL_SEED_KEY_ENV] == str(task_id)
    assert docker_cst.GRPO_SCORE_BASE_MODEL_ENV not in env
    # Absolute scores: what each repo scored, not a share of the best one.
    assert {repo: result.eval_loss for repo, result in results.results.items()} == {REPO: 0.75, OTHER: 0.25}
    assert results.results[REPO].grpo.samples_per_prompt == 4


@pytest.mark.asyncio
async def test_absolute_scoring_never_scores_a_failed_deployment_or_an_incomplete_result(monkeypatch):
    incomplete = _complete_result(0.5)
    incomplete.pop("grpo")
    raw = {
        REPO: RuntimeError("deployment exploded"),
        OTHER: {OTHER: incomplete, vcst.GRPO_BASE_REFERENCE_RESULT_KEY: _complete_result(0.1)},
    }

    results, _, _, _ = await _dispatch(monkeypatch, raw, absolute_scoring=True)

    assert isinstance(results.results[REPO], EvaluationInfraError)
    assert isinstance(results.results[OTHER], RepoEvaluationFailed)
    assert "no grpo report" in str(results.results[OTHER])


@pytest.mark.asyncio
async def test_absolute_scoring_never_takes_the_base_entry_for_a_missing_repo_entry(monkeypatch):
    raw = {REPO: {vcst.GRPO_BASE_REFERENCE_RESULT_KEY: _complete_result(0.1)}, OTHER: {OTHER: _complete_result(0.2)}}

    results, _, _, _ = await _dispatch(monkeypatch, raw, absolute_scoring=True)

    assert isinstance(results.results[REPO], EvaluationInfraError)
    assert isinstance(results.results[OTHER], EvaluationResultText)


@pytest.mark.asyncio
async def test_absolute_grpo_repos_are_evaluated_in_parallel_on_runpod(monkeypatch):
    in_flight = 0
    max_in_flight = 0

    async def fake_single(*, repo, **_kwargs):
        nonlocal in_flight, max_in_flight
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        await runpod.asyncio.sleep(0.01)
        in_flight -= 1
        return {"eval_loss": 1.0}

    monkeypatch.setattr(runpod, "_run_single_runpod_eval_repo", fake_single)

    await runpod.run_runpod_eval_repos(
        repos=["a/one", "b/two"],
        model_name=BASE,
        task_type=vcst.GRPO_ABSOLUTE_EVAL_TASK_TYPE,
        image="eval:test",
        source="print('runner')",
        build_env_for_repo=lambda repo: {"MODELS": repo},
        gpu_count=1,
        task_id=None,
        psql_db=None,
        repo_to_hotkey={},
        persist_deployment_ids=False,
    )

    assert max_in_flight == 2


@pytest.mark.asyncio
async def test_local_docker_routes_on_absolute_scoring(monkeypatch):
    calls = []

    async def fake_grpo(*args, **kwargs):
        calls.append((args, kwargs))
        return "sentinel"

    monkeypatch.setattr(local_evaluation, "run_evaluation_docker_grpo", fake_grpo)
    args = ("/data/test.json", [REPO], BASE, DATASET_TYPE, FileFormat.JSON, [0])

    assert await local_evaluation.run_evaluation_docker_text(*args) == "sentinel"
    assert await local_evaluation.run_evaluation_docker_text(*args, absolute_scoring=True, seed_key="task-1") == "sentinel"

    assert calls == [(args, {}), (args, {"absolute_scoring": True, "seed_key": "task-1"})]


@pytest.mark.asyncio
async def test_local_absolute_scoring_takes_the_absolute_path(monkeypatch):
    calls = []

    async def fake_absolute(*args):
        calls.append(args)
        return "sentinel"

    def no_download(*_args, **_kwargs):
        raise AssertionError("the within-batch path ran")

    monkeypatch.setattr(local_evaluation, "_run_evaluation_docker_grpo_absolute", fake_absolute)
    monkeypatch.setattr(local_evaluation, "snapshot_download", no_download)

    result = await local_evaluation.run_evaluation_docker_grpo(
        "/data/test.json", [REPO], BASE, DATASET_TYPE, FileFormat.JSON, [0], absolute_scoring=True, seed_key="task-1"
    )

    assert result == "sentinel"
    assert calls == [("/data/test.json", [REPO], BASE, DATASET_TYPE, FileFormat.JSON, [0], "task-1", False)]

import ast
from pathlib import Path
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

import core.constants.docker as docker_cst
import validator.evaluation.constants as vcst
from core.models.dataset_models import FileFormat
from core.models.dataset_models import GrpoDatasetType
from core.models.payload_models import EvaluationResultText
from core.models.reward_models import RewardFunction
from validator.evaluation import code_grader
from validator.evaluation import docker_evaluation
from validator.evaluation import local_evaluation
from validator.evaluation import runpod
from validator.evaluation.basilica_deployments import create_basilica_eval_runner_source
from validator.evaluation.errors import EvaluationInfraError
from validator.evaluation.evaluators.grpo_absolute import generation_settings
from validator.tasks.datasets.constants import CONTAINER_EVAL_RESULTS_PATH
from validator.tasks.models import grpo_requires_absolute_scoring
from validator.tasks.models import refuse_within_batch_grpo
from validator.tasks.rewards.code_tests import REQUIRE_ISOLATION_ENV as CODE_REQUIRE_ISOLATION_ENV
from validator.tasks.rewards.code_tests import code_tests_reward_function
from validator.tasks.rewards.math_answer import math_answer_reward_function


GRPO_EVALUATOR = Path(__file__).parents[3] / "validator/evaluation/evaluators/grpo.py"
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
            "capped_while_thinking_rate": 0.0,
            "generation": generation_settings().model_dump(),
        },
    }


async def _dispatch(monkeypatch, repo_results: dict, dataset_type: GrpoDatasetType = DATASET_TYPE, **kwargs):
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
        dataset_type=dataset_type,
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
async def test_absolute_scoring_is_pinned_to_the_h100_family_with_the_gpus_it_was_given(monkeypatch):
    raw = {REPO: {REPO: _complete_result(0.75)}, OTHER: {OTHER: _complete_result(0.25)}}

    _, captured, _, _ = await _dispatch(monkeypatch, raw, absolute_scoring=True)

    assert captured["gpu_count"] == 2
    assert captured["gpu_models"] == vcst.GRPO_EVAL_GPU_MODELS == ["H100"]
    assert captured["runpod_instance_types"] == vcst.GRPO_EVAL_RUNPOD_INSTANCE_TYPES
    assert set(captured["runpod_instance_types"]) == {"NVIDIA H100 80GB HBM3", "NVIDIA H100 PCIe"}


def test_runpod_plan_for_an_absolute_grpo_eval_asks_for_two_h100s_of_the_allowed_skus():
    plan = runpod._build_service_plan(
        run_name="grpo-eval",
        image=docker_cst.GRPO_EVALUATOR_DOCKER_IMAGE,
        source="pass",
        env={},
        gpu_count=vcst.GRPO_EVAL_GPU_COUNT,
        gpu_models=vcst.GRPO_EVAL_GPU_MODELS,
        instance_types=vcst.GRPO_EVAL_RUNPOD_INSTANCE_TYPES,
    )

    configuration = plan["plan"]["run_spec"]["configuration"]
    assert configuration["resources"]["gpu"] == {"name": ["H100"], "count": {"min": 2, "max": 2}}
    assert configuration["instance_types"] == vcst.GRPO_EVAL_RUNPOD_INSTANCE_TYPES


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
    # An incomplete result is ours too (re-queued, then held), never the miner's failed evaluation.
    assert isinstance(results.results[OTHER], EvaluationInfraError)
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


# A task with rollout or SFT columns (the Affine GRPO task) is only ever scored absolutely, whatever the caller asks.
ROLLOUT_DATASET_TYPE = DATASET_TYPE.model_copy(update={"field_rollouts": "rollouts", "field_sft": "sft"})
SFT_ONLY_DATASET_TYPE = DATASET_TYPE.model_copy(update={"field_sft": "sft"})


def test_requires_absolute_scoring_only_with_rollout_or_sft_columns():
    assert grpo_requires_absolute_scoring(ROLLOUT_DATASET_TYPE)
    assert grpo_requires_absolute_scoring(SFT_ONLY_DATASET_TYPE)
    assert grpo_requires_absolute_scoring(DATASET_TYPE.model_copy(update={"field_rollouts": "rollouts"}))
    assert not grpo_requires_absolute_scoring(DATASET_TYPE)
    assert not grpo_requires_absolute_scoring(DATASET_TYPE.model_copy(update={"system_prompt": "Be brief."}))


@pytest.mark.asyncio
@pytest.mark.parametrize("dataset_type", [ROLLOUT_DATASET_TYPE, SFT_ONLY_DATASET_TYPE], ids=["rollouts", "sft-only"])
async def test_basilica_scores_a_rollout_task_absolutely_without_the_flag(monkeypatch, dataset_type):
    raw = {REPO: {REPO: _complete_result(0.75)}, OTHER: {OTHER: _complete_result(0.25)}}

    results, captured, normalised, _ = await _dispatch(monkeypatch, raw, dataset_type)

    assert normalised == []
    assert captured["image"] == docker_cst.GRPO_EVALUATOR_DOCKER_IMAGE
    assert captured["task_type"] == vcst.GRPO_ABSOLUTE_EVAL_TASK_TYPE
    assert captured["source"] == create_basilica_eval_runner_source(
        ["python", "-m", "validator.evaluation.evaluators.grpo_absolute"], CONTAINER_EVAL_RESULTS_PATH
    )
    assert captured["build_env_for_repo"](REPO)["DATASET_TYPE"] == dataset_type.model_dump_json()
    assert {repo: result.eval_loss for repo, result in results.results.items()} == {REPO: 0.75, OTHER: 0.25}


@pytest.mark.asyncio
async def test_the_basilica_within_batch_function_refuses_a_rollout_task(monkeypatch):
    remote = AsyncMock()
    monkeypatch.setattr(docker_evaluation, "run_remote_eval_repos", remote)
    monkeypatch.setattr(docker_evaluation, "load_eval_pair_state_for_models", AsyncMock(return_value=({}, {})))

    with pytest.raises(ValueError, match="requires absolute scoring"):
        await docker_evaluation.run_evaluation_basilica_grpo(DATASET, [REPO], BASE, ROLLOUT_DATASET_TYPE, FileFormat.S3, 1)

    remote.assert_not_awaited()


@pytest.mark.asyncio
async def test_local_router_sends_a_rollout_task_to_the_absolute_path_without_the_flag(monkeypatch):
    calls = []

    async def fake_grpo(*args, **kwargs):
        calls.append((args, kwargs))
        return "sentinel"

    monkeypatch.setattr(local_evaluation, "run_evaluation_docker_grpo", fake_grpo)
    args = ("/data/test.json", [REPO], BASE, ROLLOUT_DATASET_TYPE, FileFormat.JSON, [0])

    assert await local_evaluation.run_evaluation_docker_text(*args, seed_key="task-1") == "sentinel"

    assert calls == [(args, {"absolute_scoring": True, "seed_key": "task-1"})]


@pytest.mark.asyncio
async def test_local_grpo_scores_a_rollout_task_absolutely_without_the_flag(monkeypatch):
    absolute = AsyncMock(return_value="sentinel")
    within_batch = AsyncMock(side_effect=AssertionError("the within-batch path ran"))
    monkeypatch.setattr(local_evaluation, "_run_evaluation_docker_grpo_absolute", absolute)
    monkeypatch.setattr(local_evaluation, "_run_evaluation_docker_grpo_within_batch", within_batch)

    result = await local_evaluation.run_evaluation_docker_grpo(
        "/data/test.json", [REPO], BASE, ROLLOUT_DATASET_TYPE, FileFormat.JSON, [0], seed_key="task-1"
    )

    assert result == "sentinel"
    expected = ("/data/test.json", [REPO], BASE, ROLLOUT_DATASET_TYPE, FileFormat.JSON, [0], "task-1", False)
    assert absolute.await_args.args == expected


@pytest.mark.asyncio
async def test_local_grpo_without_the_flag_still_runs_within_batch_for_a_plain_task(monkeypatch):
    absolute = AsyncMock(side_effect=AssertionError("the absolute path ran"))
    within_batch = AsyncMock(return_value="sentinel")
    monkeypatch.setattr(local_evaluation, "_run_evaluation_docker_grpo_absolute", absolute)
    monkeypatch.setattr(local_evaluation, "_run_evaluation_docker_grpo_within_batch", within_batch)

    args = ("/data/test.json", [REPO], BASE, DATASET_TYPE, FileFormat.JSON, [0])
    assert await local_evaluation.run_evaluation_docker_grpo(*args) == "sentinel"
    assert within_batch.await_args.args == args


@pytest.mark.asyncio
async def test_the_local_within_batch_function_refuses_a_rollout_task(monkeypatch):
    def no_download(*_args, **_kwargs):
        raise AssertionError("the within-batch path started")

    monkeypatch.setattr(local_evaluation, "snapshot_download", no_download)

    with pytest.raises(ValueError, match="requires absolute scoring"):
        await local_evaluation._run_evaluation_docker_grpo_within_batch(
            "/data/test.json", [REPO], BASE, ROLLOUT_DATASET_TYPE, FileFormat.JSON, [0]
        )


def test_the_within_batch_evaluator_refuses_a_rollout_task_before_any_work():
    """evaluators/grpo.py needs axolotl and trl, which the test environment lacks, so its main() is checked by source:
    it refuses the dataset type before downloading the data or starting any subprocess."""
    tree = ast.parse(GRPO_EVALUATOR.read_text())
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
    called = [
        node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id
        for node in ast.walk(main)
        if isinstance(node, ast.Call) and isinstance(node.func, (ast.Attribute, ast.Name))
    ]
    refuse_at = called.index("refuse_within_batch_grpo")
    assert refuse_at < called.index("urlretrieve")
    assert refuse_at < called.index("run")
    with pytest.raises(ValueError, match="requires absolute scoring"):
        refuse_within_batch_grpo(GrpoDatasetType.model_validate_json(ROLLOUT_DATASET_TYPE.model_dump_json()))
    refuse_within_batch_grpo(DATASET_TYPE)


@pytest.mark.asyncio
@pytest.mark.parametrize("require_full_weights", [False, True])
async def test_full_weights_are_required_only_when_asked(monkeypatch, require_full_weights):
    raw = {REPO: {REPO: _complete_result(0.75)}, OTHER: {OTHER: _complete_result(0.25)}}
    kwargs = {"require_full_weights": True} if require_full_weights else {}

    _, captured, _, _ = await _dispatch(monkeypatch, raw, absolute_scoring=True, **kwargs)

    env = captured["build_env_for_repo"](REPO)
    assert (env.get(docker_cst.GRPO_REQUIRE_FULL_WEIGHTS_ENV) == "1") is require_full_weights
    assert env["ORIGINAL_MODEL"] == BASE


@pytest.mark.asyncio
async def test_full_weights_cannot_be_asked_of_the_within_batch_evaluator(monkeypatch):
    with pytest.raises(ValueError, match="require_full_weights"):
        await _dispatch(monkeypatch, {}, require_full_weights=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("seed_key", [None, "side_1:final:shard2"])
async def test_the_seed_key_is_the_task_id_unless_one_is_given(monkeypatch, seed_key):
    captured = {}

    async def fake_load_eval_pair_state_for_models(*_args, **_kwargs):
        return {}, {}

    async def fake_run_remote_eval_repos(**remote_kwargs):
        captured.update(remote_kwargs)
        return {REPO: {REPO: _complete_result(0.5)}}

    monkeypatch.setattr(docker_evaluation, "load_eval_pair_state_for_models", fake_load_eval_pair_state_for_models)
    monkeypatch.setattr(docker_evaluation, "run_remote_eval_repos", fake_run_remote_eval_repos)
    task_id = uuid4()
    kwargs = {"seed_key": seed_key} if seed_key is not None else {}

    await docker_evaluation.run_evaluation_basilica_grpo_absolute(
        DATASET, [REPO], BASE, DATASET_TYPE, FileFormat.JSON, 2, task_id=task_id, psql_db=object(), **kwargs
    )

    env = captured["build_env_for_repo"](REPO)
    assert env[docker_cst.GRPO_EVAL_SEED_KEY_ENV] == (seed_key if seed_key is not None else str(task_id))


@pytest.mark.asyncio
@pytest.mark.parametrize("time_limit", [True, False])
async def test_time_limit_off_turns_off_the_generation_limit_and_reaches_the_backend(monkeypatch, time_limit):
    captured = {}

    async def fake_load_eval_pair_state_for_models(*_args, **_kwargs):
        return {}, {}

    async def fake_run_remote_eval_repos(**remote_kwargs):
        captured.update(remote_kwargs)
        return {REPO: {REPO: _complete_result(0.5)}}

    monkeypatch.setattr(docker_evaluation, "load_eval_pair_state_for_models", fake_load_eval_pair_state_for_models)
    monkeypatch.setattr(docker_evaluation, "run_remote_eval_repos", fake_run_remote_eval_repos)

    await docker_evaluation.run_evaluation_basilica_grpo_absolute(
        DATASET, [REPO], BASE, DATASET_TYPE, FileFormat.JSON, 2, task_id=uuid4(), psql_db=object(), time_limit=time_limit
    )

    env = captured["build_env_for_repo"](REPO)
    assert (env.get(docker_cst.GRPO_EVAL_NO_TIME_LIMIT_ENV) == "1") is (not time_limit)
    assert captured["time_limit"] is time_limit


@pytest.mark.asyncio
@pytest.mark.parametrize("with_code_reward", [False, True])
async def test_a_code_tests_task_never_runs_programs_on_the_pod(monkeypatch, with_code_reward):
    """The pod of a code task only generates (test_code_grading.py covers the split); any other task's env is unchanged."""
    functions = [math_answer_reward_function()] + ([code_tests_reward_function()] if with_code_reward else [])
    dataset_type = GrpoDatasetType(field_prompt="prompt", extra_column="extra_data", reward_functions=functions)
    raw = dict()
    raw[REPO] = dict([(REPO, _complete_result(0.75))])
    raw[OTHER] = dict([(OTHER, _complete_result(0.25))])
    monkeypatch.setattr(docker_evaluation, "code_grading_runner", lambda: object())

    async def fake_plan(dataset, task_dataset_type):
        return code_grader.CodeGenerationPlan(
            rows=[],
            dataset_url="https://bucket.example/prompts.json",
            dataset_type=task_dataset_type.model_copy(update={"extra_column": None}),
        )

    async def no_grading(*_args, **_kwargs):
        return None

    monkeypatch.setattr(docker_evaluation, "plan_code_generation", fake_plan)
    monkeypatch.setattr(docker_evaluation, "grade_pod_results", no_grading)

    _, captured, _, _ = await _dispatch(monkeypatch, raw, dataset_type=dataset_type, absolute_scoring=True)

    env = captured["build_env_for_repo"](REPO)
    assert CODE_REQUIRE_ISOLATION_ENV not in env
    assert (env.get(docker_cst.GRPO_GENERATE_ONLY_ENV) == "1") is with_code_reward
    assert (env["DATASET_URL"] == DATASET) is not with_code_reward

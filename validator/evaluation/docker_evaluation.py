import asyncio
import json
import random
from collections.abc import Awaitable
from collections.abc import Callable
from urllib.parse import urlparse
from uuid import UUID

import core.constants.docker as docker_cst
import validator.evaluation.constants as vcst
from core.logging import get_logger
from core.models.dataset_models import ChatTemplateDatasetType
from core.models.dataset_models import DpoDatasetType
from core.models.dataset_models import FileFormat
from core.models.dataset_models import GrpoDatasetType
from core.models.dataset_models import InstructTextDatasetType
from core.models.image_models import ImageModelType
from core.models.image_models import ImageTrainingMode
from core.models.payload_models import DockerEvaluationResults
from core.models.payload_models import EvaluationResultText
from core.models.quant_models import AnyQuantFormat
from core.models.quant_models import QuantReferenceScore
from core.models.quant_models import QuantTaskSpec
from validator.db.database import PSQLDB
from validator.evaluation.basilica_deployments import create_basilica_eval_runner_source
from validator.evaluation.code_grader import code_grading_runner
from validator.evaluation.code_grader import grade_pod_results
from validator.evaluation.code_grader import plan_code_generation
from validator.evaluation.db_utils import load_eval_pair_state_for_models
from validator.evaluation.errors import EvaluationInfraError
from validator.evaluation.errors import RepoEvaluationFailed
from validator.evaluation.errors import as_infra_error
from validator.evaluation.quant_artifacts import decoded_model_prefix
from validator.evaluation.remote import run_remote_eval_repos
from validator.evaluation.result_processing import is_evaluation_error_result
from validator.evaluation.result_processing import normalize_rewards_and_compute_loss
from validator.evaluation.result_processing import process_evaluation_results
from validator.evaluation.result_processing import require_grpo_absolute_outputs
from validator.infrastructure.minio_client import async_minio_client
from validator.tasks.datasets.constants import CONTAINER_EVAL_RESULTS_PATH
from validator.tasks.models import grpo_requires_absolute_scoring
from validator.tasks.models import refuse_within_batch_grpo
from validator.tasks.rewards.code_tests import uses_code_tests_reward


logger = get_logger(__name__)


def _effective_remote_file_format(dataset: str, file_format: FileFormat) -> FileFormat:
    """Map an S3 transport URL to the downloaded file's parser format."""
    if file_format != FileFormat.S3:
        return file_format
    path = urlparse(dataset).path.lower()
    if path.endswith((".json", ".jsonl")):
        return FileFormat.JSON
    if path.endswith(".csv"):
        return FileFormat.CSV
    return file_format


async def _db_read_with_retry(coro_factory, op_name: str):
    last_exc = None
    for attempt in range(1, vcst.EVAL_DB_RETRY_ATTEMPTS + 1):
        try:
            return await coro_factory()
        except Exception as exc:
            last_exc = exc
            delay = vcst.EVAL_DB_RETRY_BASE_DELAY_SECONDS * (2 ** (attempt - 1))
            jitter = random.uniform(0.0, 0.3)
            if attempt < vcst.EVAL_DB_RETRY_ATTEMPTS:
                logger.warning(
                    f"DB read op '{op_name}' failed attempt {attempt}/{vcst.EVAL_DB_RETRY_ATTEMPTS}: {exc}; "
                    f"retrying in {delay + jitter:.2f}s"
                )
                await asyncio.sleep(delay + jitter)
            else:
                logger.error(f"DB read op '{op_name}' failed after {vcst.EVAL_DB_RETRY_ATTEMPTS} attempts: {exc}")
    raise last_exc


def _collect_repo_evaluation_results(models: list[str], repo_results: dict[str, dict | str]) -> dict[str, dict | str | int]:
    evaluation_results: dict[str, dict | str | int] = {}
    model_params_count = 0

    for repo in models:
        raw_result = repo_results.get(repo)
        if not isinstance(raw_result, dict):
            evaluation_results[repo] = str(raw_result)
            continue

        if raw_result.get("model_params_count") and model_params_count == 0:
            model_params_count = raw_result["model_params_count"]

        if repo in raw_result:
            evaluation_results[repo] = raw_result[repo]
            continue

        candidate_keys = [key for key in raw_result.keys() if key != "model_params_count"]
        if len(candidate_keys) == 1:
            evaluation_results[repo] = raw_result[candidate_keys[0]]
        else:
            evaluation_results[repo] = f"Evaluation failed: missing result key for repo {repo}"

    if model_params_count:
        evaluation_results["model_params_count"] = model_params_count

    return evaluation_results


def _collect_quant_repo_evaluation_results(
    models: list[str], repo_results: dict[str, dict | str | Exception]
) -> dict[str, dict | str | int | Exception]:
    """Each repo's entry from its deployment's results file.

    A deployment-level failure (no results file: an exception or a failure string from the backend) and a results
    file without the repo's entry are evaluation errors, never the repo's verdict: EvaluationInfraError. A per-repo
    string inside the results file is the evaluator's verdict and is kept for process_evaluation_results.
    """
    evaluation_results: dict[str, dict | str | int | Exception] = {}
    model_params_count = 0

    for repo in models:
        raw_result = repo_results.get(repo)
        if isinstance(raw_result, Exception):
            evaluation_results[repo] = as_infra_error(raw_result, f"Deployment for {repo} failed")
            continue
        if not isinstance(raw_result, dict):
            evaluation_results[repo] = EvaluationInfraError(f"Deployment for {repo} returned no results: {raw_result}")
            continue

        if raw_result.get("model_params_count") and model_params_count == 0:
            model_params_count = raw_result["model_params_count"]

        if repo in raw_result:
            evaluation_results[repo] = raw_result[repo]
            continue

        candidate_keys = [key for key in raw_result.keys() if key != "model_params_count"]
        if len(candidate_keys) == 1:
            evaluation_results[repo] = raw_result[candidate_keys[0]]
        else:
            evaluation_results[repo] = EvaluationInfraError(
                f"Evaluation results have no entry for {repo} (the evaluator subprocess died before writing it)"
            )

    if model_params_count:
        evaluation_results["model_params_count"] = model_params_count

    return evaluation_results


async def run_evaluation_basilica_text(
    dataset: str,
    models: list[str],
    original_model: str,
    dataset_type: InstructTextDatasetType | DpoDatasetType | GrpoDatasetType | ChatTemplateDatasetType,
    file_format: FileFormat,
    num_gpus: int,
    eval_seed: int | None = None,
    task_id: UUID | None = None,
    psql_db: PSQLDB | None = None,
    local_logging: bool | None = False,
    use_kl: bool = False,
    kl_coef: float | None = None,
    continuous_sft_tokenizer_repo: str | None = None,
    emit_per_example_losses: bool = False,
    absolute_scoring: bool = False,
    require_full_weights: bool = False,
) -> DockerEvaluationResults:
    """absolute_scoring (GRPO only) scores each repo on its own with evaluators/grpo_absolute.py instead of the
    within-batch evaluator; see run_evaluation_basilica_grpo_absolute. Ignored for the other dataset types. A GRPO task
    that requires absolute scoring (grpo_requires_absolute_scoring) is scored that way whatever the flag says.
    require_full_weights (absolute GRPO only, side tournament rounds): a LoRA adapter is the repo's failed evaluation."""
    deployment_ids_by_repo = {}
    db_deployment_ids_by_repo, repo_to_hotkey = await _db_read_with_retry(
        lambda: load_eval_pair_state_for_models(task_id, psql_db, models),
        "load_eval_pair_state_for_models",
    )
    for repo, dep_info in db_deployment_ids_by_repo.items():
        deployment_ids_by_repo.setdefault(repo, dep_info)
    task_type = type(dataset_type).__name__
    basilica_image = docker_cst.VALIDATOR_DOCKER_IMAGE
    if isinstance(dataset_type, (InstructTextDatasetType, ChatTemplateDatasetType)):
        command = ["python", "-m", "validator.evaluation.evaluators.instruct_text"]
    elif isinstance(dataset_type, DpoDatasetType):
        command = ["python", "-m", "validator.evaluation.evaluators.dpo"]
    elif isinstance(dataset_type, GrpoDatasetType):
        if not absolute_scoring and grpo_requires_absolute_scoring(dataset_type):
            logger.warning(f"Task {task_id}: GRPO task with rollout or SFT columns; scoring it absolutely though not requested")
            absolute_scoring = True
        if absolute_scoring:
            return await run_evaluation_basilica_grpo_absolute(
                dataset,
                models,
                original_model,
                dataset_type,
                file_format,
                num_gpus,
                task_id=task_id,
                psql_db=psql_db,
                deployment_ids_by_repo=deployment_ids_by_repo,
                local_logging=local_logging,
                require_full_weights=require_full_weights,
            )
        if require_full_weights:
            raise ValueError("require_full_weights is only enforced by the absolute GRPO evaluator")
        return await run_evaluation_basilica_grpo(
            dataset,
            models,
            original_model,
            dataset_type,
            file_format,
            num_gpus,
            task_id=task_id,
            psql_db=psql_db,
            deployment_ids_by_repo=deployment_ids_by_repo,
        )
    else:
        raise ValueError(f"Unsupported dataset type: {type(dataset_type)}")
    if not dataset.startswith("http://") and not dataset.startswith("https://"):
        raise ValueError(
            "Basilica text eval expects dataset to be an S3/HTTP URL. "
            "Use validator.evaluation.local_evaluation.run_evaluation_docker_text for local file paths."
        )
    dataset_type_str = dataset_type.model_dump_json()
    source = create_basilica_eval_runner_source(command, CONTAINER_EVAL_RESULTS_PATH)

    effective_file_format = _effective_remote_file_format(dataset, file_format)
    base_env = {
        "ORIGINAL_MODEL": original_model,
        "DATASET_TYPE": dataset_type_str,
        "FILE_FORMAT": effective_file_format.value,
        "TRANSFORMERS_ALLOW_TORCH_LOAD": "true",
        **vcst.HF_CONTAINER_ENV,
    }
    if use_kl:
        base_env[docker_cst.USE_KL_ENV] = "1"
        if kl_coef is not None:
            base_env[docker_cst.KL_COEF_ENV] = str(kl_coef)
    if continuous_sft_tokenizer_repo:
        base_env[docker_cst.CONTINUOUS_SFT_TOKENIZER_REPO_ENV] = continuous_sft_tokenizer_repo
    if emit_per_example_losses:
        base_env[docker_cst.EMIT_PER_EXAMPLE_LOSSES_ENV] = "1"

    logger.debug(f"Running Basilica {task_type} evaluation (per-repo deployments) for models: {models}")

    def build_env_for_repo(repo: str) -> dict[str, str]:
        repo_env = dict(base_env)
        repo_env["MODELS"] = repo
        repo_env["DATASET_URL"] = dataset
        return repo_env

    deployment_ids_str = {r: v for r, v in deployment_ids_by_repo.items() if isinstance(v, str)}

    repo_results = await run_remote_eval_repos(
        repos=models,
        model_name=original_model,
        task_type=task_type,
        image=basilica_image,
        source=source,
        build_env_for_repo=build_env_for_repo,
        gpu_count=max(1, num_gpus),
        gpu_models=vcst.BASILICA_GPU_MODELS,
        min_gpu_memory_gb=vcst.BASILICA_SGLANG_MIN_GPU_MEMORY_GB,
        storage=False,
        task_id=task_id,
        psql_db=psql_db,
        repo_to_hotkey=repo_to_hotkey,
        deployment_ids_by_repo=deployment_ids_str,
        local_logging=local_logging,
        persist_deployment_ids=True,
        reserve_deployment_id=True,
    )

    evaluation_results = _collect_repo_evaluation_results(models, repo_results)
    return process_evaluation_results(evaluation_results, is_image=False)


async def run_evaluation_basilica_quant(
    dataset: str,
    models: list[str],
    original_model: str,
    dataset_type: InstructTextDatasetType | ChatTemplateDatasetType,
    file_format: FileFormat,
    num_gpus: int,
    quant_spec: QuantTaskSpec | None,
    quant_format: AnyQuantFormat | None,
    task_id: UUID | None,
    psql_db: PSQLDB | None,
    local_logging: bool | None = False,
    decoded_model_urls: dict[str, dict[str, str]] | None = None,
    reference_models: dict[str, str] | None = None,
    cached_references: dict[str, dict[str, float]] | None = None,
    reference_only: bool = False,
    calibration_dataset: str | None = None,
) -> DockerEvaluationResults:
    """Score quant submissions through vLLM on an allowed H100 SKU. quant_spec is None on the freeform track.

    reference_only (the bf16 reference pre-pass, where each model is its own reference and nothing is quantised or
    decoded) also allows the A100 SKUs of QUANT_REFERENCE_ALLOWED_SKUS; the evaluator refuses it on any other run.

    calibration_dataset (reference_only runs only) is a second example set the same deployment scores with the model
    it already loaded; it comes back as the repo's result.quant_calibration_reference, None when it did not score or
    the image predates it.

    decoded_model_urls (freeform only) maps repo -> {filename: presigned url} of its decoded model;
    each deployment's env carries only its own repo's urls.

    reference_models maps repo -> the bf16 reference model its loss is normalised by (its own model on an
    own-model task, the common one otherwise) and cached_references repo -> {reference_key: loss} already
    measured for that reference: a deployment whose SKU is missing scores its reference too, and it comes back
    as that repo's result.quant_reference.
    """
    if calibration_dataset and not reference_only:
        raise ValueError("a calibration dataset is only scored on a reference-only run")
    deployment_ids_by_repo, repo_to_hotkey = await _db_read_with_retry(
        lambda: load_eval_pair_state_for_models(task_id, psql_db, models),
        "load_eval_pair_state_for_models",
    )
    command = ["python", "-m", "validator.evaluation.evaluators.quant"]
    base_env = {
        "ORIGINAL_MODEL": original_model,
        "DATASET_URL": dataset,
        # DATASET_TYPE and FILE_FORMAT mirror the text eval env; the quant evaluator reads only the
        # tokenised JSONL today.
        "DATASET_TYPE": dataset_type.model_dump_json(),
        "FILE_FORMAT": _effective_remote_file_format(dataset, file_format).value,
        # No GPU override: the evaluator accepts QUANT_EVAL_ALLOWED_SKUS (QUANT_REFERENCE_ALLOWED_SKUS on a bare reference).
        **vcst.HF_CONTAINER_ENV,
    }
    if reference_only:
        base_env[docker_cst.QUANT_REFERENCE_ONLY_ENV] = "1"
    if calibration_dataset:
        base_env[docker_cst.QUANT_CALIBRATION_DATASET_URL_ENV] = calibration_dataset
    if quant_spec is not None:
        base_env[docker_cst.QUANT_SPEC_ENV] = quant_spec.model_dump_json()
    if quant_format is not None:
        base_env[docker_cst.QUANT_FORMAT_ENV] = quant_format.value
    reference_models = reference_models or {}
    cached_references = cached_references or {}

    def build_env_for_repo(repo: str) -> dict[str, str]:
        env = {**base_env, "MODELS": repo}
        if repo in reference_models:
            env["ORIGINAL_MODEL"] = reference_models[repo]
            env[docker_cst.QUANT_REFERENCE_MODEL_ENV] = reference_models[repo]
            env[docker_cst.QUANT_CACHED_REFERENCES_ENV] = json.dumps(cached_references.get(repo, {}))
        if decoded_model_urls and repo in decoded_model_urls:
            env[docker_cst.DECODED_MODEL_URLS_ENV] = json.dumps({repo: decoded_model_urls[repo]})
        return env

    logger.debug(f"Running Basilica quant evaluation (per-repo deployments) for models: {models}")
    repo_results = await run_remote_eval_repos(
        repos=models,
        model_name=original_model,
        task_type=type(dataset_type).__name__,
        image=docker_cst.VALIDATOR_DOCKER_IMAGE_QUANT,
        source=create_basilica_eval_runner_source(command, CONTAINER_EVAL_RESULTS_PATH),
        build_env_for_repo=build_env_for_repo,
        gpu_count=max(1, num_gpus),
        gpu_models=vcst.QUANT_REFERENCE_GPU_MODELS if reference_only else vcst.QUANT_EVAL_GPU_MODELS,
        runpod_instance_types=(
            vcst.QUANT_REFERENCE_RUNPOD_INSTANCE_TYPES if reference_only else vcst.QUANT_EVAL_RUNPOD_INSTANCE_TYPES
        ),
        min_gpu_memory_gb=vcst.BASILICA_SGLANG_MIN_GPU_MEMORY_GB,
        storage=False,
        task_id=task_id,
        psql_db=psql_db,
        repo_to_hotkey=repo_to_hotkey,
        deployment_ids_by_repo={r: v for r, v in deployment_ids_by_repo.items() if isinstance(v, str)},
        local_logging=local_logging,
        persist_deployment_ids=True,
        reserve_deployment_id=True,
        requeue_infra_errors=True,
    )

    references = {repo: _pop_quant_reference(repo, raw, reference_models.get(repo)) for repo, raw in repo_results.items()}
    calibration_references = {
        repo: _pop_quant_reference(repo, raw, reference_models.get(repo), vcst.QUANT_CALIBRATION_REFERENCE_RESULT_KEY)
        for repo, raw in repo_results.items()
    }
    evaluation_results = _collect_quant_repo_evaluation_results(models, repo_results)
    processed = process_evaluation_results(evaluation_results, is_image=False)
    for repo, result in processed.results.items():
        # The quant evaluator turns every fault of the submission into a quant_failure result, so an error string for a
        # repo is an exception that escaped scoring (hub unreachable, engine setup): an evaluation error, not a scored fail.
        if isinstance(result, RepoEvaluationFailed):
            processed.results[repo] = EvaluationInfraError(f"Quant evaluator errored on {repo}: {result}")
    _log_quant_eval_gpus(task_id, processed)
    for repo, reference in references.items():
        result = processed.results.get(repo)
        if reference is not None and isinstance(result, EvaluationResultText):
            processed.results[repo] = result.model_copy(update={"quant_reference": reference})
    for repo, reference in calibration_references.items():
        result = processed.results.get(repo)
        if reference is not None and isinstance(result, EvaluationResultText):
            processed.results[repo] = result.model_copy(update={"quant_calibration_reference": reference})
    return processed


def _pop_quant_reference(
    repo: str, raw_result: dict | str, reference_model: str | None, key: str = vcst.QUANT_REFERENCE_RESULT_KEY
) -> QuantReferenceScore | None:
    """Take the same-deployment bf16 reference out of a repo's raw results; None when none was scored.

    key is the results-file entry to take: the reference on the test set, or the one on the calibration rows.
    A reference that did not score is logged, never fatal: the submission's own result stands, and finalize
    re-evaluates a row whose SKU still has no reference.
    """
    if not isinstance(raw_result, dict) or key not in raw_result:
        return None
    raw_reference = raw_result.pop(key)
    if reference_model is None:
        return None
    if not isinstance(raw_reference, dict) or is_evaluation_error_result(raw_reference):
        logger.error(f"bf16 reference {reference_model} errored in the deployment for {repo}: {raw_reference}")
        return None
    try:
        reference = EvaluationResultText.model_validate(raw_reference)
    except ValueError as e:
        logger.error(f"bf16 reference {reference_model} returned an unreadable result for {repo}: {e}")
        return None
    if reference.quant_failure or not reference.per_example_losses or not reference.eval_set_fingerprint:
        reason = reference.quant_failure or "no per-example losses or fingerprint"
        logger.error(f"bf16 reference {reference_model} did not score in the deployment for {repo}: {reason}")
        return None
    if reference.eval_gpu is None:
        logger.error(f"bf16 reference {reference_model} for {repo} carries no eval_gpu; it cannot be keyed by SKU")
        return None
    return QuantReferenceScore(
        model=reference_model,
        eval_loss=reference.eval_loss,
        per_example_losses=reference.per_example_losses,
        eval_set_fingerprint=reference.eval_set_fingerprint,
        eval_gpu=reference.eval_gpu,
    )


def _log_quant_eval_gpus(task_id: UUID | None, processed: DockerEvaluationResults) -> None:
    """One line per repo naming the SKU it was scored on; an override or a missing SKU is an error line."""
    for repo, result in processed.results.items():
        if not isinstance(result, EvaluationResultText) or result.eval_gpu is None:
            continue
        gpu = result.eval_gpu
        message = f"Quant eval of {repo} for task {task_id} ran on {gpu.name} ({gpu.sm_count} SMs, SKU {gpu.sku})"
        if gpu.override or gpu.sku is None:
            logger.error(f"{message}: GPU OVERRIDE, not an allowed quant eval SKU; this result is not comparable")
        else:
            logger.info(message)


async def _decoded_model_file_urls(bucket: str, prefix: str) -> dict[str, str] | None:
    """{filename: presigned url} under prefix, or None while its index is absent (upload incomplete)."""
    listing = await async_minio_client.list_objects(bucket, prefix=f"{prefix}/", recursive=False)
    names = [obj.object_name for obj in await asyncio.to_thread(list, listing)]
    if f"{prefix}/{docker_cst.DECODED_MODEL_INDEX_NAME}" not in names:
        return None
    return {name.removeprefix(f"{prefix}/"): await async_minio_client.get_presigned_url(bucket, name) for name in names}


async def decoded_model_urls_for(task_id: UUID, hotkey_to_repo: dict[str, str], bucket: str) -> dict[str, dict[str, str]]:
    """repo -> decoded-model file urls for every hotkey whose decode job finished uploading."""
    urls_by_repo = {}
    for hotkey, repo in hotkey_to_repo.items():
        file_urls = await _decoded_model_file_urls(bucket, decoded_model_prefix(task_id, hotkey))
        if file_urls is None:
            logger.warning(f"No decoded model index for {hotkey} on task {task_id}; {repo} will not be scored")
            continue
        urls_by_repo[repo] = file_urls
    return urls_by_repo


async def run_evaluation_basilica_grpo(
    dataset: str,
    models: list[str],
    original_model: str,
    dataset_type: GrpoDatasetType,
    file_format: FileFormat,
    num_gpus: int,
    task_id: UUID | None = None,
    psql_db: PSQLDB | None = None,
    deployment_ids_by_repo: dict[str, str | dict[str, str]] | None = None,
) -> DockerEvaluationResults:
    refuse_within_batch_grpo(dataset_type)
    deployment_ids_by_repo = deployment_ids_by_repo or {}
    db_deployment_ids_by_repo, repo_to_hotkey = await _db_read_with_retry(
        lambda: load_eval_pair_state_for_models(task_id, psql_db, models),
        "load_eval_pair_state_for_models",
    )
    for repo, dep_info in db_deployment_ids_by_repo.items():
        deployment_ids_by_repo.setdefault(repo, dep_info)
    """
    Run GRPO evaluation on Basilica with separate deployments per repo.
    """
    command = ["python", "-m", "validator.evaluation.evaluators.grpo"]
    if not dataset.startswith("http://") and not dataset.startswith("https://"):
        raise ValueError(
            "Basilica GRPO eval expects dataset to be an S3/HTTP URL. "
            "Use validator.evaluation.local_evaluation.run_evaluation_docker_grpo for local file paths."
        )
    dataset_type_str = dataset_type.model_dump_json()
    source = create_basilica_eval_runner_source(command, CONTAINER_EVAL_RESULTS_PATH)

    effective_file_format = _effective_remote_file_format(dataset, file_format)
    base_environment = {
        "ORIGINAL_MODEL": original_model,
        "DATASET_TYPE": dataset_type_str,
        "FILE_FORMAT": effective_file_format.value,
        "TRANSFORMERS_ALLOW_TORCH_LOAD": "true",
        **vcst.HF_CONTAINER_ENV,
    }

    logger.debug(f"Starting Basilica GRPO evaluation for {len(models)} repos: {models}")

    def build_env_for_repo(repo: str) -> dict[str, str]:
        repo_env = dict(base_environment)
        repo_env["MODELS"] = repo
        repo_env["DATASET_URL"] = dataset
        return repo_env

    deployment_ids_str = {r: v for r, v in deployment_ids_by_repo.items() if isinstance(v, str)}

    repo_results = await run_remote_eval_repos(
        repos=models,
        model_name=original_model,
        task_type="grpo",
        image=docker_cst.VALIDATOR_DOCKER_IMAGE,
        source=source,
        build_env_for_repo=build_env_for_repo,
        gpu_count=max(1, num_gpus),
        gpu_models=vcst.BASILICA_GPU_MODELS,
        min_gpu_memory_gb=vcst.BASILICA_SGLANG_MIN_GPU_MEMORY_GB,
        storage=False,
        task_id=task_id,
        psql_db=psql_db,
        repo_to_hotkey=repo_to_hotkey,
        deployment_ids_by_repo=deployment_ids_str,
        # Track every pod at reserve time (see image path) so a deploy that never reaches readiness
        # can't leak as an untracked orphan.
        reserve_deployment_id=True,
    )

    evaluation_results = _collect_repo_evaluation_results(models, repo_results)
    evaluation_results = normalize_rewards_and_compute_loss(evaluation_results)
    logger.debug(f"Grpo evaluation results post normalization: {evaluation_results}")
    return process_evaluation_results(evaluation_results, is_image=False)


async def run_evaluation_basilica_grpo_absolute(
    dataset: str,
    models: list[str],
    original_model: str,
    dataset_type: GrpoDatasetType,
    file_format: FileFormat,
    num_gpus: int,
    task_id: UUID | None = None,
    psql_db: PSQLDB | None = None,
    deployment_ids_by_repo: dict[str, str | dict[str, str]] | None = None,
    local_logging: bool | None = False,
    require_full_weights: bool = False,
    seed_key: str | None = None,
    deployment_id_persister: Callable[[str, str], Awaitable[None]] | None = None,
    time_limit: bool = True,
    decoding: dict[str, float | int] | None = None,
) -> DockerEvaluationResults:
    """Score each GRPO repo on its own: one deployment per repo on the GRPO evaluator image, no normalisation across repos.

    require_full_weights sets GRPO_REQUIRE_FULL_WEIGHTS=1: a LoRA adapter is the repo's failed evaluation, never merged.
    A task graded by the code tests reward is split (code_grading.py): the pod gets the test rows' prompts alone and
    GRPO_GENERATE_ONLY=1, and each repo's generation is graded by the code grader (code_grader.py, a `--network none`
    container on a CPU host) into the result the pod would have written. No grader configured, a test file that cannot
    be read or uploaded, or any grading failure is an evaluation error for the repo, never a score; with no grader
    configured no pod starts.
    seed_key (default: the task id) is the first part of every sampling seed; the side tournament's sharded evals, which
    run with no task id, pass their own.
    deployment_id_persister (repo, deployment id), with deployment_ids_by_repo as the resume input, lets a caller without a
    task row (the side tournament's shards) store and re-attach deployments itself.
    time_limit False (the side tournament's shards): no wall-clock limit anywhere: the evaluator's generation time limit
    is off (GRPO_EVAL_NO_TIME_LIMIT=1), the pod gets no max duration or TTL and the result is polled for as long as the
    deployment answers; only a deployment that stops answering (consecutive failed polls) or ends ends the eval.
    decoding (the crown runner's Runpod slice re-run): generation settings over the evaluator's own, sent as
    GRPO_EVAL_DECODING (grpo_absolute.eval_settings); None or empty: the evaluator's settings.

    Each deployment gets num_gpus GPUs (compute_required_gpus: GRPO_EVAL_GPU_COUNT) of the H100 family
    (GRPO_EVAL_GPU_MODELS, narrowed on Runpod to GRPO_EVAL_RUNPOD_INSTANCE_TYPES); the evaluator runs one engine per GPU.

    A deployment that fails, or a results file without the repo's entry, is an evaluation error (re-queued), never a
    score. A result without the per-prompt vector, the fingerprint or the `grpo` report is the repo's failed evaluation.
    """
    if not dataset.startswith("http://") and not dataset.startswith("https://"):
        raise ValueError(
            "Basilica GRPO eval expects dataset to be an S3/HTTP URL. "
            "Use validator.evaluation.local_evaluation.run_evaluation_docker_grpo for local file paths."
        )
    deployment_ids_by_repo = deployment_ids_by_repo or {}
    db_deployment_ids_by_repo, repo_to_hotkey = await _db_read_with_retry(
        lambda: load_eval_pair_state_for_models(task_id, psql_db, models),
        "load_eval_pair_state_for_models",
    )
    for repo, dep_info in db_deployment_ids_by_repo.items():
        deployment_ids_by_repo.setdefault(repo, dep_info)

    code_plan = None
    if uses_code_tests_reward(dataset_type.reward_functions):
        try:
            code_runner = code_grading_runner()
            code_plan = await plan_code_generation(dataset, dataset_type)
        except Exception as e:
            error = as_infra_error(e, "Code task evaluation could not start")
            logger.error(f"Task {task_id}: {error}; no pod started")
            return DockerEvaluationResults(results={repo: error for repo in models}, base_model_params_count=0)

    command = ["python", "-m", "validator.evaluation.evaluators.grpo_absolute"]
    base_env = {
        "ORIGINAL_MODEL": original_model,
        "DATASET_TYPE": dataset_type.model_dump_json(),
        "FILE_FORMAT": _effective_remote_file_format(dataset, file_format).value,
        "DATASET_URL": dataset,
        docker_cst.GRPO_EVAL_SEED_KEY_ENV: seed_key if seed_key is not None else (str(task_id) if task_id is not None else ""),
        **vcst.HF_CONTAINER_ENV,
    }
    if require_full_weights:
        base_env[docker_cst.GRPO_REQUIRE_FULL_WEIGHTS_ENV] = "1"
    if code_plan is not None:
        base_env["DATASET_TYPE"] = code_plan.dataset_type.model_dump_json()
        base_env["FILE_FORMAT"] = FileFormat.JSON.value
        base_env["DATASET_URL"] = code_plan.dataset_url
        base_env[docker_cst.GRPO_GENERATE_ONLY_ENV] = "1"
    if not time_limit:
        base_env[docker_cst.GRPO_EVAL_NO_TIME_LIMIT_ENV] = "1"
    if decoding:
        base_env[docker_cst.GRPO_EVAL_DECODING_ENV] = json.dumps(decoding, sort_keys=True)

    def build_env_for_repo(repo: str) -> dict[str, str]:
        return {**base_env, "MODELS": repo}

    logger.debug(f"Running Basilica GRPO absolute evaluation (per-repo deployments) for models: {models}")
    repo_results = await run_remote_eval_repos(
        repos=models,
        model_name=original_model,
        task_type=vcst.GRPO_ABSOLUTE_EVAL_TASK_TYPE,
        image=docker_cst.GRPO_EVALUATOR_DOCKER_IMAGE,
        source=create_basilica_eval_runner_source(command, CONTAINER_EVAL_RESULTS_PATH),
        build_env_for_repo=build_env_for_repo,
        gpu_count=max(1, num_gpus),
        gpu_models=vcst.GRPO_EVAL_GPU_MODELS,
        runpod_instance_types=vcst.GRPO_EVAL_RUNPOD_INSTANCE_TYPES,
        min_gpu_memory_gb=vcst.BASILICA_SGLANG_MIN_GPU_MEMORY_GB,
        storage=False,
        task_id=task_id,
        psql_db=psql_db,
        repo_to_hotkey=repo_to_hotkey,
        deployment_ids_by_repo={r: v for r, v in deployment_ids_by_repo.items() if isinstance(v, str)},
        local_logging=local_logging,
        persist_deployment_ids=True,
        reserve_deployment_id=True,
        requeue_infra_errors=True,
        time_limit=time_limit,
        **({"deployment_id_persister": deployment_id_persister} if deployment_id_persister is not None else {}),
    )

    for raw_result in repo_results.values():
        # A base-model entry (GRPO_SCORE_BASE_MODEL, never set here) has no reader yet; dropped so it can never stand in
        # for a repo whose own entry is missing.
        if isinstance(raw_result, dict):
            raw_result.pop(vcst.GRPO_BASE_REFERENCE_RESULT_KEY, None)
    if code_plan is not None:
        await grade_pod_results(models, repo_results, code_plan.rows, dataset_type, code_runner)
    evaluation_results = _collect_quant_repo_evaluation_results(models, repo_results)
    return require_grpo_absolute_outputs(process_evaluation_results(evaluation_results, is_image=False))


async def run_embedding_scan_basilica(
    job_json: str,
    label: str,
    deployment_id: str | None = None,
    deployment_id_persister: Callable[[str, str], Awaitable[None]] | None = None,
) -> dict:
    """Run the side tournament's embedding scan (ops/tools/side_tournament/scan_embed.py) as one pod on the GRPO evaluator
    image, on the same backends and the same GPU family as the absolute GRPO evals, and return the job's result file.

    job_json carries presigned urls: never logged. label names the pod's log lines. A deployment_id re-attaches to a live pod;
    deployment_id_persister (label, deployment id) lets the caller store it. A pod that fails, or a result that is not a
    dict, raises: the caller retries later (it is never a miner's verdict).
    """
    command = ["python", "-m", "ops.tools.side_tournament.scan_embed", "--from-env"]
    repo_results = await run_remote_eval_repos(
        repos=[label],
        model_name=vcst.SIDE_EMBED_SCAN_TASK_TYPE,
        task_type=vcst.SIDE_EMBED_SCAN_TASK_TYPE,
        image=docker_cst.GRPO_EVALUATOR_DOCKER_IMAGE,
        source=create_basilica_eval_runner_source(command, CONTAINER_EVAL_RESULTS_PATH),
        build_env_for_repo=lambda _repo: {docker_cst.SIDE_EMBED_SCAN_JOB_ENV: job_json, **vcst.HF_CONTAINER_ENV},
        gpu_count=vcst.SIDE_EMBED_SCAN_GPU_COUNT,
        gpu_models=vcst.GRPO_EVAL_GPU_MODELS,
        runpod_instance_types=vcst.GRPO_EVAL_RUNPOD_INSTANCE_TYPES,
        min_gpu_memory_gb=vcst.BASILICA_SGLANG_MIN_GPU_MEMORY_GB,
        storage=False,
        task_id=None,
        psql_db=None,
        repo_to_hotkey={},
        deployment_ids_by_repo={label: deployment_id} if deployment_id else {},
        local_logging=False,
        persist_deployment_ids=deployment_id_persister is not None,
        reserve_deployment_id=False,
        requeue_infra_errors=True,
        **({"deployment_id_persister": deployment_id_persister} if deployment_id_persister is not None else {}),
    )
    result = repo_results.get(label)
    if not isinstance(result, dict):
        raise RuntimeError(f"The embedding scan pod gave no result: {str(result)[:200]}")
    return result


async def run_evaluation_basilica_image(
    test_split_url: str,
    original_model_repo: str,
    models: list[str],
    model_type: ImageModelType,
    training_mode: ImageTrainingMode,
    num_gpus: int,
    eval_seed: int,
    trigger_word: str | None = None,
    task_id: UUID | None = None,
    psql_db: PSQLDB | None = None,
) -> DockerEvaluationResults:
    deployment_ids_by_repo = {}
    db_deployment_ids_by_repo, repo_to_hotkey = await _db_read_with_retry(
        lambda: load_eval_pair_state_for_models(task_id, psql_db, models),
        "load_eval_pair_state_for_models",
    )
    for repo, dep_info in db_deployment_ids_by_repo.items():
        deployment_ids_by_repo.setdefault(repo, dep_info)
    if not test_split_url.startswith("http://") and not test_split_url.startswith("https://"):
        raise ValueError("Basilica image eval expects TEST_SPLIT_URL to be an S3/HTTP URL.")
    if model_type == ImageModelType.SDXL:
        raise ValueError("SDXL is not supported by image prediction L2 evaluation")
    command = ["/app/start.sh"]
    source = create_basilica_eval_runner_source(
        command,
        CONTAINER_EVAL_RESULTS_PATH,
    )

    base_env = {
        "ORIGINAL_MODEL_REPO": original_model_repo,
        "MODEL_TYPE": model_type.value,
        "IMAGE_TRAINING_MODE": training_mode.value,
        "IMAGE_EVAL_SEED": str(eval_seed),
        "TRANSFORMERS_ALLOW_TORCH_LOAD": "true",
        "PYTHONUNBUFFERED": "1",
        **vcst.HF_CONTAINER_ENV_IMAGE,
    }
    if trigger_word:
        base_env["TRIGGER_WORD"] = trigger_word

    logger.debug(f"Starting Basilica image evaluation for {len(models)} repos: {models}")

    def build_env_for_repo(repo: str) -> dict[str, str]:
        repo_env = dict(base_env)
        repo_env["MODELS"] = repo
        repo_env["TEST_SPLIT_URL"] = test_split_url
        return repo_env

    deployment_ids_str = {r: v for r, v in deployment_ids_by_repo.items() if isinstance(v, str)}

    toolkit_eval_models = {
        ImageModelType.FLUX2_KLEIN_4B,
        ImageModelType.QWEN_IMAGE_EDIT_2511,
        ImageModelType.HIDREAM_O1,
        ImageModelType.MOSS_IMAGE_BASE,
    }
    if model_type in toolkit_eval_models:
        evaluator_image = docker_cst.VALIDATOR_DOCKER_IMAGE_DIFFUSION_TOOLKIT
    else:
        evaluator_image = docker_cst.VALIDATOR_DOCKER_IMAGE_DIFFUSION

    repo_results = await run_remote_eval_repos(
        repos=models,
        model_name=original_model_repo,
        task_type="image",
        image=evaluator_image,
        source=source,
        build_env_for_repo=build_env_for_repo,
        gpu_count=max(1, num_gpus),
        gpu_models=vcst.BASILICA_GPU_MODELS,
        min_gpu_memory_gb=vcst.BASILICA_SGLANG_MIN_GPU_MEMORY_GB,
        storage=False,
        task_id=task_id,
        psql_db=psql_db,
        repo_to_hotkey=repo_to_hotkey,
        deployment_ids_by_repo=deployment_ids_str,
        # Stamp deployment_id on the eval row at reserve time (pre-deploy). Image (FLUX) deploys
        # bounce on GPU capacity and often never reach readiness, so the readiness-callback persist
        # never fires — leaving a live-but-untracked pod that only the slow orphan grace reaps.
        # Reserving under the deployment name keeps every image pod tracked from birth.
        reserve_deployment_id=True,
    )

    evaluation_results = _collect_repo_evaluation_results(models, repo_results)
    return process_evaluation_results(evaluation_results, is_image=True)

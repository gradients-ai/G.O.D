import asyncio
import io
import json
import os
import shutil
import tarfile
import tempfile
from pathlib import Path

import docker
from docker.types import Mount
from huggingface_hub import snapshot_download

import core.constants.docker as docker_cst
import validator.evaluation.constants as vcst
from core.constants.paths import CACHE_DIR_HUB
from core.downloads import download_s3_file
from core.logging import get_all_context_tags
from core.logging import get_logger
from core.logging import stream_container_logs
from core.models.dataset_models import ChatTemplateDatasetType
from core.models.dataset_models import DpoDatasetType
from core.models.dataset_models import FileFormat
from core.models.dataset_models import GrpoDatasetType
from core.models.dataset_models import InstructTextDatasetType
from core.models.image_models import ImageModelType
from core.models.image_models import ImageTrainingMode
from core.models.payload_models import DockerEvaluationResults
from validator.evaluation.code_grader import code_grading_runner
from validator.evaluation.code_grader import grade_entry
from validator.evaluation.code_grading import generation_records
from validator.evaluation.errors import as_infra_error
from validator.evaluation.grpo_generation import load_rows
from validator.evaluation.result_processing import normalize_rewards_and_compute_loss
from validator.evaluation.result_processing import process_evaluation_results
from validator.evaluation.result_processing import require_grpo_absolute_outputs
from validator.tasks.datasets.constants import CONTAINER_EVAL_RESULTS_PATH
from validator.tasks.datasets.preparation import unzip_to_temp_path
from validator.tasks.models import grpo_requires_absolute_scoring
from validator.tasks.models import refuse_within_batch_grpo
from validator.tasks.rewards.code_tests import uses_code_tests_reward


logger = get_logger(__name__)


async def cleanup_resources(client):
    """Clean up Docker resources including containers, images, and volumes."""
    try:
        await asyncio.to_thread(client.containers.prune)
        await asyncio.to_thread(client.images.prune, filters={"dangling": True})
        await asyncio.to_thread(client.volumes.prune)
        logger.debug("Completed Docker resource cleanup")
    except Exception as e:
        logger.error(f"Cleanup failed: {str(e)}")


async def get_json_results_from_container(container, results_path: str):
    archive_data = await asyncio.to_thread(container.get_archive, results_path)
    tar_stream = archive_data[0]
    results_filename = os.path.basename(results_path)

    file_like_object = io.BytesIO()
    for chunk in tar_stream:
        file_like_object.write(chunk)
    file_like_object.seek(0)

    with tarfile.open(fileobj=file_like_object) as tar:
        members = tar.getnames()
        logger.debug(f"Tar archive members: {members}")
        eval_results_file = None
        for member_info in tar.getmembers():
            if member_info.name.endswith(results_filename):
                eval_results_file = tar.extractfile(member_info)
                break

        if eval_results_file is None:
            raise Exception(f"Evaluation results file {results_filename} not found in tar archive")

        eval_results_content = eval_results_file.read().decode("utf-8")
        return json.loads(eval_results_content)


async def get_evaluation_results(container):
    return await get_json_results_from_container(container, CONTAINER_EVAL_RESULTS_PATH)


async def run_evaluation_docker_text(
    dataset: str,
    models: list[str],
    original_model: str,
    dataset_type: InstructTextDatasetType | DpoDatasetType | GrpoDatasetType | ChatTemplateDatasetType,
    file_format: FileFormat,
    gpu_ids: list[int],
    eval_seed: int | None = None,
    continuous_sft_tokenizer_repo: str | None = None,
    absolute_scoring: bool = False,
    seed_key: str | None = None,
) -> DockerEvaluationResults:
    """absolute_scoring and seed_key: GRPO only, see run_evaluation_docker_grpo. A GRPO task that requires absolute
    scoring (grpo_requires_absolute_scoring) is scored that way whatever the flag says."""
    if isinstance(dataset_type, (InstructTextDatasetType, ChatTemplateDatasetType)):
        command = ["python", "-m", "validator.evaluation.evaluators.instruct_text"]
    elif isinstance(dataset_type, DpoDatasetType):
        command = ["python", "-m", "validator.evaluation.evaluators.dpo"]
    elif isinstance(dataset_type, GrpoDatasetType):
        if absolute_scoring or grpo_requires_absolute_scoring(dataset_type):
            return await run_evaluation_docker_grpo(
                dataset, models, original_model, dataset_type, file_format, gpu_ids, absolute_scoring=True, seed_key=seed_key
            )
        return await run_evaluation_docker_grpo(dataset, models, original_model, dataset_type, file_format, gpu_ids)
    else:
        raise ValueError(f"Unsupported dataset type: {type(dataset_type)}")

    task_type = type(dataset_type).__name__
    client = docker.from_env()
    dataset_type_str = dataset_type.model_dump_json()
    dataset_filename = os.path.basename(dataset)
    dataset_dir = os.path.dirname(os.path.abspath(dataset))

    environment = {
        "DATASET": f"/workspace/input_data/{dataset_filename}",
        "MODELS": ",".join(models),
        "ORIGINAL_MODEL": original_model,
        "DATASET_TYPE": dataset_type_str,
        "FILE_FORMAT": file_format.value,
        "TRANSFORMERS_ALLOW_TORCH_LOAD": "true",
    }
    if continuous_sft_tokenizer_repo:
        environment[docker_cst.CONTINUOUS_SFT_TOKENIZER_REPO_ENV] = continuous_sft_tokenizer_repo
    logger.info(f"Running {task_type} evaluation for models: {models}")

    volume_bindings = {
        dataset_dir: {"bind": "/workspace/input_data", "mode": "ro"},
        os.path.expanduser(CACHE_DIR_HUB): {"bind": "/root/.cache/huggingface/hub", "mode": "rw"},
    }

    container = None
    retry_delay = 5.0
    try:
        while True:
            try:
                container = await asyncio.to_thread(
                    client.containers.run,
                    docker_cst.VALIDATOR_DOCKER_IMAGE,
                    command=command,
                    environment=environment,
                    volumes=volume_bindings,
                    runtime="nvidia",
                    device_requests=[
                        docker.types.DeviceRequest(capabilities=[["gpu"]], device_ids=[str(gid) for gid in gpu_ids])
                    ],
                    detach=True,
                )
                log_task = asyncio.create_task(asyncio.to_thread(stream_container_logs, container, None, get_all_context_tags()))
                result = await asyncio.to_thread(container.wait)
                log_task.cancel()

                if result["StatusCode"] != 0:
                    raise Exception(f"Container exited with status {result['StatusCode']}")

                eval_results = await get_evaluation_results(container)
                return process_evaluation_results(eval_results, is_image=False)
            except Exception as e:
                logger.error(
                    f"Failed to retrieve {task_type} evaluation results: {str(e)}, retrying in {retry_delay}s...",
                    exc_info=True,
                )
                if container is not None:
                    try:
                        await asyncio.to_thread(container.remove, force=True)
                        container = None
                    except Exception:
                        pass
                await asyncio.sleep(retry_delay)
    finally:
        try:
            if container is not None:
                await asyncio.to_thread(container.remove, force=True)
            await cleanup_resources(client)
        except Exception as e:
            logger.info(f"A problem with cleaning up {e}")
        client.close()


async def run_evaluation_docker_grpo(
    dataset: str,
    models: list[str],
    original_model: str,
    dataset_type: GrpoDatasetType,
    file_format: FileFormat,
    gpu_ids: list[int],
    absolute_scoring: bool = False,
    seed_key: str | None = None,
    score_base_model: bool = False,
) -> DockerEvaluationResults:
    """absolute_scoring scores each repo on its own with evaluators/grpo_absolute.py on the GRPO evaluator image, with
    no normalisation across repos; seed_key (the task id) keys its sampling seeds and score_base_model also scores
    original_model. Without it, the within-batch evaluator runs and the scores are normalised across repos. A task that
    requires absolute scoring (grpo_requires_absolute_scoring) is scored absolutely whatever the flag says."""
    if absolute_scoring or grpo_requires_absolute_scoring(dataset_type):
        return await _run_evaluation_docker_grpo_absolute(
            dataset, models, original_model, dataset_type, file_format, gpu_ids, seed_key, score_base_model
        )
    return await _run_evaluation_docker_grpo_within_batch(dataset, models, original_model, dataset_type, file_format, gpu_ids)


async def _run_evaluation_docker_grpo_within_batch(
    dataset: str,
    models: list[str],
    original_model: str,
    dataset_type: GrpoDatasetType,
    file_format: FileFormat,
    gpu_ids: list[int],
) -> DockerEvaluationResults:
    """The within-batch evaluator (evaluators/grpo.py on the text image), one container per repo, scores normalised
    across repos. Refuses a task that requires absolute scoring."""
    refuse_within_batch_grpo(dataset_type)
    logger.info(f"Downloading original GRPO model: {original_model}")
    cache_dir = os.path.expanduser(CACHE_DIR_HUB)
    await asyncio.to_thread(snapshot_download, repo_id=original_model, cache_dir=cache_dir, ignore_patterns=None)

    command = ["python", "-m", "validator.evaluation.evaluators.grpo"]
    dataset_type_str = dataset_type.model_dump_json()
    dataset_filename = os.path.basename(dataset)
    dataset_dir = os.path.dirname(os.path.abspath(dataset))

    base_environment = {
        "DATASET": f"/workspace/input_data/{dataset_filename}",
        "ORIGINAL_MODEL": original_model,
        "DATASET_TYPE": dataset_type_str,
        "FILE_FORMAT": file_format.value,
        "TRANSFORMERS_ALLOW_TORCH_LOAD": "true",
        "HF_HOME": "/root/.cache/huggingface",
        "TRANSFORMERS_CACHE": "/root/.cache/huggingface/hub",
        "HF_DATASETS_CACHE": "/root/.cache/huggingface/datasets",
    }
    volume_bindings = {
        dataset_dir: {"bind": "/workspace/input_data", "mode": "ro"},
        os.path.expanduser(CACHE_DIR_HUB): {"bind": "/root/.cache/huggingface/hub", "mode": "rw"},
    }

    logger.info(f"Starting sequential GRPO evaluation for {len(models)} repos: {models}")
    evaluation_results = {}
    for repo in models:
        client = docker.from_env()
        environment = base_environment.copy()
        environment["MODELS"] = repo
        retry_delay = 5.0

        model_path = None
        while model_path is None:
            try:
                model_path = await asyncio.to_thread(
                    snapshot_download,
                    repo_id=repo,
                    cache_dir=cache_dir,
                    ignore_patterns=["*.h5", "*.ot", "*.msgpack", "*.pkl", "*.pth"],
                )
            except Exception as e:
                logger.error(f"Failed to download {repo}: {str(e)}, retrying in {retry_delay}s...")
                await asyncio.sleep(retry_delay)

        container = None
        while True:
            try:
                container = await asyncio.to_thread(
                    client.containers.run,
                    docker_cst.VALIDATOR_DOCKER_IMAGE,
                    command=command,
                    environment=environment,
                    volumes=volume_bindings,
                    runtime="nvidia",
                    device_requests=[
                        docker.types.DeviceRequest(capabilities=[["gpu"]], device_ids=[str(gid) for gid in gpu_ids])
                    ],
                    detach=True,
                    network_mode="none",
                )

                log_task = asyncio.create_task(asyncio.to_thread(stream_container_logs, container, None, get_all_context_tags()))
                result = await asyncio.to_thread(container.wait)
                log_task.cancel()

                if result["StatusCode"] != 0:
                    raise Exception(f"Container for {repo} exited with non-zero status: {result['StatusCode']}")

                eval_results = await get_evaluation_results(container)
                evaluation_results[repo] = eval_results[repo]
                if "model_params_count" in eval_results and "model_params_count" not in evaluation_results:
                    evaluation_results["model_params_count"] = eval_results["model_params_count"]
                break
            except Exception as e:
                logger.error(f"Failed to evaluate repo {repo}: {str(e)}, retrying in {retry_delay}s...", exc_info=True)
                if container is not None:
                    try:
                        await asyncio.to_thread(container.remove, force=True)
                    except Exception:
                        pass
                await asyncio.sleep(retry_delay)
            finally:
                if container is not None:
                    try:
                        await asyncio.to_thread(container.remove, force=True)
                        await cleanup_resources(client)
                    except Exception as e:
                        logger.info(f"Problem with cleaning up container for {repo}: {e}")
        client.close()

    evaluation_results = normalize_rewards_and_compute_loss(evaluation_results)
    logger.debug(f"Grpo evaluation results post normalization: {evaluation_results}")
    return process_evaluation_results(evaluation_results, is_image=False)


async def _run_evaluation_docker_grpo_absolute(
    dataset: str,
    models: list[str],
    original_model: str,
    dataset_type: GrpoDatasetType,
    file_format: FileFormat,
    gpu_ids: list[int],
    seed_key: str | None,
    score_base_model: bool,
) -> DockerEvaluationResults:
    """One container per repo. The container reaches the hub itself (LoRA detection and the finetune check need it), so
    it has network. A container that exits non-zero is an evaluation error for its repo, never retried in a loop.

    A code task is split as on the remote path (code_grading.py): the container gets a prompt-only copy of the test file
    (never the file itself, whose tests its programs could read) and GRPO_GENERATE_ONLY=1, and each repo's generation is
    graded by the code grader (code_grader.py). No grader configured is an evaluation error for every repo."""
    code_rows = None
    code_dir = None
    grade = None
    if uses_code_tests_reward(dataset_type.reward_functions):
        try:
            code_runner = code_grading_runner()
            code_rows = load_rows(Path(dataset), dataset_type)
            if not code_rows:
                raise ValueError(f"test set {dataset} has no rows")
        except Exception as e:
            error = as_infra_error(e, "Code task evaluation could not start")
            logger.error(f"{error}; no container started")
            return DockerEvaluationResults(results={repo: error for repo in models}, base_model_params_count=0)
        records, pod_dataset_type = generation_records(code_rows, dataset_type)
        code_dir = tempfile.mkdtemp(prefix="code-generation-")
        dataset = os.path.join(code_dir, "prompts.json")
        with open(dataset, "w", encoding="utf-8") as handle:
            json.dump(records, handle, ensure_ascii=False)

        async def grade(repo: str, entry: object) -> object:
            return await grade_entry(repo, entry, code_rows, dataset_type, code_runner)

    try:
        return await _run_grpo_absolute_containers(
            dataset,
            models,
            original_model,
            pod_dataset_type if code_rows is not None else dataset_type,
            FileFormat.JSON if code_rows is not None else file_format,
            gpu_ids,
            seed_key,
            score_base_model,
            grade=grade,
        )
    finally:
        if code_dir is not None:
            shutil.rmtree(code_dir, ignore_errors=True)


async def _run_grpo_absolute_containers(
    dataset: str,
    models: list[str],
    original_model: str,
    dataset_type: GrpoDatasetType,
    file_format: FileFormat,
    gpu_ids: list[int],
    seed_key: str | None,
    score_base_model: bool,
    grade=None,
) -> DockerEvaluationResults:
    dataset_filename = os.path.basename(dataset)
    dataset_dir = os.path.dirname(os.path.abspath(dataset))
    base_environment = {
        "DATASET": f"/workspace/input_data/{dataset_filename}",
        "ORIGINAL_MODEL": original_model,
        "DATASET_TYPE": dataset_type.model_dump_json(),
        "FILE_FORMAT": file_format.value,
        docker_cst.GRPO_EVAL_SEED_KEY_ENV: seed_key or "",
        **vcst.HF_CONTAINER_ENV,
    }
    if grade is not None:
        base_environment[docker_cst.GRPO_GENERATE_ONLY_ENV] = "1"
    if score_base_model:
        base_environment[docker_cst.GRPO_SCORE_BASE_MODEL_ENV] = "1"
    volume_bindings = {
        dataset_dir: {"bind": "/workspace/input_data", "mode": "ro"},
        os.path.expanduser(CACHE_DIR_HUB): {"bind": "/root/.cache/huggingface/hub", "mode": "rw"},
    }
    command = ["python", "-m", "validator.evaluation.evaluators.grpo_absolute"]

    logger.info(f"Starting GRPO absolute evaluation for {len(models)} repos: {models}")
    evaluation_results: dict = {}
    for repo in models:
        client = docker.from_env()
        container = None
        try:
            container = await asyncio.to_thread(
                client.containers.run,
                docker_cst.GRPO_EVALUATOR_DOCKER_IMAGE,
                command=command,
                environment={**base_environment, "MODELS": repo},
                volumes=volume_bindings,
                runtime="nvidia",
                device_requests=[docker.types.DeviceRequest(capabilities=[["gpu"]], device_ids=[str(gid) for gid in gpu_ids])],
                detach=True,
            )
            log_task = asyncio.create_task(asyncio.to_thread(stream_container_logs, container, None, get_all_context_tags()))
            result = await asyncio.to_thread(container.wait)
            log_task.cancel()
            if result["StatusCode"] != 0:
                raise RuntimeError(f"GRPO absolute evaluator for {repo} exited with status {result['StatusCode']}")
            eval_results = await get_evaluation_results(container)
            if repo not in eval_results:
                raise RuntimeError(f"GRPO absolute evaluator wrote no result for {repo}")
            evaluation_results[repo] = eval_results[repo] if grade is None else await grade(repo, eval_results[repo])
            if "model_params_count" in eval_results and "model_params_count" not in evaluation_results:
                evaluation_results["model_params_count"] = eval_results["model_params_count"]
            if vcst.GRPO_BASE_REFERENCE_RESULT_KEY in eval_results and grade is None:
                logger.info(f"Base model result: {eval_results[vcst.GRPO_BASE_REFERENCE_RESULT_KEY]}")
        except Exception as e:
            logger.error(f"GRPO absolute evaluation of {repo} failed: {e}", exc_info=True)
            evaluation_results[repo] = as_infra_error(e, f"GRPO absolute evaluation of {repo} failed")
        finally:
            if container is not None:
                try:
                    await asyncio.to_thread(container.remove, force=True)
                    await cleanup_resources(client)
                except Exception as e:
                    logger.info(f"Problem with cleaning up container for {repo}: {e}")
            client.close()

    return require_grpo_absolute_outputs(process_evaluation_results(evaluation_results, is_image=False))


async def run_evaluation_docker_image(
    test_split_url: str,
    original_model_repo: str,
    models: list[str],
    model_type: ImageModelType,
    gpu_ids: list[int],
    eval_seed: int,
    training_mode: ImageTrainingMode = ImageTrainingMode.TEXT_TO_IMAGE,
    trigger_word: str | None = None,
    docker_image: str | None = None,
) -> DockerEvaluationResults:
    toolkit_eval_models = {
        ImageModelType.FLUX2_KLEIN_4B,
        ImageModelType.QWEN_IMAGE_EDIT_2511,
        ImageModelType.HIDREAM_O1,
        ImageModelType.MOSS_IMAGE_BASE,
    }
    if docker_image:
        image = docker_image
    elif model_type in toolkit_eval_models:
        image = docker_cst.VALIDATOR_DOCKER_IMAGE_DIFFUSION_TOOLKIT
    else:
        image = docker_cst.VALIDATOR_DOCKER_IMAGE_DIFFUSION
    raw_data = await download_s3_file(test_split_url)
    test_split_path = unzip_to_temp_path(raw_data)
    dataset_dir = os.path.abspath(test_split_path)
    container_dataset_path = "/workspace/input_data"

    client = docker.from_env()
    mounts = [
        Mount(target=container_dataset_path, source=dataset_dir, type="bind", read_only=True),
        Mount(target="/root/.cache/huggingface/hub", source=CACHE_DIR_HUB, type="bind", read_only=False),
    ]
    environment = {
        "DATASET": container_dataset_path,
        "MODELS": ",".join(models),
        "ORIGINAL_MODEL_REPO": original_model_repo,
        "MODEL_TYPE": model_type.value,
        "IMAGE_TRAINING_MODE": training_mode.value,
        "IMAGE_EVAL_SEED": str(eval_seed),
        **vcst.HF_CONTAINER_ENV_IMAGE,
    }
    if trigger_word:
        environment["TRIGGER_WORD"] = trigger_word
    command = ["/app/start.sh"]

    container = None
    retry_delay = 5.0
    try:
        while True:
            try:
                container = await asyncio.to_thread(
                    client.containers.run,
                    image,
                    command=command,
                    mounts=mounts,
                    environment=environment,
                    runtime="nvidia",
                    device_requests=[
                        docker.types.DeviceRequest(capabilities=[["gpu"]], device_ids=[str(gid) for gid in gpu_ids])
                    ],
                    detach=True,
                )
                log_task = asyncio.create_task(asyncio.to_thread(stream_container_logs, container, None, get_all_context_tags()))
                result = await asyncio.to_thread(container.wait)
                log_task.cancel()
                if result["StatusCode"] != 0:
                    raise Exception(f"Container exited with status {result['StatusCode']}")
                eval_results_dict = await get_evaluation_results(container)
                return process_evaluation_results(eval_results_dict, is_image=True)
            except Exception as e:
                logger.error(f"Failed to retrieve evaluation results: {str(e)}, retrying in {retry_delay}s...")
                if container is not None:
                    try:
                        await asyncio.to_thread(container.remove, force=True)
                        container = None
                    except Exception:
                        pass
                await asyncio.sleep(retry_delay)
    finally:
        try:
            if container is not None:
                await asyncio.to_thread(container.remove, force=True)
            await cleanup_resources(client)
            if os.path.exists(dataset_dir):
                shutil.rmtree(dataset_dir)
        except Exception as e:
            logger.info(f"A problem with cleaning up {e}")
        client.close()

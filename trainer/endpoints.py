import asyncio

from fastapi import APIRouter
from fastapi import Depends
from fastapi import HTTPException
from fastapi.responses import JSONResponse

from core.models.payload_models import ModelPrepJob
from core.models.payload_models import ModelPrepRequest
from core.models.payload_models import ModelPrepResponse
from core.models.payload_models import TrainerCancelRequest
from core.models.payload_models import TrainerJob
from core.models.payload_models import TrainerPrepullRequest
from core.models.payload_models import TrainerPrepullResponse
from core.models.payload_models import TrainerProxyRequest
from core.models.payload_models import TrainerTaskLog
from core.models.task_models import TaskStatus
from core.models.trainer_contract_models import GPUInfo
from trainer import constants as cst
from trainer.auth import verify_orchestrator_ip
from trainer.containers.dataset_cache import download_whitelisted_datasets
from trainer.host import are_gpus_available
from trainer.host import clone_repo
from trainer.host import get_gpu_info
from trainer.image_prepull import get_prepuller
from trainer.job_state import _start_model_prep_unlocked
from trainer.job_state import _start_task_unlocked
from trainer.job_state import _task_lock
from trainer.job_state import complete_model_prep
from trainer.job_state import complete_task
from trainer.job_state import get_model_prep_job
from trainer.job_state import get_recent_tasks
from trainer.job_state import get_task
from trainer.job_state import load_task_history
from trainer.job_state import log_task
from trainer.monitoring.blacklist import blacklisted_gpu_ids
from trainer.monitoring.fault import stop_training
from trainer.path_names import is_plain_path_component
from trainer.runtime import run_model_prep_container
from trainer.runtime import start_training_task
from trainer.telemetry import logger
from validator.infrastructure.service_constants import CANCEL_TRAINING_ENDPOINT
from validator.infrastructure.service_constants import GET_GPU_AVAILABILITY_ENDPOINT
from validator.infrastructure.service_constants import GET_RECENT_TASKS_ENDPOINT
from validator.infrastructure.service_constants import MODEL_PREP_ENDPOINT
from validator.infrastructure.service_constants import MODEL_PREP_STATUS_ENDPOINT
from validator.infrastructure.service_constants import PREPULL_IMAGES_ENDPOINT
from validator.infrastructure.service_constants import PROXY_TRAINING_IMAGE_ENDPOINT
from validator.infrastructure.service_constants import TASK_DETAILS_ENDPOINT


load_task_history()
_active_tasks: dict[tuple[str, str], asyncio.Task] = {}


async def _remove_active_task(task_key: tuple[str, str], bg_task: asyncio.Task) -> None:
    async with _task_lock:
        if _active_tasks.get(task_key) is bg_task:
            _active_tasks.pop(task_key, None)


def cancel_active_training(task_id: str, hotkey: str) -> None:
    bg_task = _active_tasks.get((task_id, hotkey))
    if bg_task and not bg_task.done():
        bg_task.cancel()


def _gpu_rejection_detail(gpu_ids: list[int], in_use_detail: str) -> str:
    withdrawn = sorted(set(gpu_ids) & blacklisted_gpu_ids())
    if withdrawn:
        return f"GPU(s) {withdrawn} are withdrawn after a throttle fault"
    return in_use_detail


async def _run_training_with_clone(req: TrainerProxyRequest) -> None:
    task_id = req.training_data.task_id
    hotkey = req.hotkey
    try:
        local_repo_path = await asyncio.to_thread(
            clone_repo,
            repo_url=req.github_repo,
            parent_dir=cst.TEMP_REPO_PATH,
            commit_hash=req.github_commit_hash,
            github_token=req.github_token,
            task_id=req.training_data.task_id,
            hotkey=req.hotkey,
        )
    except Exception:
        await log_task(task_id, hotkey, "Failed to clone repository")
        await complete_task(task_id, hotkey, success=False)
        logger.exception("Repository clone failed before training start", extra={"task_id": task_id, "hotkey": hotkey})
        return

    logger.info(
        "Repository cloned successfully",
        extra={"task_id": task_id, "hotkey": hotkey, "model": req.training_data.model},
    )

    if req.requested_datasets:
        try:
            downloaded = await asyncio.to_thread(
                download_whitelisted_datasets,
                requested_datasets=req.requested_datasets,
                hotkey=hotkey,
                task_id=task_id,
                gpu_ids=req.gpu_ids,
            )
            req.requested_datasets = downloaded or None
        except Exception as e:
            await log_task(task_id, hotkey, f"Failed to download whitelisted datasets: {str(e)}")
            logger.warning(f"Dataset download failed, continuing without: {e}", extra={"task_id": task_id, "hotkey": hotkey})
            req.requested_datasets = None

    await start_training_task(req, local_repo_path)


async def start_training(req: TrainerProxyRequest) -> JSONResponse:
    # Both name directories on the trainer's volumes.
    if not is_plain_path_component(req.training_data.task_id) or not is_plain_path_component(req.hotkey):
        raise HTTPException(status_code=400, detail="task_id and hotkey must be plain names without path separators.")
    if not req.prebuilt_image:
        raise HTTPException(status_code=400, detail="prebuilt_image is required: the trainer never builds images.")
    task_key = (req.training_data.task_id, req.hotkey)
    bg_task = None
    async with _task_lock:
        existing_bg_task = _active_tasks.get(task_key)
        if existing_bg_task and not existing_bg_task.done():
            raise HTTPException(
                status_code=409,
                detail=f"Task {req.training_data.task_id} for hotkey {req.hotkey} is already running.",
            )
        if not await asyncio.to_thread(are_gpus_available, req.gpu_ids):
            raise HTTPException(
                status_code=409,
                detail=_gpu_rejection_detail(
                    req.gpu_ids,
                    "GPU conflict detected. Requested GPUs are already in use by running training tasks.",
                ),
            )
        try:
            await _start_task_unlocked(req)
        except ValueError as e:
            raise HTTPException(status_code=409, detail=str(e))
        bg_task = asyncio.create_task(_run_training_with_clone(req))
        _active_tasks[task_key] = bg_task

    bg_task.add_done_callback(lambda finished_task: asyncio.create_task(_remove_active_task(task_key, finished_task)))

    return {"message": "Started Training!", "task_id": req.training_data.task_id}


async def model_prep(req: ModelPrepRequest) -> ModelPrepResponse:
    async with _task_lock:
        if not await asyncio.to_thread(are_gpus_available, req.gpu_ids):
            raise HTTPException(
                status_code=409,
                detail=_gpu_rejection_detail(
                    req.gpu_ids,
                    "GPU conflict detected. Requested GPUs are already in use.",
                ),
            )
        await _start_model_prep_unlocked(req.task_id, req.model_id, req.gpu_ids, req.hotkey)
    try:
        result = await asyncio.to_thread(
            run_model_prep_container,
            task_id=req.task_id,
            model_id=req.model_id,
            training_data_url=req.training_data_url,
            task_type=req.task_type,
            augmentation_config=req.augmentation_config,
            gpu_ids=req.gpu_ids,
            reward_functions=req.reward_functions,
        )
        await complete_model_prep(req.task_id, success=True, result=result, hotkey=req.hotkey)
        return result
    except Exception:
        await complete_model_prep(req.task_id, success=False, hotkey=req.hotkey)
        raise


async def get_model_prep_status(task_id: str, hotkey: str | None = None) -> ModelPrepJob:
    job = get_model_prep_job(task_id, hotkey)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Model prep job '{task_id}' not found.")
    return job


async def get_available_gpus() -> list[GPUInfo]:
    gpu_info = await get_gpu_info()
    return gpu_info


def _without_pending_decode(job: TrainerJob) -> TrainerJob:
    """The job as a caller that does not know the `upload_pending` decode state must see it: with no decode result
    yet. Such a caller cannot parse the state, and "no result yet" is what it means to it."""
    if isinstance(job, TrainerTaskLog) and job.quant_decode is not None and job.quant_decode.upload_pending:
        return job.model_copy(update={"quant_decode": None})
    return job


async def get_task_details(task_id: str, hotkey: str, accepts_upload_pending: bool = False) -> TrainerTaskLog:
    """`accepts_upload_pending=true` is sent by callers that understand a decode result in the `upload_pending` state;
    everyone else gets no decode result while the upload is pending."""
    load_task_history()  # serve results written by another process, e.g. trainer/quant_decode/rerun.py
    task = get_task(task_id, hotkey)
    if task is None:
        raise HTTPException(status_code=404, detail=f"Task with ID '{task_id}' and hotkey '{hotkey}' not found.")
    return task if accepts_upload_pending else _without_pending_decode(task)


async def get_recent_tasks_list(hours: int) -> list[TrainerJob]:
    tasks = get_recent_tasks(hours)
    if not tasks:
        raise HTTPException(status_code=404, detail=f"Tasks not found in the last {hours} hours.")
    return [_without_pending_decode(task) for task in tasks]


CANCELLED_BY_VALIDATOR_MARKER = "[CANCELLED_BY_VALIDATOR]"


async def cancel_training(req: TrainerCancelRequest) -> JSONResponse:
    """Stop a running training the validator no longer needs: kill its container and mark it failed, freeing its GPUs.
    ``cancelled`` is False when no such training is running (unknown, or already finished)."""
    load_task_history()
    job = get_task(req.task_id, req.hotkey)
    if not isinstance(job, TrainerTaskLog) or job.status != TaskStatus.TRAINING:
        return JSONResponse(content={"cancelled": False})
    await stop_training(job, f"{CANCELLED_BY_VALIDATOR_MARKER} {req.reason}")
    logger.info(f"Cancelled training {req.task_id} hotkey {req.hotkey}: {req.reason}")
    return JSONResponse(content={"cancelled": True})


async def prepull_images(req: TrainerPrepullRequest) -> TrainerPrepullResponse:
    """Pull prebuilt tournament images in the background (trainer/image_prepull.py). Returns at once."""
    return TrainerPrepullResponse(statuses=get_prepuller().request(req.image_refs))


def factory_router() -> APIRouter:
    router = APIRouter(tags=["Proxy Trainer"])
    router.add_api_route(
        PROXY_TRAINING_IMAGE_ENDPOINT, start_training, methods=["POST"], dependencies=[Depends(verify_orchestrator_ip)]
    )
    router.add_api_route(
        MODEL_PREP_ENDPOINT, model_prep, methods=["POST"], dependencies=[Depends(verify_orchestrator_ip)]
    )
    router.add_api_route(
        GET_GPU_AVAILABILITY_ENDPOINT, get_available_gpus, methods=["GET"], dependencies=[Depends(verify_orchestrator_ip)]
    )
    router.add_api_route(
        GET_RECENT_TASKS_ENDPOINT, get_recent_tasks_list, methods=["GET"], dependencies=[Depends(verify_orchestrator_ip)]
    )
    router.add_api_route(
        CANCEL_TRAINING_ENDPOINT, cancel_training, methods=["POST"], dependencies=[Depends(verify_orchestrator_ip)]
    )
    router.add_api_route(
        PREPULL_IMAGES_ENDPOINT, prepull_images, methods=["POST"], dependencies=[Depends(verify_orchestrator_ip)]
    )
    router.add_api_route(TASK_DETAILS_ENDPOINT, get_task_details, methods=["GET"], dependencies=[Depends(verify_orchestrator_ip)])
    router.add_api_route(
        MODEL_PREP_STATUS_ENDPOINT, get_model_prep_status, methods=["GET"], dependencies=[Depends(verify_orchestrator_ip)]
    )
    return router

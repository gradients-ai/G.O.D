import asyncio
import os
from datetime import datetime

import docker
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware


# Before any project import: modules such as validator/infrastructure/minio_client.py (reached via trainer.endpoints)
# read S3_* and other settings at import time, so a later load would leave them at their defaults. A variable already
# in the environment (e.g. from `uvicorn --env-file`) still wins.
TRAINER_ENV_FILE = ".trainer.env"
load_dotenv(TRAINER_ENV_FILE)

from core.logging import get_logger
from core.models.payload_models import ModelPrepJob
from core.models.payload_models import TrainerTaskLog
from trainer import constants as trainer_cst
from trainer.auth import check_trainer_auth_config
from trainer.cleanup import start_cleanup_loop_in_thread
from trainer.endpoints import factory_router
from trainer.job_checkpoints import mounts_whole_checkpoints_volume
from trainer.job_state import complete_model_prep
from trainer.job_state import complete_task
from trainer.job_state import get_running_jobs
from trainer.job_state import log_task
from trainer.monitoring.monitor import start_in_thread as start_gpu_monitor_in_thread
from trainer.quant_decode import upload_retry


logger = get_logger(__name__)


def _list_running_trainer_containers() -> list:
    client = docker.from_env()
    containers = client.containers.list()
    return [c for c in containers if c.name.startswith("text-trainer-") or c.name.startswith("image-trainer-") or c.name.startswith("model-prep-")]


def _remove_container(container) -> None:
    container.reload()
    if container.status == "running":
        container.kill()
    container.remove(force=True, v=True)


async def cleanup_orphaned_trainer_state():
    running_jobs = get_running_jobs()
    tracked_container_names = {j.container_name for j in running_jobs if j.container_name}

    running_containers = await asyncio.to_thread(_list_running_trainer_containers)
    running_container_names = {c.name for c in running_containers}

    # A container that mounts the whole checkpoints volume can reach every job's directory. Its job is failed below
    # like any other job whose container is gone.
    orphan_containers = [
        c for c in running_containers if c.name not in tracked_container_names or mounts_whole_checkpoints_volume(c)
    ]
    for container in orphan_containers:
        try:
            await asyncio.to_thread(_remove_container, container)
            logger.warning(f"Removed orphaned container {container.name}")
        except Exception as e:
            logger.warning(f"Failed to remove orphaned container {container.name}: {e}")

    active_container_names = running_container_names - {c.name for c in orphan_containers}
    stale_jobs = [j for j in running_jobs if not j.container_name or j.container_name not in active_container_names]

    now = datetime.utcnow().isoformat()
    for job in stale_jobs:
        if isinstance(job, TrainerTaskLog):
            await log_task(
                job.training_data.task_id,
                job.hotkey,
                f"[STARTUP_RECOVERY] Marking stale training task as failure at {now}.",
            )
            await complete_task(job.training_data.task_id, job.hotkey, success=False)
        elif isinstance(job, ModelPrepJob):
            logger.warning(f"[STARTUP_RECOVERY] Marking stale model prep {job.task_id} as failure")
            await complete_model_prep(job.task_id, success=False)


def factory() -> FastAPI:
    logger.debug("Entering factory function")
    app = FastAPI()
    app.include_router(factory_router())
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.on_event("startup")
    async def startup():
        check_trainer_auth_config()
        await cleanup_orphaned_trainer_state()
        try:
            await upload_retry.resume_after_restart(trainer_cst.QUANT_DECODE_WORK_ROOT)
        except Exception:
            logger.exception("Could not resume pending decoded uploads")
        logger.info("Starting async cleanup loop in a background thread")
        start_cleanup_loop_in_thread()
        logger.info("Starting GPU throttle monitor")
        start_gpu_monitor_in_thread()

    return app


app = factory()

if __name__ == "__main__":
    logger.info("Starting trainer")
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("TRAINER_PORT", "8001")))

"""Pre-pull of prebuilt tournament images, so a job's image is on the host before the job arrives.

The validator sends the ready images of an upcoming tournament (POST PREPULL_IMAGES_ENDPOINT) every prebuild cycle. A ref
not seen before, or whose last attempt failed or was skipped for disk, is queued and pulled in the background,
PREPULL_CONCURRENCY at a time; the request returns at once with the state of each ref. A pull is skipped while the
Docker root has less than PREPULL_MIN_FREE_DISK_GB free, and no pull starts while a job is pulling its own image (a
pre-pull already running finishes). State is in memory only: after a restart the next request
queues everything again, and an image already on the host is marked pulled without a pull.

None of this touches job state or the task lock, and a job never waits for a pre-pull. A job whose image is still being
pre-pulled pulls it itself as usual; Docker shares the layers between the two pulls.
"""

import asyncio
import shutil
from typing import Awaitable
from typing import Callable

import docker
from docker.errors import ImageNotFound

from core.models.payload_models import TrainerPrepullStatus
from trainer import constants as cst
from trainer.runtime import pull_prebuilt_image
from trainer.runtime import wait_for_no_job_pulls
from trainer.telemetry import logger


_RETRIED = {TrainerPrepullStatus.FAILED, TrainerPrepullStatus.SKIPPED_DISK}


def docker_root_dir() -> str:
    if cst.PREPULL_DOCKER_ROOT:
        return cst.PREPULL_DOCKER_ROOT
    client = docker.from_env()
    try:
        return client.info()["DockerRootDir"]
    finally:
        client.close()


def docker_root_free_bytes() -> int:
    return shutil.disk_usage(docker_root_dir()).free


def image_present(image_ref: str) -> bool:
    client = docker.from_env()
    try:
        client.images.get(image_ref)
    except ImageNotFound:
        return False
    finally:
        client.close()
    return True


def _pull(image_ref: str) -> str | None:
    """Pull one image; returns the error, or None once it is on the host."""
    _, error = pull_prebuilt_image(image_ref, {"prepull": "true"})
    return error


class ImagePrepuller:
    def __init__(
        self,
        pull: Callable[[str], str | None] = _pull,
        free_bytes: Callable[[], int] = docker_root_free_bytes,
        present: Callable[[str], bool] = image_present,
        concurrency: int = cst.PREPULL_CONCURRENCY,
        min_free_bytes: int | None = None,
        wait_for_job_pulls: Callable[[], Awaitable[None]] = wait_for_no_job_pulls,
    ):
        self._pull = pull
        self._free_bytes = free_bytes
        self._present = present
        self._wait_for_job_pulls = wait_for_job_pulls
        self._semaphore = asyncio.Semaphore(concurrency)
        self._min_free_bytes = cst.PREPULL_MIN_FREE_DISK_GB * 1000**3 if min_free_bytes is None else min_free_bytes
        self.statuses: dict[str, TrainerPrepullStatus] = {}
        self._tasks: set[asyncio.Task] = set()  # held so the event loop does not drop a running pull

    def request(self, image_refs: list[str]) -> dict[str, TrainerPrepullStatus]:
        """Queue every ref not seen before, or whose last attempt failed or was skipped. Returns at once, with each
        ref's status as it was before this request (so a failed or disk-skipped ref is reported as such, then retried)."""
        before = {ref: self.statuses.get(ref, TrainerPrepullStatus.QUEUED) for ref in image_refs}
        for ref in image_refs:
            if ref in self.statuses and self.statuses[ref] not in _RETRIED:
                continue
            self.statuses[ref] = TrainerPrepullStatus.QUEUED
            task = asyncio.get_running_loop().create_task(self._run(ref))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)
        return before

    async def _run(self, ref: str) -> None:
        async with self._semaphore:
            self.statuses[ref] = TrainerPrepullStatus.PULLING
            self.statuses[ref] = await self._attempt(ref)

    async def _attempt(self, ref: str) -> TrainerPrepullStatus:
        try:
            if await asyncio.to_thread(self._present, ref):
                return TrainerPrepullStatus.PULLED
            free = await asyncio.to_thread(self._free_bytes)
            if free < self._min_free_bytes:
                logger.warning(
                    f"Pre-pull of {ref} skipped: {free / 1000**3:.0f} GB free on the Docker root, "
                    f"below {self._min_free_bytes / 1000**3:.0f} GB"
                )
                return TrainerPrepullStatus.SKIPPED_DISK
            await self._wait_for_job_pulls()  # nothing between this and the pull's start yields to a job
            error = await asyncio.to_thread(self._pull, ref)
        except Exception as e:
            logger.error(f"Pre-pull of {ref} failed: {e}")
            return TrainerPrepullStatus.FAILED
        if error:
            logger.warning(f"Pre-pull of {ref} failed: {error}")
            return TrainerPrepullStatus.FAILED
        logger.info(f"Pre-pulled {ref}")
        return TrainerPrepullStatus.PULLED


_prepuller: ImagePrepuller | None = None


def get_prepuller() -> ImagePrepuller:
    global _prepuller
    if _prepuller is None:
        _prepuller = ImagePrepuller()
    return _prepuller

"""Each side tournament job's own directory for its answers file.

A job whose request carries an answers url (TrainRequestText.answers_url) gets `<job_answers volume>/<task_id>/<hotkey>`,
mounted read-write in its downloader, which writes the file, and read-only in its training container, both at
JOB_ANSWERS_DIR. No other container mounts it, so a job sees its own answers file and no other. The shared cache is not
used: every job mounts all of it.

The directory is checked like the job's checkpoints directory (job_checkpoints.py): plain path components, no symlinks.
"""

from pathlib import Path

import docker
import docker.errors

import trainer.constants as cst
from trainer.job_checkpoints import JobCheckpointsError
from trainer.job_checkpoints import _refuse_unless_plain_dir_or_absent
from trainer.job_checkpoints import job_checkpoints_subdir


def _answers_volume_mountpoint(client: docker.DockerClient) -> Path:
    try:
        volume = client.volumes.get(cst.JOB_ANSWERS_VOLUME_NAME)
    except docker.errors.NotFound:
        volume = client.volumes.create(name=cst.JOB_ANSWERS_VOLUME_NAME)
    mountpoint = Path(volume.attrs["Mountpoint"])
    if not mountpoint.is_absolute():
        raise JobCheckpointsError("the job answers volume has no absolute host path")
    return mountpoint


def job_answers_host_dir(client: docker.DockerClient, task_id: str, hotkey: str) -> Path:
    """Host path of the job's answers directory, creating the volume on first use. The directory may not exist yet."""
    job_dir = _answers_volume_mountpoint(client) / job_checkpoints_subdir(task_id, hotkey)
    _refuse_unless_plain_dir_or_absent(job_dir.parent, "the task's answers directory")
    _refuse_unless_plain_dir_or_absent(job_dir, "the job's answers directory")
    return job_dir


def job_answers_volume(client: docker.DockerClient, task_id: str, hotkey: str, mode: str) -> dict[str, dict[str, str]]:
    """docker-py `volumes` entry mounting only this job's answers directory at JOB_ANSWERS_DIR ("rw" or "ro")."""
    if mode not in ("rw", "ro"):
        raise ValueError(f"mode must be rw or ro, not {mode!r}")
    return {str(job_answers_host_dir(client, task_id, hotkey)): {"bind": cst.JOB_ANSWERS_DIR, "mode": mode}}

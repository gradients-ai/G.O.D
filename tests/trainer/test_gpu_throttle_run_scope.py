"""A GPU throttle failure applies only to the run it aborted, not to later runs of the same task and hotkey."""

from pathlib import Path

import pytest

from core.models.dataset_models import FileFormat
from core.models.dataset_models import InstructTextDatasetType
from core.models.payload_models import TrainerProxyRequest
from core.models.payload_models import TrainRequestText
from core.models.task_models import TaskStatus
from trainer import job_state
from trainer.monitoring import fault
from trainer.monitoring.throttle import logs_mark_gpu_throttle_failure


TASK_ID = "task-1"
HOTKEY = "hk"


def _request() -> TrainerProxyRequest:
    return TrainerProxyRequest(
        training_data=TrainRequestText(
            model="org/model",
            task_id=TASK_ID,
            hours_to_complete=1.0,
            dataset="s3://bucket/train.json",
            file_format=FileFormat.S3,
            dataset_type=InstructTextDatasetType(),
        ),
        github_repo="https://github.com/org/repo",
        gpu_ids=[0],
        hotkey=HOTKEY,
        prebuilt_image="registry.example:5000/god/trainers@sha256:abc",
    )


@pytest.fixture(autouse=True)
def isolated_job_state(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setattr(job_state, "TASK_HISTORY_FILE", tmp_path / "task_history.json")
    monkeypatch.setattr(job_state, "task_history", [])
    monkeypatch.setattr(job_state, "_gpu_throttle_failures", set())
    monkeypatch.setattr(fault, "_cancel_active_training", lambda task_id, hotkey: None)


@pytest.mark.asyncio
async def test_aborted_run_stays_failed_with_the_marker():
    await job_state.start_task(_request())
    await fault.abort_trainings_on_gpu(0, "test")

    # The aborted run's own cleanup must not turn it into a success.
    assert job_state.is_gpu_throttle_failure(TASK_ID, HOTKEY)
    await job_state.complete_task(TASK_ID, HOTKEY, success=True)

    task = job_state.get_task(TASK_ID, HOTKEY)
    assert task.status == TaskStatus.FAILURE
    assert logs_mark_gpu_throttle_failure(task.logs)


@pytest.mark.asyncio
async def test_rerun_after_throttle_abort_can_succeed():
    await job_state.start_task(_request())
    await fault.abort_trainings_on_gpu(0, "test")

    await job_state.start_task(_request())
    assert job_state.is_gpu_throttle_failure(TASK_ID, HOTKEY) is False
    await job_state.complete_task(TASK_ID, HOTKEY, success=True)

    task = job_state.get_task(TASK_ID, HOTKEY)
    assert task.status == TaskStatus.SUCCESS
    assert not logs_mark_gpu_throttle_failure(task.logs)

"""The validator's cancel stops a running training (container killed, marked failed) and leaves anything else alone."""

from pathlib import Path

import pytest

from core.models.dataset_models import FileFormat
from core.models.dataset_models import InstructTextDatasetType
from core.models.payload_models import TrainerCancelRequest
from core.models.payload_models import TrainerProxyRequest
from core.models.payload_models import TrainRequestText
from core.models.task_models import TaskStatus
from trainer import endpoints
from trainer import job_state
from trainer.monitoring import fault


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
    cancelled: list[tuple[str, str]] = []
    killed: list[str] = []
    monkeypatch.setattr(fault, "_cancel_active_training", lambda task_id, hotkey: cancelled.append((task_id, hotkey)))
    monkeypatch.setattr(fault, "_kill_container", killed.append)
    return cancelled, killed


def _cancel() -> TrainerCancelRequest:
    return TrainerCancelRequest(task_id=TASK_ID, hotkey=HOTKEY, reason="the challenger can no longer be crowned")


@pytest.mark.asyncio
async def test_a_running_training_is_stopped_and_marked_failed(isolated_job_state):
    cancelled, killed = isolated_job_state
    await job_state.start_task(_request())
    await job_state.update_container_name(TASK_ID, HOTKEY, "trainer-task-1")

    response = await endpoints.cancel_training(_cancel())

    assert response.body == b'{"cancelled":true}'
    task = job_state.get_task(TASK_ID, HOTKEY)
    assert task.status == TaskStatus.FAILURE
    assert any(endpoints.CANCELLED_BY_VALIDATOR_MARKER in line for line in task.logs)
    assert killed == ["trainer-task-1"] and cancelled == [(TASK_ID, HOTKEY)]


@pytest.mark.asyncio
async def test_an_unknown_or_finished_training_is_left_alone(isolated_job_state):
    cancelled, killed = isolated_job_state
    assert (await endpoints.cancel_training(_cancel())).body == b'{"cancelled":false}'

    await job_state.start_task(_request())
    await job_state.complete_task(TASK_ID, HOTKEY, success=True)
    assert (await endpoints.cancel_training(_cancel())).body == b'{"cancelled":false}'
    assert job_state.get_task(TASK_ID, HOTKEY).status == TaskStatus.SUCCESS
    assert killed == [] and cancelled == []

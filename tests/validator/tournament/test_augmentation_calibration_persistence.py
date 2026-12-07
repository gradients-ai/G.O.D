"""A prep result's calibrated damage scale is stored on the task's version 2 augmentation config."""

import uuid
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from core.models.model_prep_models import AUGMENTATION_VERSION_MIXED
from core.models.model_prep_models import AugmentationCalibration
from core.models.model_prep_models import AugmentationConfig
from core.models.model_prep_models import AugmentationOp
from core.models.model_prep_models import AugmentationOpType
from core.models.model_prep_models import AugmentationScope
from core.models.model_prep_models import AugmentationType
from core.models.payload_models import ModelPrepJob
from core.models.payload_models import ModelPrepResponse
from core.models.task_models import TaskStatus
from validator.tasks.models import InstructTextRawTask
from validator.tournament import orchestrator


CONFIG = SimpleNamespace(psql_db=None)
CALIBRATION = AugmentationCalibration(
    damage_scale=1.37, base_loss=1.8, augmented_loss=2.6, target_loss=2.7, in_band=True, steps=4
)
MIXED = AugmentationConfig(
    version=AUGMENTATION_VERSION_MIXED,
    seed=5,
    ops=[AugmentationOp(op_type=AugmentationOpType.NOISE, intensity=0.1)],
    target_loss_ratio=1.5,
    min_loss_increase=0.3,
)
SINGLE = AugmentationConfig(
    aug_type=AugmentationType.GAUSSIAN_NOISE, scope=AugmentationScope.ALL_LAYERS, seed=5, intensity=0.1
)


def _task(config: AugmentationConfig | None) -> InstructTextRawTask:
    """A task as read from the database: the stored config arrives as JSON."""
    return InstructTextRawTask(
        is_organic=False,
        task_id=uuid.uuid4(),
        model_id="org/base-model",
        ds="org/instruct-dataset",
        account_id=uuid.uuid4(),
        hours_to_complete=3.0,
        created_at=datetime(2026, 12, 1),
        status=TaskStatus.AWAITING_MODEL_PREP,
        training_data="s3://bucket/train.json",
        test_data="s3://bucket/test.json",
        field_instruction="instruction",
        field_output="output",
        augmentation_config=config.model_dump_json() if config else None,
    )


def _changed_fields(before: InstructTextRawTask, after: InstructTextRawTask) -> dict:
    """The fields update_task writes: those whose set values differ from the stored task."""
    stored = before.model_dump()
    return {field: value for field, value in after.dict(exclude_unset=True).items() if stored.get(field) != value}


def test_calibrated_scale_is_stored_on_a_version_2_config():
    task = _task(MIXED)
    stored = task.model_copy(deep=True)

    orchestrator._apply_model_prep_result(
        task, ModelPrepResponse(augmented_model_id="org/augmented-1", augmentation_calibration=CALIBRATION)
    )

    assert task.augmented_model_id == "org/augmented-1"
    assert task.augmentation_config.damage_scale == CALIBRATION.damage_scale
    changed = _changed_fields(stored, task)
    assert changed["augmentation_config"]["damage_scale"] == CALIBRATION.damage_scale
    assert AugmentationConfig.model_validate(changed["augmentation_config"]) == MIXED.model_copy(
        update={"damage_scale": CALIBRATION.damage_scale}
    )


@pytest.mark.parametrize(
    "config, calibration",
    [(MIXED, None), (SINGLE, CALIBRATION), (None, CALIBRATION)],
    ids=["response-without-calibration", "version-1-config", "no-config"],
)
def test_other_results_leave_the_config_as_it_was(config, calibration):
    task = _task(config)
    stored = task.model_copy(deep=True)

    orchestrator._apply_model_prep_result(
        task, ModelPrepResponse(augmented_model_id="org/augmented-1", augmentation_calibration=calibration)
    )

    assert task.augmentation_config == stored.augmentation_config
    assert "augmentation_config" not in _changed_fields(stored, task)


def test_older_trainer_response_parses_without_calibration():
    response = ModelPrepResponse.model_validate({"augmented_model_id": "org/augmented-1", "baseline_stats": None})

    assert response.augmentation_calibration is None


class _StatusClient:
    """httpx.AsyncClient stand-in answering the prep status request with one job."""

    def __init__(self, job: ModelPrepJob):
        self.job = job

    def __call__(self, *args, **kwargs):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def get(self, url):
        return SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: self.job.model_dump(mode="json"))


async def test_recovered_prep_result_stores_the_calibrated_scale(monkeypatch):
    task = _task(MIXED)
    job = ModelPrepJob(
        task_id=str(task.task_id),
        model_id=task.model_id,
        gpu_ids=[0],
        status=TaskStatus.SUCCESS,
        result=ModelPrepResponse(augmented_model_id="org/augmented-1", augmentation_calibration=CALIBRATION),
    )
    update_task = AsyncMock()
    trainers = [SimpleNamespace(trainer_ip="10.0.0.1")]
    monkeypatch.setattr(orchestrator.tournament_sql, "get_trainers", AsyncMock(return_value=trainers))
    monkeypatch.setattr(orchestrator.httpx, "AsyncClient", _StatusClient(job))
    monkeypatch.setattr(orchestrator, "_finish_prep_cost_run", AsyncMock())
    monkeypatch.setattr(orchestrator.task_sql, "update_task", update_task)

    assert await orchestrator._recover_model_prep_from_trainer(task, CONFIG) is True

    saved = update_task.await_args.args[0]
    assert saved.status == TaskStatus.LOOKING_FOR_NODES
    assert saved.augmented_model_id == "org/augmented-1"
    assert saved.augmentation_config.damage_scale == CALIBRATION.damage_scale

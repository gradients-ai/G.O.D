"""The Affine GRPO task always starts from the unmodified base model, even when augmentation would be drawn."""

from unittest.mock import AsyncMock
from unittest.mock import MagicMock
from uuid import uuid4

import validator.tasks.synthetics.constants as synth_cst
from core.models.model_prep_models import AugmentationConfig
from core.models.model_prep_models import AugmentationScope
from core.models.model_prep_models import AugmentationType
from tests.validator.tasks.test_create_affine_grpo_task import _response
from validator.tasks.synthetics import scheduler


async def test_affine_grpo_task_is_never_augmented(monkeypatch):
    async def assign_task_id(task, _db):
        task.task_id = uuid4()
        return task

    def always_augment(*_args, **_kwargs):
        return AugmentationConfig(
            aug_type=AugmentationType.GAUSSIAN_NOISE, scope=AugmentationScope.ALL_LAYERS, seed=1, intensity=0.1
        )

    add_task = AsyncMock(side_effect=assign_task_id)
    monkeypatch.setattr(synth_cst, "AFFINE_GRPO_PINNED_BUILD_ID", None)
    monkeypatch.setattr(scheduler, "call_content_service", AsyncMock(return_value=_response()))
    monkeypatch.setattr(scheduler, "add_task", add_task)
    monkeypatch.setattr(scheduler, "get_model_num_params", MagicMock(return_value=9_000_000_000))
    monkeypatch.setattr(scheduler, "record_affine_grpo_task_build", AsyncMock())
    monkeypatch.setattr(scheduler, "delete_task", AsyncMock())
    monkeypatch.setattr(scheduler, "count_affine_grpo_build_prep_failures", AsyncMock(return_value=0))
    monkeypatch.setattr(scheduler, "send_to_discord", AsyncMock())
    monkeypatch.setattr(scheduler, "_AFFINE_GRPO_HOLD_LAST_ALERTED", {})
    monkeypatch.setattr(scheduler, "maybe_get_augmentation_config", always_augment)
    monkeypatch.setattr(scheduler, "maybe_get_yarn_factor", lambda *_a, **_k: 4.0)

    await scheduler.create_affine_grpo_task(MagicMock())

    task = add_task.call_args[0][0]
    assert task.augmentation_config is None
    assert task.yarn_factor is None

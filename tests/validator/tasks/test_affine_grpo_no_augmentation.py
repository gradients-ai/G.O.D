"""The Affine GRPO task always starts from the unmodified base model."""

from types import SimpleNamespace

import pytest

from core.models.model_prep_models import AugmentationConfig
from core.models.model_prep_models import AugmentationScope
from core.models.model_prep_models import AugmentationType
from validator.tasks.synthetics import scheduler


async def _models():
    yield "Qwen/Qwen2.5-1.5B-Instruct"


@pytest.mark.asyncio
async def test_affine_grpo_task_is_never_augmented(monkeypatch):
    async def content_service(*_args, **_kwargs):
        return {"s3_url": "https://example.invalid/affine.json", "num_entries": 1000}

    async def no_reward_function(*_args, **_kwargs):
        return None

    async def passthrough(task, _db):
        return task

    def always_augment(_task_type):
        return AugmentationConfig(
            aug_type=AugmentationType.GAUSSIAN_NOISE, scope=AugmentationScope.ALL_LAYERS, seed=1, intensity=0.1
        )

    monkeypatch.setattr(scheduler, "call_content_service", content_service)
    monkeypatch.setattr(scheduler.grpo_sql, "get_reward_function_by_id", no_reward_function)
    monkeypatch.setattr(scheduler, "add_task", passthrough)
    monkeypatch.setattr(scheduler, "_get_training_hours_from_num_rows", lambda *_a, **_k: 1)
    monkeypatch.setattr(scheduler, "maybe_get_yarn_factor", lambda: None)
    monkeypatch.setattr(scheduler, "get_model_num_params", lambda _model_id: 1_500_000_000)
    monkeypatch.setattr(scheduler, "maybe_get_augmentation_config", always_augment)

    config = SimpleNamespace(keypair=None, psql_db=None)
    task = await scheduler.create_synthetic_affine_grpo_task.__wrapped__(config, _models())

    assert task is not None
    assert task.augmentation_config is None

"""Tournament GPU sizing: the Affine GRPO task's fixed 2xH100, and the size rule every other task keeps."""

import pytest

from core.models.task_models import TaskType
from validator.tournament import constants as t_cst
from validator.tournament import gpu_requirements
from validator.tournament.models import GpuRequirement


NINE_B = 9_000_000_000


def _boom(*args, **kwargs):
    raise AssertionError("get_model_num_params must not be called for the Affine GRPO task")


def test_affine_grpo_task_is_pinned_to_2xh100_without_param_fetch(monkeypatch):
    monkeypatch.setattr(gpu_requirements, "get_model_num_params", _boom)
    req = gpu_requirements.get_tournament_gpu_requirement(
        TaskType.GRPOTASK, model_params_count=0, model_id=t_cst.AFFINE_GRPO_MODEL_ID
    )
    assert req == GpuRequirement.H100_2X


def test_affine_grpo_task_is_pinned_whatever_its_recorded_size():
    req = gpu_requirements.get_tournament_gpu_requirement(
        TaskType.GRPOTASK, model_params_count=NINE_B, model_id=t_cst.AFFINE_GRPO_MODEL_ID
    )
    assert req == GpuRequirement.H100_2X


def test_another_9b_grpo_task_keeps_the_doubled_size_rule():
    # 9B doubled for GRPO is 18B, over the 12B threshold for two GPUs.
    req = gpu_requirements.get_tournament_gpu_requirement(TaskType.GRPOTASK, model_params_count=NINE_B, model_id="org/other-9b")
    assert req == GpuRequirement.H100_4X


@pytest.mark.parametrize(
    ("task_type", "expected"),
    [
        (TaskType.INSTRUCTTEXTTASK, GpuRequirement.H100_2X),
        (TaskType.CHATTASK, GpuRequirement.H100_2X),
        (TaskType.DPOTASK, GpuRequirement.H100_4X),
    ],
)
def test_other_task_types_on_the_affine_model_keep_the_size_rule(task_type, expected):
    req = gpu_requirements.get_tournament_gpu_requirement(
        task_type, model_params_count=NINE_B, model_id=t_cst.AFFINE_GRPO_MODEL_ID
    )
    assert req == expected

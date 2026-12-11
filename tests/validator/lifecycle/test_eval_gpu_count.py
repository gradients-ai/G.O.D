"""GPUs an evaluation deployment gets: a GRPO task scored per model always gets GRPO_EVAL_GPU_COUNT (one engine per
GPU); every other task keeps the size rule."""

from datetime import datetime
from uuid import uuid4

import pytest

import validator.evaluation.constants as vcst
from core.models.reward_models import RewardFunction
from core.models.task_models import TaskType
from validator.lifecycle.tasks import compute_required_gpus
from validator.scoring.organic import organic_eval_gpu_count
from validator.tasks.models import GrpoRawTask
from validator.tasks.models import InstructTextRawTask


MIMO_9B_PARAMS = 9_400_000_000


def _grpo(field_rollouts: str | None, params: int = MIMO_9B_PARAMS) -> GrpoRawTask:
    return GrpoRawTask(
        is_organic=False,
        task_id=uuid4(),
        status="evaluating",
        model_id="gradients-io-tournaments/affine-challenge-starting-point",
        ds="org/math",
        account_id=uuid4(),
        hours_to_complete=4,
        created_at=datetime.now(),
        model_params_count=params,
        field_prompt="prompt",
        field_rollouts=field_rollouts,
        reward_functions=[RewardFunction(reward_func="def f(completions, **kwargs):\n    return [1.0]\n", reward_weight=1.0)],
    )


@pytest.mark.parametrize("gpu_count", [compute_required_gpus, organic_eval_gpu_count])
def test_an_absolutely_scored_grpo_task_gets_two_gpus(gpu_count):
    assert vcst.GRPO_EVAL_GPU_COUNT == 2
    # 9.4B x 3 is under the 2-GPU threshold: the size rule alone would give one.
    assert gpu_count(_grpo(field_rollouts="rollouts")) == 2
    assert gpu_count(_grpo(field_rollouts="rollouts", params=1_000_000)) == 2


@pytest.mark.parametrize("gpu_count", [compute_required_gpus, organic_eval_gpu_count])
def test_other_grpo_and_text_tasks_keep_the_size_rule(gpu_count):
    assert gpu_count(_grpo(field_rollouts=None)) == 1
    text = InstructTextRawTask.model_construct(
        task_type=TaskType.INSTRUCTTEXTTASK, model_id="org/small", model_params_count=MIMO_9B_PARAMS
    )
    assert gpu_count(text) == 1

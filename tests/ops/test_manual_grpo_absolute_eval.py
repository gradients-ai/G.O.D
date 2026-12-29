"""ops/tools/evaluation/manual_grpo_absolute_eval builds the dataset type exactly as the validator does.

Same loader (get_task, whose reward functions come back in get_reward_functions' order) and same builder
(evaluation_dataset_type), so the tool's eval-set fingerprint and results match production's.
"""

import uuid
from unittest.mock import AsyncMock
from unittest.mock import MagicMock

import pytest

import validator.evaluation.constants as vcst
import validator.scoring.constants as scoring_cst
import validator.scoring.tasks as scoring_tasks
from core.models.dataset_models import FileFormat
from core.models.reward_models import RewardFunction
from core.models.task_models import TaskStatus
from ops.tools.evaluation import manual_grpo_absolute_eval as tool
from validator.scoring.tasks import _get_dataset_type
from validator.tasks.datasets.constants import STANDARD_GRPO_EXTRA_COLUMN
from validator.tasks.models import GrpoRawTask


def _task() -> GrpoRawTask:
    return GrpoRawTask(
        task_id=uuid.uuid4(),
        model_id="org/model",
        ds="affine-grpo:r000200:b95:build17",
        field_prompt="prompt",
        extra_column="extra_data",
        field_rollouts="rollouts",
        field_sft="sft",
        system_prompt="Solve the math problem.",
        reward_functions=[
            RewardFunction(reward_func="def b(completions, **kwargs):\n    return [1.0]", reward_weight=0.25, func_hash="b" * 64),
            RewardFunction(reward_func="def a(completions, **kwargs):\n    return [0.0]", reward_weight=0.75, func_hash="a" * 64),
        ],
        status=TaskStatus.LOOKING_FOR_NODES,
        is_organic=False,
        account_id=uuid.uuid4(),
        hours_to_complete=2.5,
        created_at=scoring_cst.AFFINE_TASK_IFEVAL_AND_PRIZE_EFFECTIVE_FROM,  # inside the Affine IFEval window
        file_format=FileFormat.S3,
        test_data="https://bucket.example/test.json",
    )


@pytest.fixture
def affine(monkeypatch):
    is_affine = AsyncMock(return_value=False)
    monkeypatch.setattr(scoring_tasks, "is_affine_task", is_affine)
    return is_affine


async def test_the_dataset_type_is_the_validators(affine):
    task = _task()
    dataset_type = await tool.task_dataset_type(task, MagicMock())
    assert dataset_type == _get_dataset_type(task)
    assert dataset_type.system_prompt == "Solve the math problem."
    assert (dataset_type.field_rollouts, dataset_type.field_sft) == ("rollouts", "sft")
    assert dataset_type.extra_column == STANDARD_GRPO_EXTRA_COLUMN
    # The functions keep the order the loader returned them in; the tool never re-sorts.
    assert [f.func_hash for f in dataset_type.reward_functions] == [f.func_hash for f in task.reward_functions]


async def test_an_affine_tasks_dataset_type_carries_the_ifeval_weight(affine):
    affine.return_value = True
    dataset_type = await tool.task_dataset_type(_task(), MagicMock())
    assert dataset_type.ifeval_weight == vcst.IFEVAL_WEIGHT


async def test_a_system_prompt_override_replaces_only_the_system_prompt(affine):
    task = _task()
    dataset_type = await tool.task_dataset_type(task, MagicMock(), "Another instruction.")
    assert dataset_type.system_prompt == "Another instruction."
    assert dataset_type.model_dump(exclude={"system_prompt"}) == _get_dataset_type(task).model_dump(exclude={"system_prompt"})


async def test_load_task_uses_the_validators_loader(monkeypatch, affine):
    task = _task()
    psql_db = MagicMock()
    psql_db.connect = AsyncMock()
    psql_db.close = AsyncMock()
    get_task = AsyncMock(return_value=task)
    monkeypatch.setenv("DATABASE_URL", "postgresql://user@localhost/db")
    monkeypatch.setattr(tool, "PSQLDB", MagicMock(return_value=psql_db))
    monkeypatch.setattr(tool, "get_task", get_task)

    model_id, test_data, dataset_type = await tool.load_task(task.task_id, None)

    assert get_task.await_args.args == (task.task_id, psql_db)
    psql_db.close.assert_awaited_once()
    assert affine.await_args.args == (task.task_id, psql_db)
    assert (model_id, test_data) == ("org/model", "https://bucket.example/test.json")
    assert dataset_type == _get_dataset_type(task)

"""grpo_tasks persistence of the rollout, SFT and system prompt columns (mocked DB).

Every GRPO loader must select extra_column and the three new columns: a loader that drops extra_column hands reward
functions no gold answers, and one that drops the rollout columns hides them from the miner's dataset type.
"""

import inspect
import re
import uuid
from datetime import datetime
from pathlib import Path
from unittest.mock import AsyncMock
from unittest.mock import MagicMock

import validator.db.constants as cst
from core.models.dataset_models import FileFormat
from core.models.dataset_models import GrpoDatasetType
from core.models.reward_models import RewardFunction
from core.models.task_models import TaskStatus
from core.models.task_models import TaskType
from validator.db.sql import tasks as task_sql
from validator.scoring.tasks import _get_dataset_type
from validator.tasks.models import GrpoRawTask
from validator.tasks.models import GrpoTask


MIGRATION = Path(__file__).parents[3] / "validator/db/migrations/20261130120000_grpo_rollout_columns.sql"
NEW_COLUMNS = (cst.FIELD_ROLLOUTS, cst.FIELD_SFT, cst.SYSTEM_PROMPT)
GRPO_COLUMNS = (cst.FIELD_EXTRA_COLUMN, *NEW_COLUMNS)


def _task(**overrides) -> GrpoRawTask:
    fields = dict(
        model_id="org/model",
        ds="affine-grpo:r000200:b95",
        field_prompt="prompt",
        reward_functions=[RewardFunction(reward_func="def f(completions, **kwargs):\n    return [0.0]", reward_weight=1.0)],
        status=TaskStatus.PENDING,
        is_organic=False,
        created_at=datetime(2026, 11, 30),
        termination_at=datetime(2026, 11, 30, 3),
        hours_to_complete=2.5,
        account_id=uuid.uuid4(),
        file_format=FileFormat.S3,
        extra_column="extra",
        field_rollouts="rollouts",
        field_sft="sft",
        system_prompt="Solve the math problem.",
    )
    fields.update(overrides)
    return GrpoRawTask(**fields)


async def test_insert_writes_the_rollout_columns():
    conn = MagicMock()
    conn.execute = AsyncMock()
    conn.fetchval = AsyncMock(return_value=uuid.uuid4())
    task_id = uuid.uuid4()

    await task_sql._insert_grpo_task(conn, _task(), {cst.TASK_ID: task_id})

    query, *values = conn.execute.await_args_list[0].args
    assert f"INSERT INTO {cst.GRPO_TASKS_TABLE}" in query
    for column in (cst.FIELD_PROMPT, cst.FILE_FORMAT, *GRPO_COLUMNS):
        assert column in query
    assert values == [task_id, "prompt", FileFormat.S3, "extra", "rollouts", "sft", "Solve the math problem."]


async def test_insert_of_a_task_without_rollouts_stores_nulls():
    conn = MagicMock()
    conn.execute = AsyncMock()
    conn.fetchval = AsyncMock(return_value=uuid.uuid4())

    await task_sql._insert_grpo_task(
        conn, _task(extra_column=None, field_rollouts=None, field_sft=None, system_prompt=None), {cst.TASK_ID: uuid.uuid4()}
    )

    _, *values = conn.execute.await_args_list[0].args
    assert values[3:] == [None, None, None, None]


def test_batch_loader_selects_extra_and_rollout_columns():
    query = task_sql._get_specific_query_for_task_type(TaskType.GRPOTASK.value)
    for column in GRPO_COLUMNS:
        assert f"gt.{column}" in query


def test_every_grpo_select_carries_extra_and_rollout_columns():
    source = inspect.getsource(task_sql)
    selects = re.findall(r"SELECT[^;]*?FROM \{cst\.GRPO_TASKS_TABLE\}", source)
    joins = re.findall(r"SELECT(?:(?!SELECT).)*?LEFT JOIN \{cst\.GRPO_TASKS_TABLE\}", source, flags=re.DOTALL)
    statements = [s for s in selects if "field_prompt" in s] + joins
    assert len(statements) == 5  # three single-task loaders, the batch loader and the per-account loader
    for statement in statements:
        for column in GRPO_COLUMNS:
            assert column in statement, statement


def test_migration_adds_the_columns_named_in_constants():
    up, down = MIGRATION.read_text().split("-- migrate:down")
    for column in NEW_COLUMNS:
        assert f"ADD COLUMN {column} TEXT" in up
        assert f"DROP COLUMN {column}" in down


def test_loaded_row_maps_onto_the_task_fields():
    row = {
        cst.TASK_ID: uuid.uuid4(),
        **{k: v for k, v in _task().model_dump().items() if k not in {"reward_functions", "task_id"}},
    }
    task = GrpoTask(**row, reward_functions=[])
    assert (task.field_rollouts, task.field_sft, task.system_prompt) == ("rollouts", "sft", "Solve the math problem.")


def test_dataset_type_passes_the_new_fields_through():
    task = GrpoTask(**_task().model_dump())
    dataset_type = _get_dataset_type(task)
    assert isinstance(dataset_type, GrpoDatasetType)
    assert dataset_type.extra_column == "extra"
    assert dataset_type.field_rollouts == "rollouts"
    assert dataset_type.field_sft == "sft"
    assert dataset_type.system_prompt == "Solve the math problem."


def test_dataset_type_of_a_task_without_rollouts_is_unchanged():
    task = GrpoTask(**_task(extra_column=None, field_rollouts=None, field_sft=None, system_prompt=None).model_dump())
    dataset_type = _get_dataset_type(task)
    assert dataset_type.model_dump(exclude={"reward_functions"}) == {
        "field_prompt": "prompt",
        "extra_column": None,
        "field_rollouts": None,
        "field_sft": None,
        "system_prompt": None,
    }

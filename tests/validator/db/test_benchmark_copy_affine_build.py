"""copy_task_for_benchmark carries an Affine GRPO task's build record to the copy, so the copy's prep can fetch the build
again by its id; a task without one is copied without one."""

from datetime import datetime
from datetime import timezone
from unittest.mock import AsyncMock
from uuid import uuid4

from core.models.dataset_models import FileFormat
from core.models.reward_models import RewardFunction
from core.models.task_models import TaskStatus
from validator.db.sql import tasks as tasks_sql
from validator.tasks.models import AffineGrpoTaskBuild
from validator.tasks.models import GrpoRawTask


def _task() -> GrpoRawTask:
    return GrpoRawTask(
        task_id=uuid4(), model_id="org/model", ds="affine-grpo:r1:b9:build17", field_prompt="prompt",
        field_rollouts="rollouts",
        reward_functions=[RewardFunction(reward_func="def f(c):\n    return [0.0]", reward_weight=1.0)],
        status=TaskStatus.SUCCESS, is_organic=False, account_id=uuid4(), hours_to_complete=2.5,
        created_at=datetime(2026, 11, 30), file_format=FileFormat.S3,
    )  # fmt: skip


async def _stored(task, psql_db):
    stored = task.model_copy()
    stored.task_id = uuid4()
    return stored


async def test_the_copy_gets_the_originals_build_record(monkeypatch):
    original = _task()
    now = datetime.now(timezone.utc)
    build = AffineGrpoTaskBuild(
        task_id=original.task_id, build_id=17, ds=original.ds, built_at=now, checked_at=now, check_age_hours=1.0, stale=False
    )
    record = AsyncMock()
    monkeypatch.setattr(tasks_sql, "add_task", AsyncMock(side_effect=_stored))
    monkeypatch.setattr(tasks_sql, "get_affine_grpo_task_build", AsyncMock(return_value=build))
    monkeypatch.setattr(tasks_sql, "record_affine_grpo_task_build", record)

    copy = await tasks_sql.copy_task_for_benchmark(original, "db")

    copied = record.await_args.args[0]
    assert copied.task_id == copy.task_id != original.task_id
    assert copied.model_dump(exclude={"task_id"}) == build.model_dump(exclude={"task_id"})


async def test_a_task_without_a_build_record_is_copied_without_one(monkeypatch):
    record = AsyncMock()
    monkeypatch.setattr(tasks_sql, "add_task", AsyncMock(side_effect=_stored))
    monkeypatch.setattr(tasks_sql, "get_affine_grpo_task_build", AsyncMock(return_value=None))
    monkeypatch.setattr(tasks_sql, "record_affine_grpo_task_build", record)

    await tasks_sql.copy_task_for_benchmark(_task(), "db")

    record.assert_not_awaited()

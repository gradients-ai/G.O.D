"""count_affine_grpo_build_prep_failures counts only failed preps of tasks created within the window, so a build used
again week after week is not locked out by failures from earlier weeks."""

from unittest.mock import AsyncMock
from unittest.mock import MagicMock

from core.models.task_models import TaskStatus
from core.models.task_models import TaskType
from validator.db.sql import affine_grpo


async def test_only_failures_within_the_window_are_counted():
    connection = MagicMock()
    connection.fetchval = AsyncMock(return_value=1)
    context = MagicMock()
    context.__aenter__ = AsyncMock(return_value=connection)
    context.__aexit__ = AsyncMock(return_value=False)
    psql_db = MagicMock()
    psql_db.connection = AsyncMock(return_value=context)

    assert await affine_grpo.count_affine_grpo_build_prep_failures(8, 5, psql_db) == 1

    query, *args = connection.fetchval.await_args.args
    assert args == [8, TaskStatus.PREP_TASK_FAILURE.value, TaskType.GRPOTASK.value, 5]
    assert "created_at > NOW() - make_interval(days => $4)" in query

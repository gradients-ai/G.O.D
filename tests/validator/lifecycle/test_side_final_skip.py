"""The affine answers side final is not evaluated by the lifecycle (final.py evaluates it, sharded); rounds 1-3 and normal
tournament tasks still are."""

from types import SimpleNamespace
from unittest.mock import AsyncMock
from unittest.mock import patch

import pytest

from core.models.task_models import TaskStatus
from validator.lifecycle import tasks as lifecycle_tasks
from validator.side_tournament.evals import SIDE_FINAL_ROUND_NUMBER
from validator.tournament import orchestrator


CONFIG = SimpleNamespace(psql_db=object())


def _task(status: TaskStatus = TaskStatus.PREEVALUATION) -> SimpleNamespace:
    return SimpleNamespace(task_id="task-1", status=status, task_type=None)


class _Stop(Exception):
    pass


@pytest.mark.asyncio
@pytest.mark.parametrize("is_final", [True, False])
async def test_preevaluation_seeding(is_final):
    task = _task()
    with (
        patch.object(lifecycle_tasks.tasks_sql, "get_tasks_with_status", AsyncMock(return_value=[task])),
        patch.object(lifecycle_tasks.side_sql, "is_side_final_task", AsyncMock(return_value=is_final)) as check,
        patch.object(lifecycle_tasks.tasks_sql, "add_task_evaluation_pairs", AsyncMock()) as seed,
        patch.object(lifecycle_tasks.tasks_sql, "update_task", AsyncMock()) as update,
    ):
        await lifecycle_tasks._seed_task_evaluations_for_evaluation(CONFIG)
    assert check.await_args.args[1] == SIDE_FINAL_ROUND_NUMBER
    update.assert_awaited_once()
    if is_final:
        seed.assert_not_awaited()
        assert task.status == TaskStatus.SUCCESS
    else:
        seed.assert_awaited_once()
        assert task.status == TaskStatus.EVALUATING


@pytest.mark.asyncio
@pytest.mark.parametrize("is_final", [True, False])
async def test_ready_for_evaluation_listing(is_final):
    task = _task(TaskStatus.TRAINING)
    with (
        patch.object(lifecycle_tasks.tasks_sql, "get_tasks_with_status", AsyncMock(return_value=[])),
        patch.object(lifecycle_tasks.tasks_sql, "get_task_ids_with_evaluation_statuses", AsyncMock(return_value=["task-1"])),
        patch.object(lifecycle_tasks.tournament_sql, "get_tasks_with_all_training_completed", AsyncMock(return_value=["task-1"])),
        patch.object(lifecycle_tasks.tasks_sql, "get_task", AsyncMock(return_value=task)),
        patch.object(lifecycle_tasks, "_seed_evaluation_deferred", AsyncMock(return_value=False)),
        patch.object(lifecycle_tasks, "_held_boss_round_seed", AsyncMock(return_value=False)),
        patch.object(lifecycle_tasks.side_sql, "is_side_final_task", AsyncMock(return_value=is_final)),
    ):
        ready = await lifecycle_tasks._get_tasks_ready_for_evaluation(CONFIG)
    assert ready == ([] if is_final else [task])


@pytest.mark.asyncio
@pytest.mark.parametrize("is_final", [True, False])
async def test_move_after_training(is_final):
    task = _task(TaskStatus.TRAINING)
    with (
        patch.object(orchestrator.tournament_sql, "get_tasks_with_all_training_completed", AsyncMock(return_value=["task-1"])),
        patch.object(orchestrator.task_sql, "get_task", AsyncMock(return_value=task)),
        patch.object(orchestrator, "get_tournament_id_by_task_id", AsyncMock(return_value="tid")),
        patch.object(orchestrator.seeds_sql, "boss_round_seed_ready_to_finalise", AsyncMock(return_value=True)),
        patch.object(orchestrator.side_sql, "is_side_final_task", AsyncMock(return_value=is_final)),
        patch.object(orchestrator.task_sql, "update_task", AsyncMock()),
    ):
        await orchestrator._move_completed_tasks_to_preevaluation(CONFIG)
    assert task.status == (TaskStatus.SUCCESS if is_final else TaskStatus.PREEVALUATION)


@pytest.mark.asyncio
@pytest.mark.parametrize("is_final", [True, False])
async def test_training_time_seeding(is_final):
    task = _task(TaskStatus.TRAINING)
    with (
        patch.object(orchestrator.task_sql, "get_tasks_with_status", AsyncMock(return_value=[task])),
        patch.object(orchestrator.side_sql, "is_side_final_task", AsyncMock(return_value=is_final)),
        patch.object(orchestrator.task_sql, "add_task_evaluation_pairs", AsyncMock()) as seed,
        patch.object(orchestrator.asyncio, "sleep", AsyncMock(side_effect=_Stop)),
    ):
        with pytest.raises(_Stop):
            await orchestrator.seed_tournament_evaluations_from_training(CONFIG)
    assert seed.await_count == (0 if is_final else 1)

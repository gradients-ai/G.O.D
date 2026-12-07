"""Status writes that a boss round's early close relies on, on a throwaway local Postgres: the close sets SUCCESS only from
the statuses it means, in one statement, and a prep or dispatch step finishing later never moves a SUCCESS task back."""

import shutil
import uuid
from datetime import datetime

import asyncpg
import pytest

from core.models.task_models import TaskStatus
from tests.validator.db.test_emission_contender_counts import _Cluster
from tests.validator.db.test_emission_contender_counts import _Db
from validator.db.sql import tasks as task_sql
from validator.tasks.models import InstructTextRawTask


OPEN = task_sql.UNSTARTED_TASK_STATUSES


@pytest.fixture(scope="module")
def cluster():
    if not all(shutil.which(binary) for binary in ("initdb", "pg_ctl")):
        pytest.skip("no local postgres binaries")
    cluster = _Cluster()
    yield cluster
    cluster.stop()


@pytest.fixture
async def connection(cluster):
    connection = await cluster.connect()
    await connection.execute("DROP TABLE IF EXISTS tasks")
    await connection.execute("CREATE TABLE tasks (task_id uuid PRIMARY KEY, status text NOT NULL, updated_at timestamptz)")
    yield connection
    await connection.close()


async def _insert(connection: asyncpg.Connection, status: TaskStatus) -> uuid.UUID:
    task_id = uuid.uuid4()
    await connection.execute("INSERT INTO tasks (task_id, status) VALUES ($1, $2)", task_id, status.value)
    return task_id


async def _status(connection: asyncpg.Connection, task_id: uuid.UUID) -> str:
    return await connection.fetchval("SELECT status FROM tasks WHERE task_id = $1", task_id)


@pytest.mark.parametrize("status", sorted(OPEN, key=lambda status: status.value))
async def test_a_status_it_acts_on_is_set(connection, status):
    task_id = await _insert(connection, status)

    assert await task_sql.set_task_status_if_in(str(task_id), TaskStatus.SUCCESS, OPEN, _Db(connection))
    assert await _status(connection, task_id) == TaskStatus.SUCCESS.value


@pytest.mark.parametrize("status", [TaskStatus.PREEVALUATION, TaskStatus.PREP_TASK_FAILURE, TaskStatus.FAILURE])
async def test_any_other_status_is_left_as_it_is(connection, status):
    task_id = await _insert(connection, status)

    assert not await task_sql.set_task_status_if_in(task_id, TaskStatus.SUCCESS, OPEN, _Db(connection))
    assert await _status(connection, task_id) == status.value


def _task(task_id: uuid.UUID, status: TaskStatus) -> InstructTextRawTask:
    return InstructTextRawTask(
        is_organic=False,
        task_id=task_id,
        status=status,
        model_id="org/model",
        ds="org/dataset",
        account_id=uuid.UUID(int=0),
        hours_to_complete=2.0,
        training_data="s3://bucket/train.json",
        created_at=datetime(2026, 12, 1),
        field_instruction="instruction",
        field_output="output",
    )


@pytest.mark.parametrize(
    "stored, written, expected",
    [
        (TaskStatus.SUCCESS, TaskStatus.LOOKING_FOR_NODES, TaskStatus.SUCCESS),
        (TaskStatus.SUCCESS, TaskStatus.PREP_TASK_FAILURE, TaskStatus.SUCCESS),
        (TaskStatus.SUCCESS, TaskStatus.TRAINING, TaskStatus.SUCCESS),
        (TaskStatus.SUCCESS, TaskStatus.PENDING, TaskStatus.SUCCESS),
        (TaskStatus.SUCCESS, TaskStatus.FAILURE, TaskStatus.FAILURE),
        (TaskStatus.PREPARING_DATA, TaskStatus.LOOKING_FOR_NODES, TaskStatus.LOOKING_FOR_NODES),
    ],
)
async def test_a_late_write_never_reopens_a_success_task(connection, monkeypatch, stored, written, expected):
    task_id = await _insert(connection, stored)

    async def get_task(_task_id, _db):
        return _task(task_id, stored)

    monkeypatch.setattr(task_sql, "get_task", get_task)

    await task_sql.update_task(_task(task_id, written), _Db(connection))

    assert await _status(connection, task_id) == expected.value

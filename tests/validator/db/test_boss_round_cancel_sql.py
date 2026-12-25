"""The SQL a boss-round cancel relies on, on a throwaway local Postgres: the cancel closes a task only while it trains,
puts its runs back to pending, deletes its evaluation rows and returns the runs that were training, in one transaction;
a training-status write never overwrites a change made since it read the row, nor marks a run on a closed task; and the
release clock reads how long ago each run last changed."""

import asyncio
import shutil
import uuid

import asyncpg
import pytest

from core.constants.network import NETUID
from core.models.task_models import TaskStatus
from tests.validator.db.test_recent_completed_tournament_ids import _Cluster
from tests.validator.db.test_recent_completed_tournament_ids import _Db
from validator.db.sql import tasks as task_sql
from validator.db.sql import tournaments as tournament_sql
from validator.tournament.models import TrainingStatus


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
    for table in ("evaluations", "tournament_task_hotkey_trainings", "tasks"):
        await connection.execute(f"DROP TABLE IF EXISTS {table}")
    await connection.execute("CREATE TABLE tasks (task_id uuid PRIMARY KEY, status text NOT NULL, updated_at timestamptz)")
    await connection.execute(
        "CREATE TABLE tournament_task_hotkey_trainings (task_id uuid, hotkey text, training_status text, "
        "n_training_attempts int NOT NULL DEFAULT 0, trainer_ip text, updated_at timestamptz DEFAULT CURRENT_TIMESTAMP, "
        "PRIMARY KEY (task_id, hotkey))"
    )
    await connection.execute(
        "CREATE TABLE evaluations (task_id uuid, hotkey text, netuid int, evaluation_status text, deployment_id text, "
        "updated_at timestamptz, PRIMARY KEY (task_id, hotkey, netuid))"
    )
    yield connection
    await connection.close()


async def _insert(connection: asyncpg.Connection, status: TaskStatus, **runs: TrainingStatus) -> uuid.UUID:
    task_id = uuid.uuid4()
    await connection.execute("INSERT INTO tasks (task_id, status) VALUES ($1, $2)", task_id, status.value)
    for hotkey, run in runs.items():
        await connection.execute(
            "INSERT INTO tournament_task_hotkey_trainings (task_id, hotkey, training_status, trainer_ip) VALUES ($1, $2, $3, $4)",
            task_id,
            hotkey,
            run.value,
            f"10.0.0.{len(hotkey)}",
        )
    return task_id


async def _runs(connection: asyncpg.Connection, task_id: uuid.UUID) -> dict[str, str]:
    rows = await connection.fetch(
        "SELECT hotkey, training_status FROM tournament_task_hotkey_trainings WHERE task_id = $1", task_id
    )
    return {row["hotkey"]: row["training_status"] for row in rows}


async def _evaluated(connection: asyncpg.Connection, task_id: uuid.UUID) -> set[str]:
    rows = await connection.fetch("SELECT hotkey FROM evaluations WHERE task_id = $1", task_id)
    return {row["hotkey"] for row in rows}


async def _status(connection: asyncpg.Connection, task_id: uuid.UUID) -> str:
    return await connection.fetchval("SELECT status FROM tasks WHERE task_id = $1", task_id)


async def test_a_training_task_is_closed_as_unplayed_and_its_training_runs_returned(connection):
    task_id = await _insert(
        connection,
        TaskStatus.TRAINING,
        boss=TrainingStatus.TRAINING,
        challenger=TrainingStatus.SUCCESS,
        third=TrainingStatus.PENDING,
    )
    for hotkey, status in (("challenger", "pending"), ("boss", "evaluating")):
        await connection.execute(
            "INSERT INTO evaluations (task_id, hotkey, netuid, evaluation_status, deployment_id) VALUES ($1, $2, $3, $4, 'dep')",
            task_id,
            hotkey,
            NETUID,
            status,
        )

    running = await task_sql.close_cancelled_task(str(task_id), None, _Db(connection))

    assert running == [("boss", "10.0.0.4")]
    assert await _status(connection, task_id) == TaskStatus.SUCCESS.value
    assert set((await _runs(connection, task_id)).values()) == {TrainingStatus.PENDING.value}
    assert await _evaluated(connection, task_id) == set()


async def test_the_ignored_hotkey_keeps_its_run_and_its_evaluation(connection):
    task_id = await _insert(connection, TaskStatus.TRAINING, boss=TrainingStatus.SUCCESS, challenger=TrainingStatus.TRAINING)
    await connection.execute(
        "INSERT INTO evaluations (task_id, hotkey, netuid, evaluation_status) VALUES ($1, 'boss', $2, 'success')", task_id, NETUID
    )

    running = await task_sql.close_cancelled_task(str(task_id), "boss", _Db(connection))

    assert running == [("challenger", "10.0.0.10")]
    assert await _runs(connection, task_id) == {"boss": TrainingStatus.SUCCESS.value, "challenger": TrainingStatus.PENDING.value}
    assert await _evaluated(connection, task_id) == {"boss"}


@pytest.mark.parametrize("status", [TaskStatus.EVALUATING, TaskStatus.SUCCESS, TaskStatus.LOOKING_FOR_NODES])
async def test_a_task_not_training_is_left_as_it_is(connection, status):
    task_id = await _insert(connection, status, challenger=TrainingStatus.TRAINING)

    assert await task_sql.close_cancelled_task(str(task_id), None, _Db(connection)) is None
    assert await _status(connection, task_id) == status.value
    assert await _runs(connection, task_id) == {"challenger": TrainingStatus.TRAINING.value}


async def test_a_status_write_from_a_stale_read_does_not_apply(connection):
    task_id = await _insert(connection, TaskStatus.SUCCESS, challenger=TrainingStatus.PENDING)  # cancelled since the read

    updated = await tournament_sql.update_tournament_task_training_status(
        str(task_id), "challenger", TrainingStatus.SUCCESS, _Db(connection), count_attempt=True, only_from=TrainingStatus.TRAINING
    )

    assert not updated
    assert await _runs(connection, task_id) == {"challenger": TrainingStatus.PENDING.value}


async def test_a_run_started_on_a_closed_task_is_not_marked_training(connection):
    closed = await _insert(connection, TaskStatus.SUCCESS, challenger=TrainingStatus.PENDING)
    open_task = await _insert(connection, TaskStatus.TRAINING, challenger=TrainingStatus.PENDING)

    for task_id, expected in ((closed, False), (open_task, True)):
        updated = await tournament_sql.update_tournament_task_training_status(
            str(task_id),
            "challenger",
            TrainingStatus.TRAINING,
            _Db(connection),
            "1.2.3.4",
            count_attempt=False,
            unless_task_closed=True,
        )
        assert updated is expected
    assert await _runs(connection, closed) == {"challenger": TrainingStatus.PENDING.value}
    assert await _runs(connection, open_task) == {"challenger": TrainingStatus.TRAINING.value}


async def test_the_release_clock_reads_how_long_ago_each_run_changed(connection):
    task_id = await _insert(connection, TaskStatus.EVALUATING, boss=TrainingStatus.SUCCESS, challenger=TrainingStatus.FAILURE)
    await connection.execute(
        "UPDATE tournament_task_hotkey_trainings SET updated_at = CURRENT_TIMESTAMP - interval '15 minutes' "
        "WHERE task_id = $1 AND hotkey = 'boss'",
        task_id,
    )

    rows = {row.hotkey: row for row in await tournament_sql.get_training_row_ages_for_task(str(task_id), _Db(connection))}

    assert 899 < rows["boss"].seconds_since_update < 960
    assert 0 <= rows["challenger"].seconds_since_update < 60
    assert rows["challenger"].status == TrainingStatus.FAILURE and rows["boss"].trainer_ip == "10.0.0.4"


async def test_a_dispatch_write_waiting_on_a_cancel_sees_the_task_closed(cluster, connection):
    task_id = await _insert(connection, TaskStatus.TRAINING, challenger=TrainingStatus.PENDING)
    cancelling = await cluster.connect()
    try:
        transaction = cancelling.transaction()
        await transaction.start()
        await cancelling.execute("UPDATE tasks SET status = 'success' WHERE task_id = $1", task_id)

        write = asyncio.create_task(
            tournament_sql.update_tournament_task_training_status(
                str(task_id),
                "challenger",
                TrainingStatus.TRAINING,
                _Db(connection),
                "1.2.3.4",
                count_attempt=False,
                unless_task_closed=True,
            )
        )
        await asyncio.sleep(0.3)
        assert not write.done()  # waits for the cancel's lock on the task
        await transaction.commit()

        assert await write is False
    finally:
        await cancelling.close()
    assert await _runs(connection, task_id) == {"challenger": TrainingStatus.PENDING.value}


async def test_a_run_dispatched_while_the_cancel_waits_is_reported_as_training(cluster, connection):
    task_id = await _insert(connection, TaskStatus.TRAINING, challenger=TrainingStatus.PENDING)
    dispatching = await cluster.connect()
    try:
        transaction = dispatching.transaction()
        await transaction.start()
        await dispatching.execute(
            "UPDATE tournament_task_hotkey_trainings SET training_status = 'training' WHERE task_id = $1", task_id
        )

        cancel = asyncio.create_task(task_sql.close_cancelled_task(str(task_id), None, _Db(connection)))
        await asyncio.sleep(0.3)
        assert not cancel.done()  # waits for the dispatch's lock on the row
        await transaction.commit()

        assert await cancel == [("challenger", "10.0.0.10")]
    finally:
        await dispatching.close()
    assert await _runs(connection, task_id) == {"challenger": TrainingStatus.PENDING.value}

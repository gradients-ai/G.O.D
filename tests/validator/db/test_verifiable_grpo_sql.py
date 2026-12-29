"""verifiable_grpo_task_builds persistence (mocked DB): the record a verifiable maths GRPO task is created with, read
back by prep and by replacement, the prep-failure count per build, and the migration naming the constants' columns."""

import uuid
from datetime import datetime
from datetime import timezone
from pathlib import Path
from unittest.mock import AsyncMock
from unittest.mock import MagicMock

import validator.db.constants as cst
from core.models.task_models import TaskStatus
from validator.db.sql import verifiable_grpo
from validator.tasks.models import VerifiableGrpoTaskBuild


MIGRATION = Path(__file__).parents[3] / "validator/db/migrations/20261229120000_verifiable_grpo_task_builds.sql"
COLUMNS = (
    cst.TASK_ID,
    cst.VERIFIABLE_GRPO_BUILD_ID,
    cst.DS,
    cst.VERIFIABLE_GRPO_BUILT_AT,
    cst.VERIFIABLE_GRPO_CHECKED_AT,
    cst.VERIFIABLE_GRPO_CHECK_AGE_HOURS,
    cst.VERIFIABLE_GRPO_STALE,
)


def _db(connection) -> MagicMock:
    context = MagicMock()
    context.__aenter__ = AsyncMock(return_value=connection)
    context.__aexit__ = AsyncMock(return_value=False)
    db = MagicMock()
    db.connection = AsyncMock(return_value=context)
    return db


def _record() -> VerifiableGrpoTaskBuild:
    now = datetime(2026, 12, 29, tzinfo=timezone.utc)
    return VerifiableGrpoTaskBuild(
        task_id=uuid.uuid4(), build_id=12, ds="verifiable-math:build12", built_at=now, checked_at=now, check_age_hours=1.5,
        stale=False,
    )  # fmt: skip


async def test_the_record_is_written_once_per_task():
    connection = MagicMock()
    connection.execute = AsyncMock()
    record = _record()

    await verifiable_grpo.record_verifiable_grpo_task_build(record, _db(connection))

    query, *values = connection.execute.await_args.args
    assert f"INSERT INTO {cst.VERIFIABLE_GRPO_TASK_BUILDS_TABLE}" in query and "ON CONFLICT" in query
    assert values == [record.task_id, 12, record.ds, record.built_at, record.checked_at, 1.5, False]


async def test_the_record_is_read_back():
    record = _record()
    connection = MagicMock()
    connection.fetchrow = AsyncMock(return_value=record.model_dump())

    assert await verifiable_grpo.get_verifiable_grpo_task_build(record.task_id, _db(connection)) == record


async def test_a_task_without_a_record_reads_none():
    connection = MagicMock()
    connection.fetchrow = AsyncMock(return_value=None)

    assert await verifiable_grpo.get_verifiable_grpo_task_build(uuid.uuid4(), _db(connection)) is None


async def test_prep_failures_are_counted_per_build_in_the_window():
    connection = MagicMock()
    connection.fetchval = AsyncMock(return_value=2)

    assert await verifiable_grpo.count_verifiable_grpo_build_prep_failures(12, 5, _db(connection)) == 2
    query, *values = connection.fetchval.await_args.args
    assert values == [12, TaskStatus.PREP_TASK_FAILURE.value, 5]


def test_the_migration_creates_the_table_with_the_constants_columns():
    up, down = MIGRATION.read_text().split("-- migrate:down")
    assert f"CREATE TABLE IF NOT EXISTS {cst.VERIFIABLE_GRPO_TASK_BUILDS_TABLE}" in up
    for column in COLUMNS:
        assert f"    {column} " in up
    assert "REFERENCES tasks(task_id) ON DELETE CASCADE" in up
    assert f"DROP TABLE IF EXISTS {cst.VERIFIABLE_GRPO_TASK_BUILDS_TABLE}" in down

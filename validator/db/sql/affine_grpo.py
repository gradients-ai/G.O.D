from uuid import UUID

from asyncpg.connection import Connection

import validator.db.constants as cst
from core.models.task_models import TaskStatus
from core.models.task_models import TaskType
from validator.db.database import PSQLDB
from validator.tasks.models import AffineGrpoTaskBuild


async def record_affine_grpo_task_build(record: AffineGrpoTaskBuild, psql_db: PSQLDB) -> None:
    """Record the build an Affine GRPO task was created from (once per task)."""
    async with await psql_db.connection() as connection:
        connection: Connection
        await connection.execute(
            f"""
            INSERT INTO {cst.AFFINE_GRPO_TASK_BUILDS_TABLE}
                ({cst.TASK_ID}, {cst.AFFINE_GRPO_BUILD_ID}, {cst.DS}, {cst.AFFINE_GRPO_BUILT_AT},
                 {cst.AFFINE_GRPO_CHECKED_AT}, {cst.AFFINE_GRPO_CHECK_AGE_HOURS}, {cst.AFFINE_GRPO_STALE})
            VALUES ($1, $2, $3, $4, $5, $6, $7)
            ON CONFLICT ({cst.TASK_ID}) DO NOTHING
            """,
            record.task_id,
            record.build_id,
            record.ds,
            record.built_at,
            record.checked_at,
            record.check_age_hours,
            record.stale,
        )


async def get_affine_grpo_task_build(task_id: UUID, psql_db: PSQLDB) -> AffineGrpoTaskBuild | None:
    """The build record of an Affine GRPO task; None for a task that has none (a GRPO task not created from a build)."""
    async with await psql_db.connection() as connection:
        connection: Connection
        row = await connection.fetchrow(
            f"""
            SELECT {cst.TASK_ID}, {cst.AFFINE_GRPO_BUILD_ID}, {cst.DS}, {cst.AFFINE_GRPO_BUILT_AT},
                   {cst.AFFINE_GRPO_CHECKED_AT}, {cst.AFFINE_GRPO_CHECK_AGE_HOURS}, {cst.AFFINE_GRPO_STALE}
            FROM {cst.AFFINE_GRPO_TASK_BUILDS_TABLE}
            WHERE {cst.TASK_ID} = $1
            """,
            task_id,
        )
    return AffineGrpoTaskBuild.model_validate(dict(row)) if row is not None else None


async def count_affine_grpo_build_prep_failures(build_id: int, window_days: int, psql_db: PSQLDB) -> int:
    """How many Affine GRPO tasks created from this build in the last ``window_days`` days failed prep (PREP_TASK_FAILURE).
    The Affine compression tasks that record the same build are not counted: their prep failing (a quant tokenizer, a
    calibration set) says nothing about whether the GRPO task can be made from the build."""
    async with await psql_db.connection() as connection:
        connection: Connection
        return await connection.fetchval(
            f"""
            SELECT COUNT(*)
            FROM {cst.AFFINE_GRPO_TASK_BUILDS_TABLE} b
            JOIN {cst.TASKS_TABLE} t ON t.{cst.TASK_ID} = b.{cst.TASK_ID}
            WHERE b.{cst.AFFINE_GRPO_BUILD_ID} = $1 AND t.{cst.STATUS} = $2 AND t.{cst.TASK_TYPE} = $3
              AND t.{cst.CREATED_AT} > NOW() - make_interval(days => $4)
            """,
            build_id,
            TaskStatus.PREP_TASK_FAILURE.value,
            TaskType.GRPOTASK.value,
            window_days,
        )

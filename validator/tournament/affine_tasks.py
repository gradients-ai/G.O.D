"""Which tournament tasks are Affine tasks: the tasks whose top scorer can earn the Affine task prize
(scoring.tournaments.place_share)."""

from uuid import UUID

from validator.db.database import PSQLDB
from validator.db.sql.affine_grpo import get_affine_grpo_task_build


async def is_affine_task(task_id: str | UUID, psql_db: PSQLDB) -> bool:
    """Whether the task is an Affine task: one with a recorded Affine GRPO build. Both Affine tasks record it when they are
    created: the Affine GRPO task (create_affine_grpo_task) and the Affine compression task (_store_affine_quant_task).

    The marker is the build record, not the model id: another task type can train the same model without being an
    Affine task.

    Raises on a database error; the caller decides what a failed lookup means."""
    task_uuid = task_id if isinstance(task_id, UUID) else UUID(str(task_id))
    return await get_affine_grpo_task_build(task_uuid, psql_db) is not None

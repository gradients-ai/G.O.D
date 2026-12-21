"""Cancel the boss-round tasks still training once the challenger can no longer be crowned (BossRoundTurn.cancels_early).

A task released while another was still being evaluated (boss_round_order) cannot bring the crown back, so once the crown
is out of reach its trainings are only wasted GPU hours. Each such task is closed so that it reads exactly like one nobody
started (task_sql.close_cancelled_task: SUCCESS, every training row back to pending), then every run of it still on a
trainer is stopped there (the trainer's cancel endpoint kills its container and frees its GPUs). Closing comes first, so a
trainer that cannot be reached leaves only a run whose result nobody reads; the trainer sync frees its GPUs when it ends.
"""

import httpx

from core.logging import get_logger
from core.models.payload_models import TrainerCancelRequest
from validator.app.config import Config
from validator.db.sql import gpu_costs as gpu_cost_sql
from validator.db.sql import tasks as task_sql
from validator.db.sql.tournaments import get_training_row_ages_for_task
from validator.infrastructure.service_constants import CANCEL_TRAINING_ENDPOINT
from validator.infrastructure.trainer_auth import trainer_auth_headers
from validator.scoring.constants import EMISSION_BURN_HOTKEY
from validator.tournament import constants as t_cst
from validator.tournament.boss_round_order import BossRoundTurn
from validator.tournament.models import TrainingStatus
from validator.tournament.round_results import boss_run_made_upfront


logger = get_logger(__name__)


def _trainer_url(trainer_ip: str) -> str:
    host = trainer_ip if ":" in trainer_ip else f"{trainer_ip}:8001"
    return f"http://{host}{CANCEL_TRAINING_ENDPOINT}"


async def cancel_trainer_run(trainer_ip: str, task_id: str, hotkey: str, reason: str) -> bool:
    """Ask a trainer to stop one training. Returns whether it stopped one; False when the trainer had none running or could
    not be reached (logged, never raised)."""
    request = TrainerCancelRequest(task_id=task_id, hotkey=hotkey, reason=reason)
    try:
        async with httpx.AsyncClient(timeout=t_cst.TRAINER_HTTP_TIMEOUT, headers=trainer_auth_headers()) as client:
            response = await client.post(_trainer_url(trainer_ip), json=request.model_dump())
            response.raise_for_status()
            return bool(response.json().get("cancelled"))
    except Exception as e:
        logger.error(f"Could not cancel training {task_id} hotkey {hotkey} on trainer {trainer_ip}: {e}")
        return False


async def cancel_boss_round_tasks(turn: BossRoundTurn, config: Config) -> list[str]:
    """Close and stop every task of ``turn.cancels_early``. Returns the ids of the tasks closed; a task that moved on
    meanwhile (no longer TRAINING) is left alone and rechecked next cycle."""
    cancelled = []
    for task in turn.cancels_early:
        upfront = await boss_run_made_upfront(task.task_id, config.psql_db)
        ignored = EMISSION_BURN_HOTKEY if upfront else None
        rows = await get_training_row_ages_for_task(task.task_id, config.psql_db)
        running = [row for row in rows if row.status == TrainingStatus.TRAINING and row.hotkey != ignored]
        if not await task_sql.close_cancelled_task(task.task_id, ignored, config.psql_db):
            logger.warning(f"Boss-round task {task.task_id} moved on before it could be cancelled; rechecked next cycle")
            continue
        cancelled.append(task.task_id)
        reason = f"boss round {turn.round_id}: the challenger can no longer be crowned ({turn.crown_reason})"
        logger.info(f"Boss-round task {task.task_id} cancelled while training: {reason}")
        for row in running:
            try:
                await gpu_cost_sql.finish_cost_run(
                    run_key=f"training:{task.task_id}:{row.hotkey}", success=False, psql_db=config.psql_db
                )
            except Exception as e:
                logger.error(f"Failed to finalise GPU cost run of {task.task_id} hotkey {row.hotkey}: {e}")
            if row.trainer_ip:
                await cancel_trainer_run(row.trainer_ip, task.task_id, row.hotkey, reason)
            else:
                logger.warning(f"Training {task.task_id} hotkey {row.hotkey} has no trainer recorded; it is not stopped")
    return cancelled

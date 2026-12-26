import asyncio
import datetime
import time

from pydantic import BaseModel

import core.constants.environments as core_cst
import validator.db.sql.nodes as nodes_sql
import validator.db.sql.tasks as tasks_sql
import validator.db.sql.tournament_seeds as seeds_sql
import validator.db.sql.tournaments as tournament_sql
import validator.evaluation.constants as vcst
import validator.infrastructure.cache_policy as cache_cst
import validator.lifecycle.boss_seed_eval as boss_seed_eval
import validator.lifecycle.constants as lifecycle_cst
import validator.tasks.prep.constants as prep_cst
from core.logging import LogContext
from core.logging import add_context_tag
from core.logging import get_logger
from core.models.pvp_models import PvPIncompleteError
from core.models.task_models import QUANT_TASK_TYPES
from core.models.task_models import TaskStatus
from core.models.task_models import TaskType
from validator.app.config import Config
from validator.db.database import PSQLDB
from validator.evaluation.errors import EvaluationCapacityUnavailable
from validator.evaluation.errors import EvaluationRetryableError
from validator.evaluation.notifications import notify_evaluation_exception
from validator.evaluation.notifications import task_deployment_ids_for_hotkeys
from validator.evaluation.reconcile import reconcile_eval_deployments
from validator.infrastructure.cache import clean_all_hf_datasets_cache
from validator.infrastructure.cache import manage_models_cache
from validator.lifecycle.eval_infra_errors import record_infra_error
from validator.lifecycle.eval_infra_errors import remind_held_rows
from validator.lifecycle.eval_infra_errors import requeue_backing_off
from validator.lifecycle.quant_reference import ensure_quant_references
from validator.scoring.constants import EMISSION_BURN_HOTKEY
from validator.scoring.quant_ranking import QuantReferenceUnavailable
from validator.scoring.tasks import evaluate_and_score_hotkeys
from validator.scoring.tasks import finalize_task_scores_from_raw_losses
from validator.tasks.config import get_task_config
from validator.tasks.datasets.calibration import CalibrationUnavailableError
from validator.tasks.datasets.fetch import DataFetchError
from validator.tasks.models import AnyTypeRawTask
from validator.tasks.models import RawTask
from validator.tasks.models import evaluation_errors_are_never_the_miners
from validator.tasks.models import is_absolutely_scored_grpo
from validator.tasks.models import is_affine_quant_task
from validator.tasks.requests import get_model_num_params


logger = get_logger(__name__)
_TOURNAMENT_GROUP_EVAL_TYPES = frozenset({core_cst.EvalType.PVP, core_cst.EvalType.INDIVIDUAL})


class PrepFetchBackoff(BaseModel):
    """Consecutive held prep failures of one task (_hold_prep), and when (time.monotonic) it may be prepped again."""

    failures: int
    retry_at: float


# Per task id, in this process: a restart preps every PENDING task at once and starts the count again.
_PREP_FETCH_BACKOFF: dict[str, PrepFetchBackoff] = {}


def prep_fetch_retry_delay_seconds(failures: int) -> float:
    """The wait after the given number of consecutive fetch failures: doubling from the base, capped."""
    delay = lifecycle_cst.PREP_FETCH_RETRY_BASE_SECONDS * 2 ** (failures - 1)
    return min(delay, lifecycle_cst.PREP_FETCH_RETRY_MAX_SECONDS)


def _prep_backing_off(task: AnyTypeRawTask, now: float) -> bool:
    backoff = _PREP_FETCH_BACKOFF.get(str(task.task_id))
    return backoff is not None and backoff.retry_at > now


def _tournament_environment_names() -> list[str]:
    return [
        name.value
        for name, env_config in core_cst.ENVIRONMENT_CONFIGS.items()
        if env_config.eval_type in _TOURNAMENT_GROUP_EVAL_TYPES
    ]


async def _select_miner_pool_and_add_to_task(task: AnyTypeRawTask, config: Config) -> AnyTypeRawTask:
    """
    Assign a single miner using EMISSION_BURN_HOTKEY for legacy training tasks.
    """
    logger.info(f"Assigning single miner using EMISSION_BURN_HOTKEY for task {task.task_id}")

    emission_burn_node = await nodes_sql.get_node_by_hotkey(EMISSION_BURN_HOTKEY, config.psql_db)
    miners_already_assigned = await tasks_sql.get_miners_for_task(task.task_id, config.psql_db)
    already_assigned_hotkeys = [miner.hotkey for miner in miners_already_assigned]
    expected_repo_name = f"organic_{task.task_id}"

    if EMISSION_BURN_HOTKEY in already_assigned_hotkeys:
        logger.info(f"EMISSION_BURN_HOTKEY already assigned to task {task.task_id}")
        # Ensure expected_repo_name is set even if already assigned
        await tasks_sql.set_expected_repo_name(str(task.task_id), emission_burn_node, config.psql_db, expected_repo_name)

        task.status = TaskStatus.READY
        add_context_tag("status", task.status.value)
        return task

    await tasks_sql.assign_node_to_task(str(task.task_id), emission_burn_node, config.psql_db)
    logger.info(f"EMISSION_BURN_HOTKEY has been assigned to task {task.task_id}")

    await tasks_sql.set_expected_repo_name(str(task.task_id), emission_burn_node, config.psql_db, expected_repo_name)

    task.status = TaskStatus.READY
    add_context_tag("status", task.status.value)

    logger.info(f"Task {task.task_id} is ready with EMISSION_BURN_HOTKEY assigned")
    return task


async def _find_and_select_miners_for_task(task: AnyTypeRawTask, config: Config):
    with LogContext(task_id=str(task.task_id)):
        try:
            task = await _select_miner_pool_and_add_to_task(task, config)
            logger.info(f"After assigning miners here is the current task info {task}")
            await tasks_sql.update_task(task, config.psql_db)

        except Exception as e:
            logger.error(f"Error assigning miners to task {task.task_id}: {e}", exc_info=True)
            task = _attempt_delay_task(task)
            await tasks_sql.update_task(task, config.psql_db)


def _attempt_delay_task(task: AnyTypeRawTask):
    assert task.created_at is not None and task.next_delay_at is not None and task.times_delayed is not None, (
        "We wanted to check delay vs created timestamps but they are missing"
    )

    if task.times_delayed >= lifecycle_cst.MAX_DELAY_TIMES or not task.is_organic:
        if task.is_organic:
            logger.info(f"We have already delayed {task.times_delayed}")
        else:
            logger.info("This is a synth task - no need to add a delay when the network is busy")

        task.status = TaskStatus.FAILURE_FINDING_NODES
        add_context_tag("status", task.status.value)
    else:
        logger.info(f"Adding in a delay of {lifecycle_cst.TASK_TIME_DELAY} minutes for now since no miners accepted the task")
        task.next_delay_at = task.next_delay_at + datetime.timedelta(minutes=lifecycle_cst.TASK_TIME_DELAY)
        task.status = TaskStatus.DELAYED
        add_context_tag("status", task.status.value)
        task.times_delayed += 1
    return task


async def _find_miners_for_task(config: Config):
    pending_tasks = await tasks_sql.get_tasks_with_status(
        status=TaskStatus.LOOKING_FOR_NODES, psql_db=config.psql_db, tournament_filter="exclude"
    )
    await asyncio.gather(
        *[
            _find_and_select_miners_for_task(task, config)
            for task in pending_tasks[: lifecycle_cst.MAX_CONCURRENT_MINER_ASSIGNMENTS]
        ]
    )


def _is_prep_setup_fault(error: Exception) -> bool:
    """A prep failure caused by the validator's own install (a missing or broken package), not by the task's data."""
    return isinstance(error, ImportError)


async def _hold_prep(original: AnyTypeRawTask, error: Exception, config: Config) -> None:
    """Put a task whose prep failed for a reason outside the task back to PENDING exactly as it was before prep, and back off.

    The reason is a data fetch that did not go through (DataFetchError) or a setup fault of the validator itself
    (_is_prep_setup_fault). It is neither failed nor replaced: a redraw would hit the same service or the same install, and
    for a tournament seed it would spend a replacement on our own fault. The failure that reaches the alert count
    (PREP_FETCH_FAILURES_BEFORE_ALERT, or PREP_SETUP_FAULT_FAILURES_BEFORE_ALERT for a setup fault) alerts once; the retries
    go on at the capped backoff for as long as the failure lasts. An Affine compression task whose fetch keeps failing is
    failed instead once it reaches AFFINE_QUANT_PREP_FETCH_MAX_FAILURES (_fail_held_affine_prep).
    """
    task_id = str(original.task_id)
    setup_fault = _is_prep_setup_fault(error)
    previous = _PREP_FETCH_BACKOFF.get(task_id)
    failures = previous.failures + 1 if previous else 1
    if not setup_fault and is_affine_quant_task(original) and failures >= lifecycle_cst.AFFINE_QUANT_PREP_FETCH_MAX_FAILURES:
        await _fail_held_affine_prep(original, error, failures, config)
        return
    delay = prep_fetch_retry_delay_seconds(failures)
    _PREP_FETCH_BACKOFF[task_id] = PrepFetchBackoff(failures=failures, retry_at=time.monotonic() + delay)
    original.status = TaskStatus.PENDING
    add_context_tag("status", original.status.value)
    await tasks_sql.update_task(original, config.psql_db)
    what = "hit a setup fault of the validator (a missing package)" if setup_fault else "could not fetch its data"
    log = logger.error if setup_fault else logger.warning
    log(
        f"Task {task_id}: data prep {what} ({failures} consecutive failures): {error}; "
        f"left {TaskStatus.PENDING.value}, prepped again in {int(delay)} s"
    )
    alert_at = (
        lifecycle_cst.PREP_SETUP_FAULT_FAILURES_BEFORE_ALERT if setup_fault else lifecycle_cst.PREP_FETCH_FAILURES_BEFORE_ALERT
    )
    if failures != alert_at:
        return
    retry_note = (
        f"The task is not failed or replaced: it stays pending and prep is retried with backoff (at most every "
        f"{lifecycle_cst.PREP_FETCH_RETRY_MAX_SECONDS // 60} min)"
    )
    if setup_fault:
        context = (
            f"Data prep failed on a package missing from the validator's install. {retry_note} until the package is "
            f"installed in the validator's environment (see pyproject.toml, the `validator` extra) and validator_cycle restarted."
        )
    else:
        context = (
            f"Data prep could not fetch the task's data {failures} times in a row. {retry_note} until the data can be fetched."
        )
    await notify_evaluation_exception(config, task_id=task_id, task_type=original.task_type, context=context, error=error)


async def _fail_held_affine_prep(original: AnyTypeRawTask, error: Exception, failures: int, config: Config) -> None:
    """An Affine compression task whose data fetch failed AFFINE_QUANT_PREP_FETCH_MAX_FAILURES times in a row: it ends
    PREP_TASK_FAILURE (as it was before prep), so it is replaced like any prep failure and counts towards its slot's
    fallback to the normal compression task."""
    task_id = str(original.task_id)
    _PREP_FETCH_BACKOFF.pop(task_id, None)
    original.status = TaskStatus.PREP_TASK_FAILURE
    add_context_tag("status", original.status.value)
    await tasks_sql.update_task(original, config.psql_db)
    logger.error(
        f"Affine compression task {task_id}: data prep could not fetch its data {failures} times in a row: {error}; "
        f"marked {TaskStatus.PREP_TASK_FAILURE.value}"
    )
    await notify_evaluation_exception(
        config,
        task_id=task_id,
        task_type=original.task_type,
        context=(
            f"Data prep of an Affine compression task could not fetch its data {failures} times in a row. The task is failed "
            "like any prep failure (replaced, or for a boss-round seed a boss-side failure); repeated prep failures move its "
            "slot to the normal compression task."
        ),
        error=error,
    )


async def _prep_task(task: AnyTypeRawTask, config: Config):
    with LogContext(task_id=str(task.task_id)):
        original = task.model_copy(deep=True)
        try:
            task.status = TaskStatus.PREPARING_DATA
            add_context_tag("status", task.status.value)
            await tasks_sql.update_task(task, config.psql_db)
            task = await get_task_config(task).task_prep_function(task, config.keypair, config.psql_db)
            logger.info(f"THE TASK HAS BEEN PREPPED {task}")

            type_enabled = prep_cst.MODEL_PREP_ENABLED_BY_TASK_TYPE.get(task.task_type, False)
            needs_model_prep = type_enabled and not (task.is_organic and not prep_cst.BASELINE_STATS_ENABLED_ORGANIC)

            if needs_model_prep:
                task.status = TaskStatus.AWAITING_MODEL_PREP
                logger.info(f"Task {task.task_id} prepped, moving to {task.status.value}")
            else:
                task.status = TaskStatus.LOOKING_FOR_NODES

            add_context_tag("status", task.status.value)
            await tasks_sql.update_task(task, config.psql_db)
            _PREP_FETCH_BACKOFF.pop(str(task.task_id), None)
        except (DataFetchError, ImportError) as e:  # ImportError: _is_prep_setup_fault
            await _hold_prep(original, e, config)
        except Exception as e:
            _PREP_FETCH_BACKOFF.pop(str(task.task_id), None)
            logger.error(f"Error during task prep: {e}", exc_info=True)
            task.status = TaskStatus.PREP_TASK_FAILURE
            add_context_tag("status", task.status.value)
            await tasks_sql.update_task(task, config.psql_db)
            if isinstance(e, CalibrationUnavailableError):
                await notify_evaluation_exception(
                    config,
                    task_id=str(task.task_id),
                    task_type=task.task_type,
                    context=(
                        "Data prep failed: no calibration set could be produced for this task. It is replaced like any "
                        "prep failure and was not released to miners."
                    ),
                    error=e,
                )


async def _processing_pending_tasks(config: Config):
    logger.debug("Processing pending tasks")

    pending_tasks = await tasks_sql.get_tasks_with_status(status=TaskStatus.PENDING, psql_db=config.psql_db)
    now = time.monotonic()
    backing_off = [task for task in pending_tasks if _prep_backing_off(task, now)]
    if backing_off:
        logger.info(f"{len(backing_off)} pending tasks wait out a data-fetch backoff before prep")
    pending_tasks = [task for task in pending_tasks if not _prep_backing_off(task, now)]
    logger.info(f"Found {len(pending_tasks)} pending tasks! Will prep them all now...")
    await asyncio.gather(*[_prep_task(task, config) for task in pending_tasks[: lifecycle_cst.MAX_CONCURRENT_TASK_PREPS]])
    clean_all_hf_datasets_cache()


async def _seed_task_evaluations_for_evaluation(config: Config) -> None:
    preevaluation_tasks = await tasks_sql.get_tasks_with_status(
        TaskStatus.PREEVALUATION, psql_db=config.psql_db, tournament_filter="all", benchmark_filter="include"
    )

    for task in preevaluation_tasks:
        try:
            assert task.task_id is not None
            await tasks_sql.add_task_evaluation_pairs(task.task_id, config.psql_db, include_failed_training=False)
            task.status = TaskStatus.EVALUATING
            add_context_tag("status", task.status.value)
            await tasks_sql.update_task(task, config.psql_db)
            logger.info(f"Task {task.task_id} moved to EVALUATING and evaluation rows seeded")
        except Exception as e:
            logger.error(f"Failed to seed evaluations for task {task.task_id}: {e}", exc_info=True)


async def _held_boss_round_seed(task: AnyTypeRawTask, config: Config) -> bool:
    """A TRAINING seed (a boss-round compression or a text seed) whose finalisation is held (not attached, or a player is
    unfinished).

    Its rows are evaluated as their training succeeds (the boss's at seed time); only ranking and closing wait.
    """
    return task.status == TaskStatus.TRAINING and not await seeds_sql.boss_round_seed_ready_to_finalise(
        task.task_id, config.psql_db
    )


async def _seed_evaluation_deferred(task: AnyTypeRawTask, config: Config) -> bool:
    """Whether a TRAINING boss-round seed's seed-time evaluation is parked until the boss round attaches it, or backing off
    after a failure (boss_seed_eval.evaluation_parked, evaluation_backing_off).

    Any other TRAINING tournament task with pending or running evaluation rows is picked up like a settled one: a boss-round
    seed's boss row is evaluated at seed time.
    """
    if task.status != TaskStatus.TRAINING or task.task_type not in QUANT_TASK_TYPES:
        return False
    if await boss_seed_eval.evaluation_parked(task, config):
        logger.info(f"Boss-round seed {task.task_id}: seed-time evaluation parked until the boss round attaches it")
        return True
    if await boss_seed_eval.evaluation_backing_off(task, config):
        logger.info(f"Boss-round seed {task.task_id}: seed-time evaluation retry backing off after a failure")
        return True
    return False


async def _score_quant_task(task: AnyTypeRawTask, rows: list[dict], successful_hotkeys: list[str], config: Config) -> bool | None:
    """Write a quant task's scores once its bf16 references are in; None when they are written.

    Otherwise what _finalize_task_status_from_evaluations returns: False while the task is held (references still being
    measured, or a boss-round seed missing one), True once it is marked PREP_TASK_FAILURE for replacement.
    """
    try:
        if not await ensure_quant_references(task, successful_hotkeys, config):
            return False
        await finalize_task_scores_from_raw_losses(task, [row["hotkey"] for row in rows], config)
    except QuantReferenceUnavailable as e:
        # No reference model (an own-model miner with no starting model) or a row whose SKU never got a
        # reference. PREP_TASK_FAILURE sends the tournament straight to replacement, except for a boss-round seed:
        # there an infrastructure failure must not decide the slot, so the task is held instead.
        try:
            held = await boss_seed_eval.hold_for_missing_reference(task, e, config)
        except Exception as hold_error:
            # Whether this is a boss-round seed is unknown: fail closed. PREP_TASK_FAILURE would replace a trained
            # boss seed, so leave the task as it is and decide again next cycle.
            logger.error(f"Task {task.task_id}: holding for a missing quant reference failed: {hold_error}", exc_info=True)
            return False
        if held:
            return False
        task.status = TaskStatus.PREP_TASK_FAILURE
        add_context_tag("status", task.status.value)
        task.n_eval_attempts = (task.n_eval_attempts or 0) + 1
        await tasks_sql.update_task(task, config.psql_db)
        logger.error(f"Task {task.task_id} has no usable quant reference, marking it for replacement: {e}")
        return True
    return None


async def _finalize_task_status_from_evaluations(task: AnyTypeRawTask, config: Config) -> bool:
    assert task.task_id is not None
    if await _held_boss_round_seed(task, config):
        logger.debug(f"Boss-round seed {task.task_id}: finalisation held until the challenger is scored")
        return False
    training_statuses = await tournament_sql.get_training_status_for_task(str(task.task_id), config.psql_db)
    is_tournament_task = bool(training_statuses)

    if is_tournament_task and any(status not in ("success", "failure") for status in training_statuses.values()):
        logger.info(f"Task {task.task_id} still has non-terminal training rows; deferring final scoring")
        return False

    rows = await tasks_sql.get_task_evaluation_rows(task.task_id, config.psql_db)
    if is_tournament_task:
        successful_training_hotkeys = {hotkey for hotkey, status in training_statuses.items() if status == "success"}
        expected_rows = [row for row in rows if row["hotkey"] in successful_training_hotkeys]
        evaluation_hotkeys = {row["hotkey"] for row in expected_rows}

        if evaluation_hotkeys != successful_training_hotkeys:
            missing_hotkeys = sorted(successful_training_hotkeys - evaluation_hotkeys)
            logger.info(
                "Task %s evaluation coverage mismatch; deferring final scoring. missing=%s",
                task.task_id,
                missing_hotkeys,
            )
            return False
        extra_hotkeys = sorted({row["hotkey"] for row in rows} - successful_training_hotkeys)
        if extra_hotkeys:
            logger.info(
                "Task %s ignoring stale evaluation rows for non-successful training hotkeys: %s",
                task.task_id,
                extra_hotkeys,
            )
        rows = expected_rows

    if not rows:
        if is_tournament_task:
            task.status = TaskStatus.FAILURE
            add_context_tag("status", task.status.value)
            task.n_eval_attempts = (task.n_eval_attempts or 0) + 1
            await tasks_sql.update_task(task, config.psql_db)
            logger.info(f"Task {task.task_id} finalized as failure because no tournament evaluations were produced")
            return True

        logger.warning(f"No evaluation rows found for task {task.task_id}")
        return False

    statuses = [row["evaluation_status"] for row in rows]
    if any(status in ("pending", "evaluating") for status in statuses):
        return False
    if lifecycle_cst.EVALUATION_STATUS_INFRA_HELD in statuses:
        # Held after repeated evaluation errors that are not the miner's fault: never finalise around them.
        logger.info(f"Task {task.task_id} has evaluation rows held for infra errors; not finalising until re-queued")
        held_hotkeys = [row["hotkey"] for row in rows if row["evaluation_status"] == lifecycle_cst.EVALUATION_STATUS_INFRA_HELD]
        await remind_held_rows(task, held_hotkeys, config)
        return False

    successful_hotkeys = [row["hotkey"] for row in rows if row["evaluation_status"] == "success"]
    if is_tournament_task and task.task_type in QUANT_TASK_TYPES:
        await boss_seed_eval.alert_on_eval_set_mismatch(task, successful_hotkeys, config)
    if not successful_hotkeys:
        task.status = TaskStatus.FAILURE
        add_context_tag("status", task.status.value)
        task.n_eval_attempts = (task.n_eval_attempts or 0) + 1
        await tasks_sql.update_task(task, config.psql_db)
        logger.info(f"Task {task.task_id} finalized as failure because no evaluation succeeded")
        return True

    if task.task_type in QUANT_TASK_TYPES:
        finalised = await _score_quant_task(task, rows, successful_hotkeys, config)
        if finalised is not None:
            return finalised
    else:
        await finalize_task_scores_from_raw_losses(task, [row["hotkey"] for row in rows], config)

    if not successful_hotkeys:
        task.status = TaskStatus.FAILURE
        add_context_tag("status", task.status.value)
    else:
        task.status = TaskStatus.SUCCESS
        add_context_tag("status", task.status.value)
        failed_hotkeys = [row["hotkey"] for row in rows if row["evaluation_status"] == "failure"]
        if failed_hotkeys:
            logger.info(f"Task {task.task_id} succeeded with {len(failed_hotkeys)} failed hotkeys: {failed_hotkeys}")

    task.n_eval_attempts = (task.n_eval_attempts or 0) + 1
    await tasks_sql.update_task(task, config.psql_db)
    logger.info(f"Task {task.task_id} finalized as {task.status.value}")
    return True


async def _record_evaluation_error_not_the_miners(
    task: AnyTypeRawTask, hotkeys: list[str], error: BaseException, config: Config
) -> None:
    """An evaluation error that is not the miner's (evaluation_errors_are_never_the_miners): on a quant task an unattached
    boss-round seed retries at seed time and is then parked for the boss round (boss_seed_eval); any other row is
    re-queued, counted and eventually held (eval_infra_errors)."""
    if task.task_type in QUANT_TASK_TYPES and await boss_seed_eval.retry_seed_time_exception(task, hotkeys, error, config):
        return
    await record_infra_error(task, hotkeys, error, config)


async def _evaluate_and_update_hotkeys(task: AnyTypeRawTask, hotkeys: list[str], num_gpus: int, config: Config) -> None:
    assert task.task_id is not None

    try:
        eval_result = await evaluate_and_score_hotkeys(task, hotkeys, num_gpus, config)
        deferred_set = set(eval_result.deferred)
        not_evaluated_hotkeys = [h for h in hotkeys if h not in set(eval_result.evaluated) and h not in deferred_set]
        failed_set = set(eval_result.failed)
        failed_set.update(not_evaluated_hotkeys)
        success_hotkeys = [h for h in eval_result.evaluated if h not in failed_set and h not in deferred_set]

        await tasks_sql.update_task_evaluations_status(task.task_id, success_hotkeys, "success", config.psql_db)
        await tasks_sql.update_task_evaluations_status(
            task.task_id,
            list(failed_set),
            "failure",
            config.psql_db,
        )
        # The boss's entry on an unattached boss-round seed: an evaluation error is retried (never scored) and a stored
        # result missing its same-SKU reference is re-evaluated now, not in the boss round.
        if task.task_type in QUANT_TASK_TYPES:
            await boss_seed_eval.settle_seed_time_evaluation(task, sorted(eval_result.failed), not_evaluated_hotkeys, config)
        if deferred_set:
            logger.info(
                f"Evaluation deferred for task {task.task_id} hotkeys={sorted(deferred_set)} — "
                "resetting to pending for next-cycle retry"
            )
            await tasks_sql.update_task_evaluations_status(task.task_id, list(deferred_set), "pending", config.psql_db)
            await tasks_sql.clear_task_evaluation_deployments(task.task_id, list(deferred_set), config.psql_db)
    except PvPIncompleteError as e:
        # Tournament work may still be running in the background for pairs/miners
        # that already got GPUs. Only mark rows pending so the next cycle can
        # launch capacity-deferred units without waiting for those siblings.
        logger.info(f"PvP eval incomplete for task {task.task_id}: {e} — resetting to pending for retry")
        await tasks_sql.update_task_evaluations_status(task.task_id, hotkeys, "pending", config.psql_db)
    except EvaluationRetryableError as e:
        if evaluation_errors_are_never_the_miners(task) and not isinstance(e, EvaluationCapacityUnavailable):
            # EvaluationInfraError, a pod that never became ready (otherwise a crash-looping evaluator would start a paid pod
            # every cycle forever), or a backend's own retryable failure (a deployment whose deletion it cannot verify).
            # The counted path also clears the rows' GPU count, so the next attempt launches a fresh deployment.
            await _record_evaluation_error_not_the_miners(task, hotkeys, e, config)
            return
        # Waiting for a GPU is the queue, not an error: re-queued, never counted.
        logger.info(f"Evaluation retryable for task {task.task_id}: {e} — resetting to pending for retry")
        await tasks_sql.update_task_evaluations_status(task.task_id, hotkeys, "pending", config.psql_db)
        await tasks_sql.clear_task_evaluation_deployments(task.task_id, hotkeys, config.psql_db)
    except Exception as e:
        logger.error(f"Error evaluating pending pairs for task {task.task_id}: {e}", exc_info=True)
        if evaluation_errors_are_never_the_miners(task):
            # Miner faults come back as results, never as exceptions: whatever escaped is infrastructure or our code.
            await _record_evaluation_error_not_the_miners(task, hotkeys, e, config)
            return
        await notify_evaluation_exception(
            config,
            task_id=str(task.task_id),
            task_type=task.task_type,
            context="Task evaluation exception",
            error=e,
            hotkeys=hotkeys,
            deployment_ids=await task_deployment_ids_for_hotkeys(task.task_id, config, hotkeys),
        )
        await tasks_sql.update_task_evaluations_status(task.task_id, hotkeys, "failure", config.psql_db)
        await tasks_sql.clear_task_evaluation_deployments(task.task_id, hotkeys, config.psql_db)


async def _evaluate_pending_pairs_for_task(
    task: AnyTypeRawTask,
    num_gpus: int,
    config: Config,
    active_evaluation_jobs: dict[tuple[str, str], asyncio.Task] | None = None,
):
    assert task.task_id is not None

    # A GRPO task scored within its batch must evaluate all repos in one pass so normalize_rewards_and_compute_loss can
    # cross-normalize raw rewards before writing eval_loss. A GRPO task scored per model (is_absolutely_scored_grpo),
    # instruct, DPO and image stay per-hotkey: each row is evaluated as soon as it trains, so the boss's entry on a text seed
    # is scored at seed time and each miner's when its own training ends.
    batch_together = task.task_type == TaskType.GRPOTASK and not is_absolutely_scored_grpo(task)
    if batch_together:
        training_statuses = await tournament_sql.get_training_status_for_task(str(task.task_id), config.psql_db)
        if training_statuses and any(status not in ("success", "failure") for status in training_statuses.values()):
            logger.info(f"Task {task.task_id} still has non-terminal training rows; deferring batch evaluation")
            return

    pending_rows = await tasks_sql.get_task_evaluations_by_status(task.task_id, "pending", config.psql_db)
    evaluating_rows = await tasks_sql.get_task_evaluations_by_status(task.task_id, "evaluating", config.psql_db)
    if not pending_rows and not evaluating_rows:
        finalized = await _finalize_task_status_from_evaluations(task, config)
        if finalized:
            await _cleanup_basilica_deployments_if_no_active_evaluations(config)
        return

    pending_hotkeys = [row["hotkey"] for row in pending_rows]
    evaluating_hotkeys = [row["hotkey"] for row in evaluating_rows]
    all_hotkeys = list(dict.fromkeys(pending_hotkeys + evaluating_hotkeys))

    hotkey_batches = [all_hotkeys] if batch_together else [[hotkey] for hotkey in all_hotkeys]
    pending_evaluations = []
    for hotkeys in hotkey_batches:
        job_key = (str(task.task_id), "__batch__" if batch_together else hotkeys[0])
        if active_evaluation_jobs is not None and job_key in active_evaluation_jobs:
            continue

        hotkeys = [hotkey for hotkey in hotkeys if not (hotkey in pending_hotkeys and requeue_backing_off(task.task_id, hotkey))]
        if not hotkeys:
            continue

        pending_batch = [hotkey for hotkey in hotkeys if hotkey in pending_hotkeys]
        if pending_batch:
            await tasks_sql.update_task_evaluations_status(task.task_id, pending_batch, "evaluating", config.psql_db)

        evaluation = _evaluate_and_update_hotkeys(task, hotkeys, num_gpus, config)
        if active_evaluation_jobs is not None:
            # Fire-and-forget so processing_task_ids is released and the next
            # cycle can start capacity-deferred hotkeys without waiting for
            # in-flight GPU jobs from this pass.
            job = asyncio.create_task(evaluation)
            active_evaluation_jobs[job_key] = job
            job.add_done_callback(lambda _done, key=job_key: active_evaluation_jobs.pop(key, None))
        else:
            pending_evaluations.append(evaluation)

    if pending_evaluations:
        await asyncio.gather(*pending_evaluations)

    finalized = await _finalize_task_status_from_evaluations(task, config)
    if finalized:
        await _cleanup_basilica_deployments_if_no_active_evaluations(config)


async def _cleanup_basilica_deployments_if_no_active_evaluations(config: Config) -> None:
    # Never infer account-wide ownership from one table/status. Pending work,
    # PvP pairs, individual environment evals, and restart-resumed deployments
    # all live outside evaluations.status='evaluating'. Reconcile explicit owners.
    await reconcile_eval_deployments(config.psql_db)


async def _move_back_to_looking_for_nodes(task: AnyTypeRawTask, config: Config):
    logger.info("Moving back from delay to looking for nodes")
    task.status = TaskStatus.LOOKING_FOR_NODES
    add_context_tag("status", task.status.value)
    await tasks_sql.update_task(task, config.psql_db)


async def _handle_delayed_tasks(config: Config):
    finished_delay_tasks = await tasks_sql.get_tasks_with_status(
        TaskStatus.DELAYED, psql_db=config.psql_db, tournament_filter="exclude"
    )
    logger.info(f"We have {len(finished_delay_tasks)} that we're ready to offer to miners again")
    await asyncio.gather(*[_move_back_to_looking_for_nodes(task, config) for task in finished_delay_tasks])


async def _recover_evaluating_tasks(config: Config):
    stopped_mid_evaluation = await tasks_sql.get_tasks_with_status(
        TaskStatus.EVALUATING, psql_db=config.psql_db, tournament_filter="exclude", benchmark_filter="include"
    )
    logger.info(f"Recovering {len(stopped_mid_evaluation)} evaluating tasks by resetting in-progress rows to pending")
    for task in stopped_mid_evaluation:
        if task.task_id is None:
            continue
        if task.task_type == TaskType.GRPOTASK:
            logger.info(f"Resetting all GRPO evaluation rows to pending for task {task.task_id}")
            await tasks_sql.reset_all_task_evaluations_to_pending(task.task_id, config.psql_db)
        else:
            await tasks_sql.reset_task_evaluations_to_pending(task.task_id, config.psql_db)


async def _move_back_to_pending_status(task, config):
    task.status = TaskStatus.PENDING
    add_context_tag("status", task.status.value)
    await tasks_sql.update_task(task, config.psql_db)


async def _move_any_prep_data_to_pending(config):
    stopped_in_prep = await tasks_sql.get_tasks_with_status(TaskStatus.PREPARING_DATA, psql_db=config.psql_db)
    await asyncio.gather(*[_move_back_to_pending_status(task, config) for task in stopped_in_prep])


async def process_pending_tasks(config: Config) -> None:
    await _move_any_prep_data_to_pending(config)
    while True:
        try:
            await _processing_pending_tasks(config)
            await _find_miners_for_task(config)
            await _handle_delayed_tasks(config)
            await asyncio.sleep(30)
        except Exception as e:
            logger.info(f"There was a problem in processing: {e}")
            await asyncio.sleep(30)


async def cleanup_model_cache_loop(psql_db: PSQLDB):
    """Clean up model cache when it exceeds size limit."""
    while True:
        try:
            logger.info("Cleaning up model cache")
            training_tasks = await tasks_sql.get_tasks_with_status(
                TaskStatus.TRAINING, psql_db=psql_db, benchmark_filter="include"
            )
            evaluating_tasks = await tasks_sql.get_tasks_with_status(
                TaskStatus.EVALUATING, psql_db=psql_db, benchmark_filter="include"
            )
            preevaluation_tasks = await tasks_sql.get_tasks_with_status(
                TaskStatus.PREEVALUATION, psql_db=psql_db, benchmark_filter="include"
            )
            protected_models = set()
            for task in evaluating_tasks + preevaluation_tasks + training_tasks:
                if task.model_id:
                    protected_models.add(str(task.model_id))

            cache_stats = await tasks_sql.get_model_cache_stats(
                psql_db, tau_days=cache_cst.CACHE_TAU_DAYS, max_lookup_days=cache_cst.CACHE_MAX_LOOKUP_DAYS
            )

            # Set cache score to infinity for protected models to prevent deletion
            logger.info(f"Protected models: {protected_models}")
            for model_id in protected_models:
                if model_id not in cache_stats:
                    cache_stats[model_id] = {"cache_score": float("inf")}
                else:
                    cache_stats[model_id]["cache_score"] = float("inf")

            manage_models_cache(cache_stats, cache_cst.MAX_CACHE_SIZE_BYTES)
        except Exception as e:
            logger.error(f"Error in cache cleanup: {e}", exc_info=True)
        finally:
            await asyncio.sleep(cache_cst.CACHE_CLEANUP_INTERVAL)


async def _get_tasks_ready_for_evaluation(config: Config) -> list[RawTask]:
    tasks_by_id: dict[str, RawTask] = {}

    evaluating_tasks = await tasks_sql.get_tasks_with_status(
        TaskStatus.EVALUATING, psql_db=config.psql_db, tournament_filter="all", benchmark_filter="include"
    )
    for task in evaluating_tasks:
        tasks_by_id[str(task.task_id)] = task

    tournament_task_ids = await tasks_sql.get_task_ids_with_evaluation_statuses(
        ["pending", "evaluating"],
        config.psql_db,
        task_statuses=[TaskStatus.TRAINING.value, TaskStatus.EVALUATING.value],
        tournament_only=True,
    )
    for task_id in tournament_task_ids:
        task = await tasks_sql.get_task(task_id, config.psql_db)
        if task and await _seed_evaluation_deferred(task, config):
            continue
        if task:
            tasks_by_id[str(task.task_id)] = task

    completed_training_task_ids = await tournament_sql.get_tasks_with_all_training_completed(config.psql_db)
    for task_id in completed_training_task_ids:
        task = await tasks_sql.get_task(task_id, config.psql_db)
        if task and not await _held_boss_round_seed(task, config):
            tasks_by_id[str(task.task_id)] = task

    return list(tasks_by_id.values())


async def evaluate_tasks_loop(config: Config):
    processing_task_ids: set[str] = set()
    active_evaluation_jobs: dict[tuple[str, str], asyncio.Task] = {}
    last_reconcile_at = 0.0

    while True:
        try:
            now = time.monotonic()
            if now - last_reconcile_at >= lifecycle_cst.EVAL_RECONCILE_INTERVAL_SECONDS:
                last_reconcile_at = now
                try:
                    await reconcile_eval_deployments(config.psql_db)
                except Exception as e:
                    logger.error(f"eval deployment reconcile failed: {e!r}", exc_info=True)

            await _seed_task_evaluations_for_evaluation(config)

            evaluating_tasks = await _get_tasks_ready_for_evaluation(config)
            if evaluating_tasks:
                logger.info(f"Found {len(evaluating_tasks)} tasks ready for evaluation work")
                for task in evaluating_tasks:
                    if task.task_id not in processing_task_ids:
                        processing_task_ids.add(task.task_id)
                        asyncio.create_task(
                            _run_and_cleanup(
                                task,
                                processing_task_ids,
                                active_evaluation_jobs,
                                config,
                            )
                        )
            else:
                logger.info("No tasks ready for evaluation - waiting 30 seconds")
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.error(f"evaluate_tasks_loop iteration failed: {e!r}", exc_info=True)
        await asyncio.sleep(30)


async def _run_and_cleanup(
    task: RawTask,
    processing_task_ids: set[str],
    active_evaluation_jobs: dict[tuple[str, str], asyncio.Task],
    config: Config,
):
    try:
        num_gpus = compute_required_gpus(task)
        await _evaluate_pending_pairs_for_task(
            task,
            num_gpus,
            config,
            active_evaluation_jobs,
        )
    except Exception as e:
        logger.error(f"Error evaluating task {task.task_id}: {e}", exc_info=True)
    finally:
        processing_task_ids.discard(task.task_id)


def compute_required_gpus(task: RawTask) -> int:
    """GPUs one evaluation deployment of the task gets, and reserves against EVAL_MAX_GPUS. A GRPO task scored per
    model and an Affine compression task (scored on graded generations by the quant evaluator's grade mode) always get
    GRPO_EVAL_GPU_COUNT: their evaluators run one engine per GPU, data parallel."""
    if is_absolutely_scored_grpo(task) or is_affine_quant_task(task):
        return vcst.GRPO_EVAL_GPU_COUNT
    model = task.model_id
    num_params = task.model_params_count
    if not num_params:
        num_params = get_model_num_params(model)
    if not num_params:
        return 1
    if task.task_type == TaskType.DPOTASK:
        num_params = num_params * 2
    elif task.task_type == TaskType.GRPOTASK:
        num_params = num_params * 3
    elif task.task_type == TaskType.ENVIRONMENTTASK:
        num_params = num_params * 3

    if num_params < lifecycle_cst.MODEL_SIZE_REQUIRING_2_GPUS:
        return 1
    elif num_params < lifecycle_cst.MODEL_SIZE_REQUIRING_4_GPUS:
        return 2
    else:
        return 4


async def process_completed_tasks(config: Config) -> None:
    await _recover_evaluating_tasks(config)

    await asyncio.gather(evaluate_tasks_loop(config), cleanup_model_cache_loop(config.psql_db))

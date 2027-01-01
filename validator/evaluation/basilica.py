import asyncio
import datetime
import logging
import random
import time
import uuid
from dataclasses import dataclass
from typing import Awaitable
from typing import Callable
from urllib.parse import urlparse
from uuid import UUID

import basilica
import requests

import validator.evaluation.constants as vcst
from core.logging import get_environment_logger
from core.logging import get_logger
from core.logging import update_environment_logger_labels
from validator.db.database import PSQLDB
from validator.db.sql import gpu_costs as gpu_costs_sql
from validator.db.sql import tasks as tasks_sql
from validator.evaluation.basilica_deployments import EVAL_RESULT_STATUS_PATH
from validator.evaluation.basilica_deployments import deployment_is_healthy
from validator.evaluation.db_utils import persist_deployment_ids_for_repo
from validator.evaluation.errors import DeploymentNotReadyError
from validator.evaluation.errors import EvaluationCapacityUnavailable
from validator.evaluation.errors import EvaluationInfraError
from validator.evaluation.errors import EvaluationRetryableError
from validator.evaluation.errors import as_infra_error
from validator.evaluation.errors import describe_error
from validator.evaluation.evaluation_logging import _log_eval_step
from validator.evaluation.evaluation_logging import log_basilica_logs_block


logger = get_logger(__name__)
_EVAL_DB_WRITE_SEMAPHORE = asyncio.Semaphore(vcst.EVAL_DB_MAX_CONCURRENT_WRITES)
_BASILICA_CREATE_LOCK = asyncio.Lock()
_LAST_BASILICA_CREATE_AT = 0.0


def _deployment_url(deployment) -> str | None:
    return getattr(deployment, "url", None)


def _looks_like_url(value: str | None) -> bool:
    return bool(value and (value.startswith("http://") or value.startswith("https://")))


def _is_deployment_not_found_error(error: Exception) -> bool:
    message = str(error).lower()
    return "not found" in message and "deployment" in message


def _deployment_value_hints(value: str | None) -> list[str]:
    if not isinstance(value, str) or not value:
        return []
    hints = [value]
    if _looks_like_url(value):
        parsed = urlparse(value)
        if parsed.hostname:
            hints.append(parsed.hostname)
            hints.append(parsed.hostname.split(".", 1)[0])
    return hints


def _deployment_id_hints(deployment) -> list[str]:
    hints: list[str] = []
    for attr in ("name", "id", "url"):
        hints.extend(_deployment_value_hints(getattr(deployment, attr, None)))
    return hints


async def _resolve_verified_deployment_name(client, deployment, expected_name: str) -> str:
    """Resolve the stable Basilica instance name, never a URL.

    A create response's non-URL ``name`` is the authoritative instance name.
    Listing is only a compatibility fallback for older wrappers that returned a
    URL in that field.
    """
    returned_name = getattr(deployment, "name", None)
    if isinstance(returned_name, str) and returned_name and not _looks_like_url(returned_name):
        return returned_name

    deployments = await asyncio.to_thread(client.list)
    by_name = {getattr(dep, "name", None): dep for dep in deployments if getattr(dep, "name", None)}
    if expected_name in by_name:
        return expected_name

    hints = set(_deployment_id_hints(deployment))
    matches = [dep for dep in deployments if any(getattr(dep, attr, None) in hints for attr in ("name", "id", "url"))]
    verified_names = {
        getattr(dep, "name", None)
        for dep in matches
        if isinstance(getattr(dep, "name", None), str) and not _looks_like_url(getattr(dep, "name", None))
    }
    if len(verified_names) == 1:
        return next(iter(verified_names))

    raise DeploymentNotReadyError(f"Could not verify Basilica deployment name for expected deployment {expected_name}")


@dataclass
class _BasilicaEvalContext:
    repo: str
    eval_logger: logging.Logger
    deleted_deployment_names: set[str]
    log_eval_step: Callable[..., None]
    requeue_infra_errors: bool = False
    # False (the Cascade side tournament's shards): no wall-clock limit on the eval. The deployment gets no TTL or max
    # duration and its result is polled for as long as it answers; only consecutive failed polls or its end stop it.
    time_limit: bool = True


async def _db_call_with_retry(coro_factory, op_name: str, eval_logger: logging.Logger, repo: str):
    last_exc = None
    for attempt in range(1, vcst.EVAL_DB_RETRY_ATTEMPTS + 1):
        try:
            return await coro_factory()
        except Exception as exc:
            if getattr(exc, "no_db_retry", False):  # e.g. SideEvalShardRowGone: a retry cannot succeed
                raise
            last_exc = exc
            delay = vcst.EVAL_DB_RETRY_BASE_DELAY_SECONDS * (2 ** (attempt - 1))
            jitter = random.uniform(0.0, 0.3)
            if attempt < vcst.EVAL_DB_RETRY_ATTEMPTS:
                eval_logger.warning(
                    f"[{repo}] DB op '{op_name}' failed attempt {attempt}/{vcst.EVAL_DB_RETRY_ATTEMPTS}: {exc}; "
                    f"retrying in {delay + jitter:.2f}s"
                )
                await asyncio.sleep(delay + jitter)
            else:
                eval_logger.error(f"[{repo}] DB op '{op_name}' failed after {vcst.EVAL_DB_RETRY_ATTEMPTS} attempts: {exc}")
    raise last_exc


def _evaluation_cost_run_key(task_id: UUID, deployment_name: str) -> str:
    return f"evaluation:{task_id}:{deployment_name}"


async def _start_evaluation_cost_run(
    *,
    task_id: UUID | None,
    psql_db: PSQLDB | None,
    deployment_name: str,
    gpu_count: int,
    ctx: _BasilicaEvalContext,
    backend: str = "basilica",
    gpu_type: str = "A100",
) -> str | None:
    if task_id is None or psql_db is None or gpu_count <= 0:
        return None

    run_key = _evaluation_cost_run_key(task_id, deployment_name)
    run_id = uuid.uuid4()
    try:
        await _db_call_with_retry(
            lambda: gpu_costs_sql.start_cost_run(
                run_key=run_key,
                task_id=str(task_id),
                category="evaluation",
                gpu_type=gpu_type,
                gpu_count=gpu_count,
                psql_db=psql_db,
                run_id=run_id,
                metadata={
                    "deployment_name": deployment_name,
                    "repo": ctx.repo,
                    "backend": backend,
                    "gpu_type": gpu_type,
                },
            ),
            "start_evaluation_cost_run",
            ctx.eval_logger,
            ctx.repo,
        )
    except Exception as exc:
        # Accounting must never block a deployment that has already reserved capacity.
        ctx.eval_logger.error(f"[{ctx.repo}] failed to start evaluation GPU cost run {run_key}: {exc}")
        return None
    return run_key


async def _finish_evaluation_cost_run(
    *,
    run_key: str | None,
    success: bool,
    psql_db: PSQLDB | None,
    ctx: _BasilicaEvalContext,
) -> None:
    if run_key is None or psql_db is None:
        return
    try:
        await _db_call_with_retry(
            lambda: gpu_costs_sql.finish_cost_run(
                run_key=run_key,
                success=success,
                psql_db=psql_db,
            ),
            "finish_evaluation_cost_run",
            ctx.eval_logger,
            ctx.repo,
        )
    except Exception as exc:
        # Cost telemetry must not turn a completed evaluation into a retry and launch another GPU pod.
        ctx.eval_logger.error(f"[{ctx.repo}] failed to finalize evaluation GPU cost run {run_key}: {exc}")


async def _poll_basilica_result(
    deployment,
    repo: str,
    eval_logger: logging.Logger,
    poll_interval_seconds: int = vcst.EVAL_BASILICA_POLL_INTERVAL_SECONDS,
    max_poll_seconds: int | None = vcst.EVAL_BASILICA_MAX_POLL_SECONDS,
) -> dict | str:
    """Poll Basilica /result endpoint. Handles status: completed, failed, running, in_progress. max_poll_seconds None:
    no limit, polled until a result, a failure or EVAL_BASILICA_MAX_CONSECUTIVE_POLL_FAILURES failed polls in a row."""
    started_monotonic = time.monotonic()
    deadline = None if max_poll_seconds is None else started_monotonic + max_poll_seconds
    next_poll_at = started_monotonic
    deployment_name = getattr(deployment, "name", "unknown")
    consecutive_failures = 0
    while deadline is None or time.monotonic() < deadline:
        now = time.monotonic()
        if now < next_poll_at:
            await asyncio.sleep(next_poll_at - now)
        poll_failed = False
        try:
            await asyncio.to_thread(log_basilica_logs_block, eval_logger, repo, deployment_name, deployment)
            response = await asyncio.to_thread(
                requests.get,
                f"{deployment.url}{EVAL_RESULT_STATUS_PATH}",
                timeout=30,
            )
            if response.status_code == 200:
                payload = response.json()
                status = payload.get("status")
                if status == "completed":
                    result = payload.get("result")
                    if isinstance(result, dict):
                        eval_logger.info(f"[{repo}] Poll successful. Evaluation completed and result payload received.")
                        return result
                    return f"Completed but result payload invalid: {result}"
                if status == "failed":
                    return payload.get("error", "Basilica eval reported failure")
                eval_logger.info(f"[{repo}] Poll ping: status={status}.")
            else:
                poll_failed = True
                eval_logger.warning(f"[{repo}] poll got HTTP {response.status_code} from {deployment_name}")
        except Exception as e:
            poll_failed = True
            eval_logger.error(f"[{repo}] error polling Basilica result: {e}", exc_info=True)

        if poll_failed:
            consecutive_failures += 1
            if consecutive_failures >= vcst.EVAL_BASILICA_MAX_CONSECUTIVE_POLL_FAILURES:
                return f"Deployment {deployment_name} appears dead: {consecutive_failures} consecutive failed polls"
            next_poll_at += vcst.EVAL_BASILICA_FAILED_POLL_RECHECK_SECONDS
            continue

        consecutive_failures = 0
        eval_logger.info(
            f"[{repo}] result not ready yet (status may be running/in_progress), polling again in {poll_interval_seconds}s..."
        )
        next_poll_at += poll_interval_seconds
    return f"Timed out waiting for result after {max_poll_seconds}s"


async def _deployment_exists(client, deployment_name: str) -> bool:
    deployments = await asyncio.to_thread(client.list)
    return any(getattr(dep, "name", None) == deployment_name for dep in deployments)


async def _get_deployment_by_name(client, deployment_name: str):
    deployments = await asyncio.to_thread(client.list)
    for deployment in deployments:
        if deployment_name in {
            getattr(deployment, "name", None),
            getattr(deployment, "friendly_name", None),
        }:
            return deployment
    return None


async def _create_basilica_deployment(client, deploy_kwargs: dict):
    """Create remotely and return immediately, without SDK readiness waiting."""

    create_kwargs = dict(deploy_kwargs)
    create_kwargs.pop("timeout", None)
    name = create_kwargs.pop("name")
    source = create_kwargs.pop("source", None)
    pip_packages = create_kwargs.pop("pip_packages", None)
    # Basilica FUSE/R2 storage (`storage=True` / PersistentStorageSpec.enabled)
    # adds a storage_sync startup phase and slows large HF downloads. Evals are
    # ephemeral and already write caches to local disk, so always disable it.
    create_kwargs.pop("storage", None)

    command = None
    if source is not None:
        packager = basilica.SourcePackager.from_function(source) if callable(source) else basilica.SourcePackager(source)
        command = packager.build_command(pip_packages=pip_packages)

    create_deployment = getattr(client, "create_deployment_async", None)
    if create_deployment is None:
        raise RuntimeError("Basilica SDK does not expose create_deployment_async()")

    global _LAST_BASILICA_CREATE_AT
    async with _BASILICA_CREATE_LOCK:
        wait_seconds = max(
            0.0,
            vcst.EVAL_BASILICA_CREATE_SPACING_SECONDS - (time.monotonic() - _LAST_BASILICA_CREATE_AT),
        )
        if wait_seconds:
            logger.info("Spacing Basilica deployment creation by %.2fs", wait_seconds)
            await asyncio.sleep(wait_seconds)
        _LAST_BASILICA_CREATE_AT = time.monotonic()

    response = await create_deployment(
        instance_name=name,
        command=command,
        storage=None,
        **create_kwargs,
    )
    return await client.get_async(response.instance_name)


async def _wait_for_deployment_ready(client, deployment, deployment_name: str, timeout_seconds: int):
    deadline = time.monotonic() + timeout_seconds
    current_deployment = deployment
    while time.monotonic() < deadline:
        if current_deployment is not None and deployment_is_healthy(current_deployment):
            return current_deployment
        refreshed = await _get_deployment_by_name(client, deployment_name)
        if refreshed is not None:
            current_deployment = refreshed
        await asyncio.sleep(5)
    return None


def _resume_readiness_wait_seconds(deployment) -> int:
    state = str(getattr(deployment, "state", "")).lower()
    if state not in {"pending", "provisioning"}:
        return vcst.EVAL_RESUME_HEALTH_GRACE_SECONDS

    created_at = getattr(deployment, "created_at", None)
    if isinstance(created_at, str):
        try:
            created_at = datetime.datetime.fromisoformat(created_at.replace("Z", "+00:00"))
        except ValueError:
            created_at = None
    if not isinstance(created_at, datetime.datetime):
        return vcst.EVAL_RESUME_HEALTH_GRACE_SECONDS
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=datetime.timezone.utc)

    age_seconds = max(
        0.0,
        (datetime.datetime.now(datetime.timezone.utc) - created_at).total_seconds(),
    )
    return max(0, int(vcst.EVAL_DEPLOYMENT_READY_TIMEOUT_SECONDS - age_seconds))


async def _deploy_with_readiness_timeout(
    *,
    ctx: _BasilicaEvalContext,
    client,
    deployment_name: str,
    deploy_kwargs: dict,
    on_verified_deployment_name: Callable[[str], Awaitable[None]] | None = None,
):
    timeout_seconds = vcst.EVAL_DEPLOYMENT_READY_TIMEOUT_SECONDS
    deployment = None
    resolved_deployment_name = deployment_name
    persisted_deployment_names: set[str] = set()

    async def persist_once(verified_deployment_name: str) -> None:
        if on_verified_deployment_name is None or verified_deployment_name in persisted_deployment_names:
            return
        await on_verified_deployment_name(verified_deployment_name)
        persisted_deployment_names.add(verified_deployment_name)

    try:
        try:
            deployment = await _create_basilica_deployment(client, deploy_kwargs)
        except Exception:
            deployment = await _get_deployment_by_name(client, deployment_name)
            if deployment is None:
                raise

        resolved_deployment_name = await _resolve_verified_deployment_name(client, deployment, deployment_name)
        if resolved_deployment_name != deployment_name:
            ctx.eval_logger.warning(
                "[%s] Basilica deployment-name mismatch: requested=%s returned=%s; "
                "persisting returned instance name as authoritative",
                ctx.repo,
                deployment_name,
                resolved_deployment_name,
            )
            ctx.log_eval_step(
                "deployment_name_mismatch",
                requested_deployment=deployment_name,
                deployment=resolved_deployment_name,
            )
        await persist_once(resolved_deployment_name)
        ready_deployment = await _wait_for_deployment_ready(
            client,
            deployment,
            resolved_deployment_name,
            timeout_seconds,
        )
        if ready_deployment is not None:
            return ready_deployment, resolved_deployment_name
        deployment_name = resolved_deployment_name
    except asyncio.TimeoutError as exc:
        ctx.log_eval_step("deploy_ready_timeout", deployment=deployment_name, timeout_seconds=timeout_seconds)
        existing = deployment or await _get_deployment_by_name(client, deployment_name)
        if existing is not None:
            # Stamp first so a failed delete leaves a row the reconciler can find; a stamp that fails (the row was
            # dropped) must not skip the delete.
            stamp_exc = None
            try:
                await persist_once(deployment_name)
            except Exception as stamp_error:
                stamp_exc = stamp_error
            deleted = await _delete_eval_deployment(ctx, client, existing, deployment_name, "deploy_ready_timeout")
            if not deleted:
                raise EvaluationRetryableError(f"Failed to verify deletion for not-ready deployment {deployment_name}") from exc
            if stamp_exc is not None:
                raise stamp_exc from exc
        raise DeploymentNotReadyError(f"Deployment {deployment_name} was not ready within {timeout_seconds}s") from exc
    except DeploymentNotReadyError:
        existing = deployment or await _get_deployment_by_name(client, deployment_name)
        if existing is not None:
            deleted = await _delete_eval_deployment(ctx, client, existing, deployment_name, "deploy_name_unverified")
            if not deleted:
                raise EvaluationRetryableError(f"Failed to verify deletion for unverified deployment {deployment_name}")
        raise
    except asyncio.CancelledError:
        if deployment is not None and resolved_deployment_name not in persisted_deployment_names:
            if on_verified_deployment_name is None:
                await _delete_eval_deployment(
                    ctx,
                    client,
                    deployment,
                    resolved_deployment_name,
                    "cancelled_before_persist",
                )
            else:
                try:
                    await asyncio.shield(persist_once(resolved_deployment_name))
                except Exception:
                    await _delete_eval_deployment(
                        ctx,
                        client,
                        deployment,
                        resolved_deployment_name,
                        "cancelled_before_persist",
                    )
        raise
    except Exception as exc:
        if deployment is not None:
            deleted = await _delete_eval_deployment(
                ctx,
                client,
                deployment,
                resolved_deployment_name,
                "create_or_persist_failed",
            )
            if not deleted:
                raise EvaluationRetryableError(f"Failed to persist or delete deployment {resolved_deployment_name}") from exc
        raise

    existing = deployment or await _get_deployment_by_name(client, deployment_name)
    if existing is not None:
        await persist_once(deployment_name)
        deleted = await _delete_eval_deployment(ctx, client, existing, deployment_name, "not_ready_timeout")
        if not deleted:
            raise EvaluationRetryableError(f"Failed to verify deletion for not-ready deployment {deployment_name}")
    raise DeploymentNotReadyError(f"Deployment {deployment_name} was not ready within {timeout_seconds}s")


async def _delete_terminal_deployment(
    *,
    client,
    deployment,
    deployment_name: str,
    reason: str,
    repo: str,
    eval_logger: logging.Logger,
    deleted_deployment_names: set[str],
    log_eval_step: Callable[..., None],
    max_attempts: int = 3,
) -> bool:
    if deployment_name in deleted_deployment_names:
        log_eval_step("delete_skipped", deployment=deployment_name, reason=reason)
        return True
    try:
        log_eval_step("fetch_logs_terminal_start", deployment=deployment_name, reason=reason)
        await asyncio.to_thread(log_basilica_logs_block, eval_logger, repo, deployment_name, deployment)
        log_eval_step("fetch_logs_terminal_done", deployment=deployment_name, reason=reason)
    except Exception as e:
        eval_logger.warning(f"[{repo}] failed to fetch terminal Basilica logs for deployment {deployment_name}: {e}")
        log_eval_step("fetch_logs_terminal_failed", deployment=deployment_name, reason=reason, error=e)

    last_error = None
    for delete_attempt in range(1, max_attempts + 1):
        try:
            attempt = f"{delete_attempt}/{max_attempts}"
            log_eval_step("delete_start", deployment=deployment_name, reason=reason, attempt=attempt)
            await asyncio.to_thread(deployment.delete)
            log_eval_step("delete_verify", deployment=deployment_name, reason=reason, attempt=attempt)
            if not await _deployment_exists(client, deployment_name):
                deleted_deployment_names.add(deployment_name)
                log_eval_step("delete_done", deployment=deployment_name, reason=reason, attempt=attempt)
                return True
            log_eval_step("delete_still_exists", deployment=deployment_name, reason=reason, attempt=attempt)
        except Exception as e:
            if _is_deployment_not_found_error(e):
                deleted_deployment_names.add(deployment_name)
                log_eval_step("delete_already_gone", deployment=deployment_name, reason=reason, attempt=attempt)
                return True
            last_error = e
            eval_logger.warning(
                f"[{repo}] failed to delete terminal deployment {deployment_name} "
                f"({reason}) attempt {delete_attempt}/{max_attempts}: {e}"
            )
            log_eval_step("delete_failed_attempt", deployment=deployment_name, reason=reason, attempt=attempt, error=e)
        if delete_attempt < max_attempts:
            await asyncio.sleep(1)
    log_eval_step("delete_failed", deployment=deployment_name, reason=reason, error=last_error)
    return False


async def _delete_eval_deployment(
    ctx: _BasilicaEvalContext,
    client,
    deployment,
    deployment_name: str,
    reason: str,
) -> bool:
    return await _delete_terminal_deployment(
        client=client,
        deployment=deployment,
        deployment_name=deployment_name,
        reason=reason,
        repo=ctx.repo,
        eval_logger=ctx.eval_logger,
        deleted_deployment_names=ctx.deleted_deployment_names,
        log_eval_step=ctx.log_eval_step,
    )


async def _release_reserved_gpus(
    *,
    task_id: UUID | None,
    psql_db: PSQLDB | None,
    hotkeys: list[str],
    deployment_name: str | None,
    ctx: _BasilicaEvalContext,
) -> None:
    if task_id is None or psql_db is None or not hotkeys:
        return
    await _db_call_with_retry(
        lambda: tasks_sql.release_evaluation_gpu_reservation(task_id, hotkeys, deployment_name, psql_db),
        "release_evaluation_gpu_reservation",
        ctx.eval_logger,
        ctx.repo,
    )


async def _get_healthy_existing_basilica_deployment(
    *,
    existing_deployment_name: str,
    ctx: _BasilicaEvalContext,
):
    try:
        ctx.log_eval_step("resume_lookup_start", deployment=existing_deployment_name)
        client = basilica.BasilicaClient()
        deployments = await asyncio.to_thread(client.list)
        by_name = {getattr(dep, "name", None): dep for dep in deployments}
        deployment = by_name.get(existing_deployment_name)
        if deployment is None:
            ctx.eval_logger.warning(f"[{ctx.repo}] resume: deployment {existing_deployment_name} not found, redeploying")
            ctx.log_eval_step("resume_lookup_missing", deployment=existing_deployment_name)
            return None

        if not deployment_is_healthy(deployment):
            resume_wait_seconds = _resume_readiness_wait_seconds(deployment)
            ctx.eval_logger.warning(
                f"[{ctx.repo}] resume: deployment {existing_deployment_name} is not healthy yet; "
                f"state={getattr(deployment, 'state', 'unknown')}; "
                f"waiting {resume_wait_seconds}s before cleanup"
            )
            recovered = (
                await _wait_for_deployment_ready(
                    client,
                    deployment,
                    existing_deployment_name,
                    resume_wait_seconds,
                )
                if resume_wait_seconds > 0
                else None
            )
            if recovered is not None:
                deployment = recovered
            else:
                ctx.eval_logger.warning(
                    f"[{ctx.repo}] resume: deployment {existing_deployment_name} remained unhealthy, redeploying"
                )
                deleted = await _delete_eval_deployment(ctx, client, deployment, existing_deployment_name, "resume_unhealthy")
                if not deleted:
                    raise EvaluationRetryableError(
                        f"Failed to verify deletion for unhealthy deployment {existing_deployment_name}"
                    )
                return None

        ctx.eval_logger.info(f"[{ctx.repo}] resuming polling deployment {existing_deployment_name}")
        ctx.log_eval_step("resume_lookup_healthy", deployment=existing_deployment_name)
        return client, deployment, existing_deployment_name
    except EvaluationRetryableError:
        raise
    except Exception as e:
        ctx.eval_logger.error(f"[{ctx.repo}] resume failed, redeploying: {e}", exc_info=True)
        ctx.log_eval_step("resume_failed_redeploying", deployment=existing_deployment_name, error=e)
        return None


async def _deploy_basilica_eval_repo(
    *,
    ctx: _BasilicaEvalContext,
    deployment_name: str,
    image: str,
    source: str,
    env: dict[str, str],
    gpu_count: int | None,
    gpu_models: list[str],
    min_gpu_memory_gb: int | None,
    storage: bool | str,
    task_id: UUID | None,
    psql_db: PSQLDB | None,
    repo_to_hotkey: dict[str, str],
    deployment_id_persister: Callable[[str, str], Awaitable[None]] | None,
    reserve_deployment_id: bool,
):
    client = basilica.BasilicaClient()
    await asyncio.sleep(random.uniform(0.0, 0.25))
    reserved_hotkeys = [repo_to_hotkey[ctx.repo]] if ctx.repo in repo_to_hotkey else []
    requested_gpus = max(0, gpu_count or 0)

    if task_id is not None and psql_db is not None and reserved_hotkeys and requested_gpus > 0:
        reserved = await _db_call_with_retry(
            lambda: tasks_sql.try_reserve_evaluation_gpus(
                task_id,
                reserved_hotkeys,
                deployment_name if reserve_deployment_id else None,
                requested_gpus,
                psql_db,
            ),
            "try_reserve_evaluation_gpus",
            ctx.eval_logger,
            ctx.repo,
        )
        if not reserved:
            ctx.log_eval_step("gpu_capacity_unavailable", deployment=deployment_name, gpu_count=requested_gpus)
            raise EvaluationCapacityUnavailable(
                f"Not enough evaluation GPU capacity for deployment {deployment_name} ({requested_gpus} GPUs)"
            )

    ctx.log_eval_step(
        "deploy_start",
        deployment=deployment_name,
        image=image,
        gpu_count=gpu_count,
        gpu_models=",".join(gpu_models),
        min_gpu_memory_gb=min_gpu_memory_gb,
    )

    deploy_kwargs = {
        "name": deployment_name,
        "source": source,
        "image": image,
        "port": 8000,
        "cpu": vcst.EVAL_BASILICA_CPU,
        "memory": vcst.EVAL_BASILICA_MEMORY,
        "storage": storage,
        "ttl_seconds": vcst.EVAL_BASILICA_TTL_SECONDS if ctx.time_limit else None,
        "timeout": vcst.EVAL_BASILICA_TIMEOUT,
        "env": env,
    }
    if gpu_count and gpu_count > 0:
        deploy_kwargs["gpu_count"] = gpu_count
        deploy_kwargs["gpu_models"] = gpu_models
        deploy_kwargs["min_gpu_memory_gb"] = min_gpu_memory_gb

    async def persist_verified_deployment_name(verified_deployment_name: str) -> None:
        if deployment_id_persister is None:
            return
        ctx.log_eval_step(
            "deployment_id_persist_start",
            deployment=verified_deployment_name,
            previous_deployment=deployment_name if verified_deployment_name != deployment_name else None,
        )
        async with _EVAL_DB_WRITE_SEMAPHORE:
            await _db_call_with_retry(
                lambda: deployment_id_persister(ctx.repo, verified_deployment_name),
                "persist_deployment_id(post-verify)",
                ctx.eval_logger,
                ctx.repo,
            )
        ctx.log_eval_step("deployment_id_persist_complete", deployment=verified_deployment_name)

    if deployment_id_persister is not None and not reserve_deployment_id:
        ctx.log_eval_step("deployment_id_precreate_persist_start", deployment=deployment_name)
        async with _EVAL_DB_WRITE_SEMAPHORE:
            await _db_call_with_retry(
                lambda: deployment_id_persister(ctx.repo, deployment_name),
                "persist_deployment_id(pre-create)",
                ctx.eval_logger,
                ctx.repo,
            )
        ctx.log_eval_step("deployment_id_precreate_persist_complete", deployment=deployment_name)

    await _start_evaluation_cost_run(
        task_id=task_id,
        psql_db=psql_db,
        deployment_name=deployment_name,
        gpu_count=requested_gpus,
        ctx=ctx,
    )
    deployment, resolved_deployment_name = await _deploy_with_readiness_timeout(
        ctx=ctx,
        client=client,
        deployment_name=deployment_name,
        deploy_kwargs=deploy_kwargs,
        on_verified_deployment_name=persist_verified_deployment_name,
    )
    update_environment_logger_labels(
        ctx.eval_logger,
        deployment_id=resolved_deployment_name,
        deployment_url=_deployment_url(deployment),
    )
    ctx.log_eval_step("deploy_complete", deployment=resolved_deployment_name)

    ctx.eval_logger.info(f"[{ctx.repo}] deployment started: {resolved_deployment_name}")
    return client, deployment, resolved_deployment_name


async def _poll_eval_deployment(
    *,
    ctx: _BasilicaEvalContext,
    client,
    deployment,
    deployment_name: str,
    success_cleanup_reason: str,
    failure_cleanup_reason: str,
    timeout_cleanup_reason: str,
    retry_on_failure: bool,
    poll_interval_seconds: int = vcst.EVAL_BASILICA_POLL_INTERVAL_SECONDS,
    max_poll_seconds: int = vcst.EVAL_BASILICA_MAX_POLL_SECONDS,
) -> dict | str:
    ctx.log_eval_step("poll_start", deployment=deployment_name)
    result = await _poll_basilica_result(
        deployment,
        ctx.repo,
        eval_logger=ctx.eval_logger,
        poll_interval_seconds=poll_interval_seconds,
        max_poll_seconds=max_poll_seconds if ctx.time_limit else None,
    )

    if isinstance(result, dict):
        ctx.log_eval_step("poll_complete", deployment=deployment_name)
        await _delete_eval_deployment(ctx, client, deployment, deployment_name, success_cleanup_reason)
        return result

    if "Timed out" in str(result):
        logger.error(f"[{ctx.repo}] poll timeout, skipping retries: {result}")
        ctx.log_eval_step("poll_timeout", deployment=deployment_name, result=result)
        deleted = await _delete_eval_deployment(ctx, client, deployment, deployment_name, timeout_cleanup_reason)
        if retry_on_failure and not deleted:
            raise EvaluationRetryableError(f"Failed to verify deletion for timed out deployment {deployment_name}")
        if ctx.requeue_infra_errors:
            # Whatever the poll returned that is not a result dict is the deployment failing, never a verdict on the repo:
            # per-repo verdicts come back inside the result dict.
            raise EvaluationInfraError(f"Deployment {deployment_name}: {result}")
        return result

    ctx.log_eval_step("poll_failed", deployment=deployment_name, result=result)
    deleted = await _delete_eval_deployment(ctx, client, deployment, deployment_name, failure_cleanup_reason)
    if retry_on_failure and not deleted:
        raise EvaluationRetryableError(f"Failed to verify deletion for failed deployment {deployment_name}")
    if retry_on_failure:
        raise RuntimeError(str(result))
    if ctx.requeue_infra_errors:
        raise EvaluationInfraError(f"Resumed deployment {deployment_name} failed: {result or 'poll returned empty'}")
    return str(result) if result else "Resume poll returned empty"


async def _fetch_attempt_logs(ctx: _BasilicaEvalContext, deployment, fallback_deployment_name: str) -> None:
    dep_name = getattr(deployment, "name", None) or fallback_deployment_name
    try:
        if dep_name in ctx.deleted_deployment_names:
            ctx.log_eval_step("fetch_logs_skipped_deleted", deployment=dep_name)
            return

        ctx.log_eval_step("fetch_logs_start", deployment=dep_name)
        await asyncio.to_thread(log_basilica_logs_block, ctx.eval_logger, ctx.repo, dep_name, deployment)
        ctx.log_eval_step("fetch_logs_done", deployment=dep_name)
    except Exception as e:
        ctx.eval_logger.warning(f"[{ctx.repo}] failed to fetch Basilica logs for deployment {dep_name}: {e}")
        ctx.log_eval_step("fetch_logs_failed", deployment=dep_name, error=e)


async def _run_single_basilica_eval_repo(
    *,
    repo: str,
    model_name: str,
    task_type: str,
    image: str,
    source: str,
    env: dict[str, str],
    gpu_count: int | None,
    gpu_models: list[str],
    min_gpu_memory_gb: int | None,
    task_id: UUID | None,
    psql_db: PSQLDB | None,
    repo_to_hotkey: dict[str, str],
    storage: bool | str = False,
    hotkey: str | None = None,
    existing_deployment_name: str | None = None,
    local_logging: bool | None = False,
    requeue_infra_errors: bool = False,
    deployment_id_persister: Callable[[str, str], Awaitable[None]] | None = None,
    reserve_deployment_id: bool = True,
    time_limit: bool = True,
) -> dict | str:
    """Run one repo eval with retries. Supports resume via existing_deployment_name. time_limit: _BasilicaEvalContext."""
    eval_id = str(uuid.uuid4())
    task_id_str = str(task_id) if task_id else "unknown"
    hotkey_str = hotkey or repo_to_hotkey.get(repo) or "unknown"
    if not local_logging:
        eval_logger = get_environment_logger(
            name=f"basilica-{repo.split('/')[-1]}-{eval_id[:8]}",
            repo_id=repo,
            eval_id=eval_id,
            model=model_name,
            task_type=task_type,
            task_id=task_id_str,
            hotkey=hotkey_str,
            deployment_id=existing_deployment_name,
        )
    else:
        eval_logger = get_logger(f"{__name__}.basilica.{repo.split('/')[-1]}.{eval_id[:8]}")

    def log_step(step: str, **fields) -> None:
        _log_eval_step(eval_logger, step, **fields)

    ctx = _BasilicaEvalContext(
        repo=repo,
        eval_logger=eval_logger,
        deleted_deployment_names=set(),
        log_eval_step=log_step,
        requeue_infra_errors=requeue_infra_errors,
        time_limit=time_limit,
    )
    reserved_hotkeys = [repo_to_hotkey[repo]] if repo in repo_to_hotkey else []

    if existing_deployment_name:
        resume_deployment = await _get_healthy_existing_basilica_deployment(
            existing_deployment_name=existing_deployment_name,
            ctx=ctx,
        )
        if resume_deployment is not None:
            client, deployment, deployment_name = resume_deployment
            cost_run_key = (
                _evaluation_cost_run_key(task_id, deployment_name)
                if task_id is not None and psql_db is not None and (gpu_count or 0) > 0
                else None
            )
            attempt_success = False
            update_environment_logger_labels(
                eval_logger,
                deployment_id=deployment_name,
                deployment_url=_deployment_url(deployment),
            )
            try:
                result = await _poll_eval_deployment(
                    ctx=ctx,
                    client=client,
                    deployment=deployment,
                    deployment_name=deployment_name,
                    success_cleanup_reason="resume_completed",
                    failure_cleanup_reason="resume_failed_or_timed_out",
                    timeout_cleanup_reason="resume_failed_or_timed_out",
                    retry_on_failure=False,
                )
                attempt_success = isinstance(result, dict)
                return result
            finally:
                await _finish_evaluation_cost_run(
                    run_key=cost_run_key,
                    success=attempt_success,
                    psql_db=psql_db,
                    ctx=ctx,
                )
        await _release_reserved_gpus(
            task_id=task_id,
            psql_db=psql_db,
            hotkeys=reserved_hotkeys,
            deployment_name=existing_deployment_name if reserve_deployment_id else None,
            ctx=ctx,
        )

    for attempt in range(1, vcst.EVAL_BASILICA_MAX_RETRIES + 1):
        deployment = None
        deployment_name = f"{vcst.EVAL_BASILICA_DEPLOYMENT_NAME_PREFIX}{uuid.uuid4()}"
        cost_run_key = (
            _evaluation_cost_run_key(task_id, deployment_name)
            if task_id is not None and psql_db is not None and (gpu_count or 0) > 0
            else None
        )
        attempt_success = False
        try:
            update_environment_logger_labels(eval_logger, deployment_id=deployment_name)
            log_step("attempt_start", attempt=f"{attempt}/{vcst.EVAL_BASILICA_MAX_RETRIES}", deployment=deployment_name)
            eval_logger.info(f"[{repo}] starting Basilica evaluation attempt {attempt}/{vcst.EVAL_BASILICA_MAX_RETRIES}")
            client, deployment, resolved_deployment_name = await _deploy_basilica_eval_repo(
                ctx=ctx,
                deployment_name=deployment_name,
                image=image,
                source=source,
                env=env,
                gpu_count=gpu_count,
                gpu_models=gpu_models,
                min_gpu_memory_gb=min_gpu_memory_gb,
                storage=storage,
                task_id=task_id,
                psql_db=psql_db,
                repo_to_hotkey=repo_to_hotkey,
                deployment_id_persister=deployment_id_persister,
                reserve_deployment_id=reserve_deployment_id,
            )
            update_environment_logger_labels(
                eval_logger,
                deployment_id=resolved_deployment_name,
                deployment_url=_deployment_url(deployment),
            )
            result = await _poll_eval_deployment(
                ctx=ctx,
                client=client,
                deployment=deployment,
                deployment_name=resolved_deployment_name,
                success_cleanup_reason="completed",
                failure_cleanup_reason="failed",
                timeout_cleanup_reason="timed_out",
                retry_on_failure=True,
            )
            attempt_success = isinstance(result, dict)
            return result
        except asyncio.CancelledError:
            log_step("attempt_cancelled", attempt=f"{attempt}/{vcst.EVAL_BASILICA_MAX_RETRIES}", deployment=deployment_name)
            await _finish_evaluation_cost_run(
                run_key=cost_run_key,
                success=False,
                psql_db=psql_db,
                ctx=ctx,
            )
            raise
        except EvaluationRetryableError:
            dep_name = (getattr(deployment, "name", None) or deployment_name) if deployment is not None else deployment_name
            if deployment is not None:
                deleted = await _delete_eval_deployment(ctx, client, deployment, dep_name, "attempt_retryable")
                if not deleted:
                    raise EvaluationRetryableError(f"Failed to verify deletion for retryable deployment {dep_name}")
            await _release_reserved_gpus(
                task_id=task_id,
                psql_db=psql_db,
                hotkeys=reserved_hotkeys,
                deployment_name=dep_name if reserve_deployment_id else None,
                ctx=ctx,
            )
            await _finish_evaluation_cost_run(
                run_key=cost_run_key,
                success=False,
                psql_db=psql_db,
                ctx=ctx,
            )
            raise
        except Exception as e:
            remaining = vcst.EVAL_BASILICA_MAX_RETRIES - attempt
            dep_name = (getattr(deployment, "name", None) or deployment_name) if deployment is not None else deployment_name
            if deployment is not None:
                deleted = await _delete_eval_deployment(ctx, client, deployment, dep_name, "attempt_exception")
                if not deleted:
                    raise EvaluationRetryableError(f"Failed to verify deletion for failed deployment {dep_name}") from e
            await _release_reserved_gpus(
                task_id=task_id,
                psql_db=psql_db,
                hotkeys=reserved_hotkeys,
                deployment_name=dep_name if reserve_deployment_id else None,
                ctx=ctx,
            )
            await _finish_evaluation_cost_run(
                run_key=cost_run_key,
                success=False,
                psql_db=psql_db,
                ctx=ctx,
            )
            log_step(
                "attempt_failed",
                attempt=f"{attempt}/{vcst.EVAL_BASILICA_MAX_RETRIES}",
                deployment=deployment_name,
                remaining=remaining,
                error=e,
            )
            eval_logger.error(
                f"[{repo}] attempt {attempt}/{vcst.EVAL_BASILICA_MAX_RETRIES} failed: {e}",
                exc_info=True,
            )
            if remaining > 0:
                eval_logger.info(
                    f"[{repo}] retrying in {vcst.EVAL_BASILICA_RETRY_DELAY_SECONDS // 60} minutes "
                    f"({remaining} attempts remaining)"
                )
                log_step(
                    "retry_sleep_start",
                    delay_seconds=vcst.EVAL_BASILICA_RETRY_DELAY_SECONDS,
                    remaining=remaining,
                )
                await asyncio.sleep(vcst.EVAL_BASILICA_RETRY_DELAY_SECONDS)
            else:
                log_step("all_attempts_failed", deployment=deployment_name, error=e)
                if requeue_infra_errors:
                    # Every exception in this loop is the deployment or its control plane failing (per-repo verdicts come
                    # back inside the result dict), so it is an infra error, never the miner's scored fail.
                    raise EvaluationInfraError(
                        f"Evaluation failed after {vcst.EVAL_BASILICA_MAX_RETRIES} attempts: {describe_error(e)}"
                    ) from e
                return f"Evaluation failed after {vcst.EVAL_BASILICA_MAX_RETRIES} attempts: {e}"
        finally:
            await _finish_evaluation_cost_run(
                run_key=cost_run_key,
                success=attempt_success,
                psql_db=psql_db,
                ctx=ctx,
            )
            if deployment is not None:
                await _fetch_attempt_logs(ctx, deployment, deployment_name)

    if requeue_infra_errors:
        raise EvaluationInfraError(f"Evaluation of {repo} made no attempt (EVAL_BASILICA_MAX_RETRIES <= 0)")
    return "Evaluation failed"


async def run_basilica_eval_repos(
    *,
    repos: list[str],
    model_name: str,
    task_type: str,
    image: str,
    source: str,
    build_env_for_repo,
    gpu_count: int | None,
    gpu_models: list[str],
    min_gpu_memory_gb: int | None,
    task_id: UUID | None,
    psql_db: PSQLDB | None,
    repo_to_hotkey: dict[str, str],
    storage: bool | str = False,
    deployment_ids_by_repo: dict[str, str] | None = None,
    local_logging: bool | None = False,
    requeue_infra_errors: bool = False,
    persist_deployment_ids: bool = True,
    deployment_id_persister: Callable[[str, str], Awaitable[None]] | None = None,
    reserve_deployment_id: bool = False,
    propagate_retryable: bool = True,
    time_limit: bool = True,
) -> dict[str, dict | str | EvaluationRetryableError]:
    deployment_ids_by_repo = deployment_ids_by_repo or {}

    async def default_deployment_id_persister(repo: str, deployment_name: str) -> None:
        await persist_deployment_ids_for_repo(task_id, psql_db, repo_to_hotkey, repo, deployment_name)

    effective_persister = deployment_id_persister
    if effective_persister is None and persist_deployment_ids:
        effective_persister = default_deployment_id_persister

    task_results = await asyncio.gather(
        *[
            _run_single_basilica_eval_repo(
                repo=repo,
                model_name=model_name,
                task_type=task_type,
                image=image,
                source=source,
                env=build_env_for_repo(repo),
                gpu_count=gpu_count,
                gpu_models=gpu_models,
                min_gpu_memory_gb=min_gpu_memory_gb,
                storage=storage,
                task_id=task_id,
                psql_db=psql_db,
                repo_to_hotkey=repo_to_hotkey,
                hotkey=repo_to_hotkey.get(repo),
                existing_deployment_name=(
                    deployment_ids_by_repo.get(repo) if isinstance(deployment_ids_by_repo.get(repo), str) else None
                ),
                local_logging=local_logging,
                deployment_id_persister=effective_persister,
                reserve_deployment_id=reserve_deployment_id,
                requeue_infra_errors=requeue_infra_errors,
                time_limit=time_limit,
            )
            for repo in repos
        ],
        return_exceptions=True,
    )
    out: dict[str, dict | str | EvaluationRetryableError] = {}
    for repo, result in zip(repos, task_results):
        if isinstance(result, EvaluationRetryableError):
            if propagate_retryable:
                raise result
            logger.info(f"[{repo}] eval deferred (retryable): {result}")
            out[repo] = result
        elif isinstance(result, Exception):
            if requeue_infra_errors:
                # An exception that escaped the per-repo runner is our code or its clients failing, never the repo's verdict.
                infra_error = as_infra_error(result, f"Evaluation of {repo} raised")
                if propagate_retryable:
                    raise infra_error from result
                out[repo] = infra_error
            else:
                out[repo] = f"Evaluation failed: {result}"
        else:
            out[repo] = result
    return out

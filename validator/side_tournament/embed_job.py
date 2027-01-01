"""The embedding half of the side tournament's smuggling scan (step 9) as a GPU pod.

One pod per miner, on the GRPO evaluator image, running ops/tools/side_tournament/scan_embed.py through the existing remote
eval launch (docker_evaluation.run_embedding_scan_basilica: Basilica or Runpod, as EVAL_BACKEND says). The pod holds an eval
GPU reservation in side_eval_shards (round 0, shard 0, the miner's hotkey) so it counts against the EVAL_MAX_GPUS cap like
every other eval, and a restart re-attaches to the live pod or reuses a finished result of the same input.

It fails closed: no capacity now, a pod that fails, a result that does not cover the miner, all raise
EmbeddingScanUnavailable. The driver then leaves the miner unscanned and retries next cycle (the stage grace drops it).
A miner is never passed on a job that did not finish.
"""

import asyncio
import hashlib
import json
import os
import tempfile
from collections.abc import Awaitable
from collections.abc import Callable
from collections.abc import Iterable

import validator.db.sql.side_tournament as side_sql
from core.constants.credentials import BUCKET_NAME
from core.logging import get_logger
from validator.db.database import PSQLDB
from validator.evaluation import constants as vcst
from validator.side_tournament import stages
from validator.side_tournament.scan import EMBED_THRESHOLD
from validator.side_tournament.scan import RowsFile
from validator.side_tournament.scan import stage_scan_config


logger = get_logger(__name__)

SCAN_ROUND_NUMBER = 0  # the scan's ledger rows live in round 0, which no real round uses
SCAN_SHARD = 0  # the single-stage scan (stage None) and the maths stage
# One ledger row per (entrant, stage): every stage's file is scanned before round 1, so one shared row would let a stage's
# scan re-attach to, or overwrite, another stage's pod and result.
SCAN_SHARDS: dict[stages.Stage, int] = {stages.Stage.MATHS: SCAN_SHARD, stages.Stage.IF: 1, stages.Stage.CODE: 2}

Launch = Callable[..., Awaitable[dict]]
Upload = Callable[[str, object], Awaitable[str]]


class EmbedJobError(RuntimeError):
    """The scan pod did not give a usable result. Mapped to EmbeddingScanUnavailable by the driver."""


def scan_ledger_key(tournament_id: str, hotkey: str, stage: stages.Stage | str | None = None) -> tuple[str, int, str, int]:
    """The side_eval_shards key of a miner's embedding scan of one stage's answers: (tid, 0, hotkey, the stage's shard)."""
    shard = SCAN_SHARD if stage is None else SCAN_SHARDS[stages.as_stage(stage)]
    return (tournament_id, SCAN_ROUND_NUMBER, hotkey, shard)


def _digest(model: str, threshold: float, pool_questions: list[dict], rows: Iterable[dict]) -> str:
    """sha256 of json.dumps([model, threshold, pool_questions, rows], sort_keys=True), with rows streamed (a RowsFile is
    read from disk a row at a time)."""

    def dumps(value) -> str:
        return json.dumps(value, sort_keys=True, ensure_ascii=False)

    digest = hashlib.sha256(f"[{dumps(model)}, {dumps(threshold)}, {dumps(pool_questions)}, [".encode())
    for index, row in enumerate(rows):
        digest.update(((", " if index else "") + dumps(row)).encode())
    digest.update(b"]]")
    return digest.hexdigest()


async def upload_json(name: str, data: object) -> str:
    """Upload data as a JSON object to the bucket and return its presigned url. A RowsFile is uploaded as it is on disk."""
    from validator.tasks.details import upload_file_to_minio

    object_name = f"side_scan/{name}/{os.urandom(8).hex()}.json"
    if isinstance(data, RowsFile):
        url = await upload_file_to_minio(data.path, BUCKET_NAME, object_name)
        if not url:
            raise EmbedJobError(f"{name} did not upload")
        return url.strip('"')
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
        json.dump(data, handle, ensure_ascii=False)
        path = handle.name
    try:
        url = await upload_file_to_minio(path, BUCKET_NAME, object_name)
    finally:
        os.remove(path)
    if not url:
        raise EmbedJobError(f"{name} did not upload")
    return url.strip('"')


def flagged_ids_from_result(result: dict, hotkey: str, rows: Iterable[dict]) -> list[str]:
    """The miner's flagged row ids from the pod's result file, or EmbedJobError when it does not cover the miner."""
    ids = [row["id"] for row in rows]
    entry = (result.get("miners") or {}).get(hotkey) if isinstance(result, dict) else None
    if not isinstance(entry, dict):
        raise EmbedJobError("the scan result has no entry for the miner")
    if entry.get("error"):
        raise EmbedJobError(f"the scan could not read the miner's answers: {str(entry['error'])[:100]}")
    flagged = entry.get("flagged_ids")
    if not isinstance(flagged, list) or entry.get("rows_scanned") != len(ids):
        raise EmbedJobError("the scan result is incomplete")
    known = set(ids)
    if not all(isinstance(i, str) and i in known for i in flagged):
        raise EmbedJobError("the scan flagged ids that are not the miner's rows")
    return list(dict.fromkeys(flagged))


async def run_embedding_scan(
    tournament_id: str,
    hotkey: str,
    rows: "list[dict] | RowsFile",
    pool_questions: list[dict],
    psql_db: PSQLDB,
    launch: Launch | None = None,
    upload: Upload = upload_json,
    model: str | None = None,
    threshold: float | None = None,
    stage: stages.Stage | str | None = None,
) -> list[str]:
    """Ids of rows that embed near a pool question, from one scan pod. Raises EmbedJobError (retry later, never a verdict).
    rows may be a scan.RowsFile: it is streamed from disk, never held whole.

    stage: the cascade stage whose answers these are (its own ledger row, scan_ledger_key, and its threshold,
    scan.STAGE_SCAN); None is the single-stage scan. threshold overrides the stage's."""
    if launch is None:
        from validator.evaluation.docker_evaluation import run_embedding_scan_basilica as launch
    if model is None:
        from ops.tools.side_tournament.scan_embed import EMBED_MODEL_NAME as model
    if threshold is None:
        threshold = EMBED_THRESHOLD if stage is None else stage_scan_config(stage).embed_threshold
    if next(iter(rows), None) is None:
        return []
    key = scan_ledger_key(tournament_id, hotkey, stage)
    gpus = vcst.SIDE_EMBED_SCAN_GPU_COUNT
    set_hash = await asyncio.to_thread(_digest, model, threshold, pool_questions, rows)
    row = await side_sql.get_side_eval_shard(*key, psql_db)
    same_run = row is not None and row["revision"] == model and row["set_hash"] == set_hash
    if same_run and row["status"] == "done" and row.get("result"):
        stored = row["result"]
        logger.info(f"Embedding scan {tournament_id}: already finished for {hotkey}, not run again")
        return flagged_ids_from_result(json.loads(stored) if isinstance(stored, str) else stored, hotkey, rows)

    deployment_id = None
    if same_run and row["status"] == "running":
        await side_sql.hold_side_eval_shard(*key, gpus, psql_db)
        deployment_id = row.get("deployment_id")
        logger.info(f"Embedding scan {tournament_id}: re-attaching to deployment {deployment_id}")
    elif not await side_sql.reserve_side_eval_shard(*key, gpus, model, set_hash, None, psql_db):
        raise EmbedJobError("no eval GPU capacity now")

    try:
        suffix = "" if stage is None else f"-{stages.as_stage(stage).value}"
        name = f"{tournament_id}{suffix}/{set_hash[:16]}"
        job = {
            "pool_url": await upload(f"{name}_pool", pool_questions),
            "answers": {hotkey: await upload(f"{name}_answers", rows)},
            "threshold": threshold,
            "model": model,
        }

        async def persist(_label: str, deployment: str) -> None:
            await side_sql.set_side_eval_shard_deployment(*key, deployment, psql_db)

        result = await launch(json.dumps(job), f"side-embed-scan-{tournament_id[:8]}{suffix}", deployment_id, persist)
        flagged = flagged_ids_from_result(result, hotkey, rows)
    except Exception as e:
        await side_sql.release_side_eval_shard(*key, psql_db)  # the next cycle starts afresh
        if isinstance(e, EmbedJobError):
            raise
        raise EmbedJobError(f"the scan pod failed: {type(e).__name__}") from e
    await side_sql.release_side_eval_shard(*key, psql_db, result=result)
    return flagged

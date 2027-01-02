"""Sharded GRPO absolute evals of the Cascade tournament: the final's 2,000 questions (optionally a round's) as
N eval jobs of at most 500 questions, each dispatched through the existing absolute GRPO eval
(docker_evaluation.run_evaluation_basilica_grpo_absolute: Runpod or Basilica, 2 GPUs data parallel, k=4 and the current
decoding, D9), and combined by question id (evals.combine_shards).

No wall-clock limit stops a shard (time_limit=False, WanderingWeights 2027-01-01: a benchmark is never stopped before it
is done): the evaluator's generation time limit is off, the pod gets no max duration or TTL, and the result is polled for
as long as the deployment answers. A shard ends only when its result is in, its run ends, or the deployment stops
answering (EVAL_BASILICA_MAX_CONSECUTIVE_POLL_FAILURES failed polls in a row: dead). The per-sample token cap and the
code tests' per-program limits are the benchmark's own rules and stay. The eval reconciler keeps the deployment of a
running ledger row (it is not an orphan) and alerts the operators when it is live far past its estimate (shard_alert_s).

The shard files are cut from a prepared test file (the task's, already in the evaluator's columns), one record per
question id, so each shard is byte for byte the rows the unsharded eval would read. A shard job runs with no task id:
the dispatch keys its deployment state, its GPU reservation and its result cache by (task, repo), and N shards of one
repo on one task would share those. So a shard keeps its own ledger row instead (side_eval_shards, keyed by tournament,
round, entrant and shard; ShardLedger): the row holds the shard's eval GPU reservation (counted against the same cap as
task evals), its deployment id and, once it finished, its result. After a validator restart a running shard is
re-attached to its deployment instead of started again, and a finished shard (same model revision and plan) is not run
again. Without a ledger a shard job takes no reservation and is not re-attached; the caller bounds how many run at once
(max_concurrent_shards).

Every shard's sampling seeds start with the same seed_key and the shard index, so two models evaluated on one plan with
one seed_key get the same seed on every question.

The run fingerprint of a shard is the model repo, its hub revision (resolved before the first and after the last shard;
a push in between fails the eval), the decoding the evaluator reports and the plan's hash. A combine needs every shard
with one fingerprint (evals.combine_shards). Results are stored (evals: side_evals, one row per shard, one transaction)
only when they combine.
"""

import asyncio
import json
import os
import tempfile
from collections.abc import Awaitable
from collections.abc import Callable
from dataclasses import dataclass

import httpx
from huggingface_hub import HfApi

import validator.db.sql.side_tournament as side_sql
import validator.evaluation.constants as vcst
from core.constants.credentials import BUCKET_NAME
from core.logging import get_logger
from core.models.dataset_models import FileFormat
from core.models.dataset_models import GrpoDatasetType
from core.models.payload_models import DockerEvaluationResults
from core.models.payload_models import EvaluationResultText
from validator.db.database import PSQLDB
from validator.evaluation.grpo_scoring import canonical_settings_json
from validator.side_tournament import stages
from validator.side_tournament.evals import MAX_SHARD_QUESTIONS
from validator.side_tournament.evals import CombinedEval
from validator.side_tournament.evals import EvalFingerprint
from validator.side_tournament.evals import ShardCombineError
from validator.side_tournament.evals import ShardResult
from validator.side_tournament.evals import SideEvalError
from validator.side_tournament.evals import accuracies_from_losses
from validator.side_tournament.evals import combine_shards
from validator.side_tournament.evals import question_set_sha256
from validator.side_tournament.evals import split_into_shards
from validator.side_tournament.round_test_set import question_id
from validator.tasks.datasets.constants import STANDARD_GRPO_EXTRA_COLUMN
from validator.tasks.models import GrpoRawTask


logger = get_logger(__name__)

# (shard index, dataset url) -> the dispatch's results for the one repo. With a ledger it is also called with
# deployment_id=<the live deployment of the shard to re-attach to, or None>.
ShardDispatch = Callable[..., Awaitable[DockerEvaluationResults]]
# (shard index, records) -> url of the uploaded shard file.
ShardUpload = Callable[[int, list[dict]], Awaitable[str]]
RevisionResolver = Callable[[str], Awaitable[str]]


# Seconds between tries for eval GPU capacity, and how long a shard waits for it before it fails.
SHARD_CAPACITY_POLL_SECONDS = 30
SHARD_CAPACITY_MAX_WAIT_SECONDS = 4 * 60 * 60


# A shard job has no max duration. The eval reconciler (validator/evaluation/reconcile.py) alerts the operators, and never
# stops the job, each time a live shard deployment passes another multiple of this many hours (env
# CASCADE_SHARD_ALERT_HOURS, a positive number; bot default 12 h: an honest 500-question code shard generates for about
# 1 to 2.7 h, README).
SHARD_ALERT_HOURS_ENV = "CASCADE_SHARD_ALERT_HOURS"
SHARD_ALERT_HOURS_DEFAULT = 12.0


def shard_alert_s(environ: dict[str, str] | None = None) -> float:
    environ = os.environ if environ is None else environ
    try:
        hours = float(environ.get(SHARD_ALERT_HOURS_ENV) or SHARD_ALERT_HOURS_DEFAULT)
    except ValueError:
        hours = SHARD_ALERT_HOURS_DEFAULT
    return (hours if hours > 0 and hours != float("inf") else SHARD_ALERT_HOURS_DEFAULT) * 3600


async def alert_long_run(key: tuple, deployment_id: str, age_s: float, level: int, alert_s: float) -> None:
    """Tell the operators (the log and DISCORD_WEBHOOK) that a shard job is live far past its estimate. An alert only."""
    from validator.side_tournament import gates

    tournament_id, round_number, hotkey, shard = key
    await gates.alert_operators(
        None,
        f"Cascade {tournament_id}: shard job {shard} of {hotkey} (eval key {round_number}) on deployment {deployment_id} "
        f"has been live {age_s / 3600:.1f} h, past {level} x the {alert_s / 3600:.0f} h alert ({SHARD_ALERT_HOURS_ENV}). "
        "It keeps running: no duration cap stops it. If it is stuck, delete the deployment. A step that polls the shard "
        "then fails it and runs it again. Wait a few minutes after deleting, then list the rows with python -m "
        f"ops.tools.side_tournament.final_operator shards {tournament_id}: only if the row still shows stale (no step "
        "re-launched it: the final parked or waiting for a person) and still holds its GPUs, drop it with final_operator "
        f"release-shards {tournament_id}.",
    )


@dataclass
class ShardLedger:
    """Where one entrant's shards of one round keep their reservation, deployment id and result (side_eval_shards)."""

    tournament_id: str
    round_number: int
    hotkey: str
    psql_db: PSQLDB
    gpu_count: int = vcst.GRPO_EVAL_GPU_COUNT
    poll_seconds: float = SHARD_CAPACITY_POLL_SECONDS
    max_wait_seconds: float = SHARD_CAPACITY_MAX_WAIT_SECONDS
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep

    def key(self, shard: int) -> tuple:
        return (self.tournament_id, self.round_number, self.hotkey, shard)


def eval_set_id_key(eval_key: int | None) -> str:
    """The extra-JSON key of the question ids in eval set eval_key (side_eval_sets.round_number): the stage's key of a round
    or a held-out gate (stages.stage_of_eval_key); the legacy maths key for None or any key of no stage (the scan, a gate)."""
    stage = stages.stage_of_eval_key(eval_key) if eval_key is not None else None
    return stages.question_id_key(stage)


def record_question_id(record: dict, eval_key: int | None = None) -> str | None:
    """The question id of a prepared test file record (its extra column, standard or raw name), read under the key of the
    stage of eval set eval_key (eval_set_id_key: IF rows carry extra.id, maths and code extra.task_id)."""
    key = eval_set_id_key(eval_key)
    for column in (STANDARD_GRPO_EXTRA_COLUMN, "extra"):
        if column in record:
            return question_id(record[column], key)
    return None


def shard_records(records: list[dict], plan: list[list[str]], eval_key: int | None = None) -> list[list[dict]]:
    """The records of each shard, in the plan's order. Every planned question must be in exactly one record. eval_key: the
    eval set's key, whose stage names the question id key (record_question_id)."""
    by_id: dict[str, dict] = {}
    for index, record in enumerate(records):
        qid = record_question_id(record, eval_key)
        if qid is None:
            continue
        if qid in by_id:
            raise SideEvalError(f"Test record {index} repeats question {qid}")
        by_id[qid] = record
    missing = [qid for shard in plan for qid in shard if qid not in by_id]
    if missing:
        raise SideEvalError(f"{len(missing)} planned questions are not in the test file")
    return [[by_id[qid] for qid in shard] for shard in plan]


async def fetch_test_records(url: str) -> list[dict]:
    """The records of a prepared test file (a JSON array or JSONL, read as the evaluator reads it: grpo_generation.load_rows).
    The url is presigned: never logged."""
    async with httpx.AsyncClient(timeout=300) as client:
        response = await client.get(url)
        response.raise_for_status()
    text = response.text.lstrip()
    records = json.loads(text) if text.startswith("[") else [json.loads(line) for line in text.splitlines() if line.strip()]
    if not isinstance(records, list) or not all(isinstance(record, dict) for record in records):
        raise SideEvalError("The test file is not a JSON array of records")
    return records


async def plan_sharded_eval(
    tournament_id: str,
    round_number: int,
    question_ids: list[str],
    psql_db: PSQLDB,
    task_id: str | None = None,
    max_per_shard: int = MAX_SHARD_QUESTIONS,
) -> list[list[str]]:
    """Split the questions into shards and store the plan (side_eval_sets), replacing any earlier plan of the round."""
    plan = split_into_shards(question_ids, max_per_shard)
    await side_sql.replace_side_eval_sets(tournament_id, round_number, plan, question_set_sha256(plan), psql_db, task_id=task_id)
    logger.info(f"Side eval {tournament_id} round {round_number}: {len(question_ids)} questions in {len(plan)} shards")
    return plan


def grpo_dataset_type(task: GrpoRawTask) -> GrpoDatasetType:
    """The dataset type of a prepped GRPO task's files, as scoring builds it (scoring.tasks._get_dataset_type)."""
    return GrpoDatasetType(
        field_prompt=task.field_prompt,
        reward_functions=task.reward_functions,
        extra_column=STANDARD_GRPO_EXTRA_COLUMN if task.extra_column else None,
        field_rollouts=task.field_rollouts,
        field_sft=task.field_sft,
        system_prompt=task.system_prompt,
    )


def default_dispatch(
    task: GrpoRawTask,
    repo: str,
    seed_key: str,
    ledger: ShardLedger | None = None,
    decoding: dict[str, float | int] | None = None,
) -> ShardDispatch:
    """One absolute GRPO eval job of the repo on the shard file, full weights only, through the existing dispatch, with no
    wall-clock limit (time_limit=False). With a ledger the job's deployment id is stored on the shard's row and a given
    deployment id is resumed. decoding: generation settings over the evaluator's own (the crown slice re-run)."""
    from validator.evaluation.docker_evaluation import run_evaluation_basilica_grpo_absolute

    async def dispatch(shard: int, dataset_url: str, deployment_id: str | None = None) -> DockerEvaluationResults:
        extra = {}
        if ledger is not None:

            async def persist(_repo: str, name: str) -> None:
                await side_sql.set_side_eval_shard_deployment(*ledger.key(shard), name, ledger.psql_db)

            extra["deployment_id_persister"] = persist
            if deployment_id:
                extra["deployment_ids_by_repo"] = {repo: deployment_id}
        return await run_evaluation_basilica_grpo_absolute(
            dataset=dataset_url,
            models=[repo],
            original_model=task.model_id,
            dataset_type=grpo_dataset_type(task),
            file_format=FileFormat.JSON,
            num_gpus=vcst.GRPO_EVAL_GPU_COUNT,
            task_id=None,
            psql_db=None,
            require_full_weights=True,
            seed_key=f"{seed_key}:shard{shard}",
            time_limit=False,
            decoding=decoding,
            **extra,
        )

    return dispatch


def default_upload(name: str) -> ShardUpload:
    from validator.tasks.details import upload_file_to_minio

    async def upload(shard: int, records: list[dict]) -> str:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
            json.dump(records, handle, ensure_ascii=False)
            path = handle.name
        try:
            url = await upload_file_to_minio(path, BUCKET_NAME, f"side_eval/{name}/{os.urandom(8).hex()}_shard{shard}.json")
        finally:
            os.remove(path)
        if not url:
            raise SideEvalError(f"Shard {shard} file did not upload")
        return url.strip('"')

    return upload


async def hub_revision(repo: str) -> str:
    info = await asyncio.to_thread(HfApi().model_info, repo)
    if not info.sha:
        raise SideEvalError(f"{repo} has no hub revision")
    return info.sha


def shard_result_from_eval(
    shard: int, planned: list[str], result: object, model_repo: str, model_revision: str, set_hash: str
) -> ShardResult | BaseException:
    """The shard's result from the dispatch's entry for the repo, or the exception that fails it."""
    if isinstance(result, BaseException):
        return result
    if not isinstance(result, EvaluationResultText):
        return SideEvalError(f"Shard {shard}: no evaluation result")
    if result.grpo is None or not result.per_example_losses or not result.eval_set_fingerprint:
        return SideEvalError(f"Shard {shard}: incomplete absolute GRPO result")
    if result.grpo.n_prompts != len(planned) or len(result.per_example_losses) != len(planned):
        return SideEvalError(
            f"Shard {shard}: {len(result.per_example_losses)} losses, {result.grpo.n_prompts} prompts, {len(planned)} planned"
        )
    fingerprint = EvalFingerprint(
        repo=model_repo,
        revision=model_revision,
        decoding=canonical_settings_json(result.grpo.generation),
        test_set_sha256=set_hash,
    )
    try:
        scores = accuracies_from_losses(result.per_example_losses)
    except SideEvalError as error:
        return error
    return ShardResult(
        shard=shard,
        question_ids=list(planned),  # the shard file is the planned records in plan order, and the vector is in file order
        scores=scores,
        eval_set_fingerprint=result.eval_set_fingerprint,
        test_set_sha256=set_hash,
        run_fingerprint=fingerprint.digest(),
    )


async def run_ledgered_shard(
    ledger: ShardLedger,
    shard: int,
    planned: list[str],
    records: list[dict],
    repo: str,
    revision: str,
    set_hash: str,
    upload: ShardUpload,
    dispatch: ShardDispatch,
) -> ShardResult | BaseException:
    """One shard through the ledger. A finished row of the same revision and plan is returned as is; a running one
    (the validator restarted) re-takes its reservation and re-attaches to its deployment; otherwise the shard waits for
    eval GPU capacity and starts. The reservation is released when the job ends, with the result when it is a good one.
    A cancellation (shutdown) leaves the row running so the next start re-attaches."""
    key = ledger.key(shard)
    row = await side_sql.get_side_eval_shard(*key, ledger.psql_db)
    same_run = row is not None and row["revision"] == revision and row["set_hash"] == set_hash
    if same_run and row["status"] == "done" and row.get("result"):
        stored = row["result"]
        logger.info(f"Side eval {key}: shard already finished, not run again")
        return ShardResult.model_validate(json.loads(stored) if isinstance(stored, str) else stored)

    deployment_id = None
    if same_run and row["status"] == "running":
        logger.info(f"Side eval {key}: re-attaching to deployment {row.get('deployment_id')}")
        await side_sql.hold_side_eval_shard(*key, ledger.gpu_count, ledger.psql_db)
        url = row.get("dataset_url") or await upload(shard, records)
        deployment_id = row.get("deployment_id")
    else:
        url = await upload(shard, records)
        waited = 0.0
        while not await side_sql.reserve_side_eval_shard(*key, ledger.gpu_count, revision, set_hash, url, ledger.psql_db):
            if waited >= ledger.max_wait_seconds:
                raise SideEvalError(f"Shard {shard}: no eval GPU capacity after {int(waited)} s")
            await ledger.sleep(ledger.poll_seconds)
            waited += ledger.poll_seconds

    try:
        evaluation = await dispatch(shard, url, deployment_id=deployment_id)
        result = shard_result_from_eval(shard, planned, evaluation.results.get(repo), repo, revision, set_hash)
    except Exception:
        await side_sql.release_side_eval_shard(*key, ledger.psql_db)
        raise
    await side_sql.release_side_eval_shard(
        *key, ledger.psql_db, result=result.model_dump() if isinstance(result, ShardResult) else None
    )
    return result


async def run_sharded_grpo_eval(
    task: GrpoRawTask,
    repo: str,
    plan: list[list[str]],
    records: list[dict],
    seed_key: str,
    dispatch: ShardDispatch | None = None,
    upload: ShardUpload | None = None,
    resolve_revision: RevisionResolver = hub_revision,
    max_concurrent_shards: int | None = None,
    ledger: ShardLedger | None = None,
    eval_key: int | None = None,
    decoding: dict[str, float | int] | None = None,
) -> CombinedEval:
    """Evaluate repo on every shard of the plan and combine, or raise ShardCombineError (a missing or failed shard, a
    changed revision, mismatched fingerprints). records are the prepared test file's records holding every planned
    question. Nothing is stored here (store_sharded_eval).

    With a ledger every shard takes an eval GPU reservation (waiting for capacity), is released when its job ends, is
    re-attached when its row says it was running (a restart) and is not run again when it already finished.

    eval_key (default: the ledger's round_number, the eval set's key) picks the stage's question id key of the records.
    decoding (default dispatch only): generation settings over the evaluator's own (the crown runner's slice re-run)."""
    set_hash = question_set_sha256(plan)
    if eval_key is None and ledger is not None:
        eval_key = ledger.round_number
    shard_files = shard_records(records, plan, eval_key)
    dispatch = dispatch or default_dispatch(task, repo, seed_key, ledger, decoding)
    upload = upload or default_upload(f"{task.task_id}/{set_hash[:12]}")
    revision = await resolve_revision(repo)
    semaphore = asyncio.Semaphore(max_concurrent_shards or len(plan))

    async def run_shard(shard: int) -> ShardResult | BaseException:
        async with semaphore:
            try:
                if ledger is not None:
                    return await run_ledgered_shard(
                        ledger, shard, plan[shard], shard_files[shard], repo, revision, set_hash, upload, dispatch
                    )
                url = await upload(shard, shard_files[shard])
                evaluation = await dispatch(shard, url)
            except Exception as error:  # a shard that cannot run fails the combine below, never the other shards
                logger.warning(f"Side eval of {repo} shard {shard} failed: {error}")
                return error
            return shard_result_from_eval(shard, plan[shard], evaluation.results.get(repo), repo, revision, set_hash)

    results = await asyncio.gather(*(run_shard(shard) for shard in range(len(plan))))
    revision_after = await resolve_revision(repo)
    if revision_after != revision:
        raise ShardCombineError(f"{repo} moved from {revision[:12]} to {revision_after[:12]} during its sharded eval")
    return combine_shards(plan, dict(enumerate(results)))


async def store_sharded_eval(tournament_id: str, round_number: int, hotkey: str, combined: CombinedEval, psql_db: PSQLDB) -> None:
    """Store a combined eval's shards in side_evals, in one transaction."""
    await side_sql.insert_side_evals(
        [
            dict(
                tournament_id=tournament_id,
                round_number=round_number,
                hotkey=hotkey,
                shard=result.shard,
                score=sum(result.scores) / len(result.scores),
                example_scores=result.scores,
                question_ids=result.question_ids,
                eval_set_fingerprint=result.eval_set_fingerprint,
                test_set_sha256=result.test_set_sha256,
                run_fingerprint=result.run_fingerprint,
            )
            for result in combined.shards
        ],
        psql_db,
    )

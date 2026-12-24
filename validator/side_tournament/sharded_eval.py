"""Sharded GRPO absolute evals of the affine answers side tournament: the final's 2,000 questions (optionally a round's) as
N eval jobs of at most 500 questions, each dispatched through the existing absolute GRPO eval
(docker_evaluation.run_evaluation_basilica_grpo_absolute: Runpod or Basilica, 2 GPUs data parallel, the 4 h pod limit,
k=4 and the current decoding, D9), and combined by question id (evals.combine_shards).

The shard files are cut from a prepared test file (the task's, already in the evaluator's columns), one record per
question id, so each shard is byte for byte the rows the unsharded eval would read. A shard job runs with no task id:
the dispatch keys its deployment state, its GPU reservation and its result cache by (task, repo), and N shards of one
repo on one task would share those. So shard jobs take no eval GPU reservation and are not re-attached after a validator
restart; the caller bounds how many run at once (max_concurrent_shards).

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

# (shard index, dataset url) -> the dispatch's results for the one repo.
ShardDispatch = Callable[[int, str], Awaitable[DockerEvaluationResults]]
# (shard index, records) -> url of the uploaded shard file.
ShardUpload = Callable[[int, list[dict]], Awaitable[str]]
RevisionResolver = Callable[[str], Awaitable[str]]


def record_question_id(record: dict) -> str | None:
    """The question id of a prepared test file record (its extra column, standard or raw name)."""
    for column in (STANDARD_GRPO_EXTRA_COLUMN, "extra"):
        if column in record:
            return question_id(record[column])
    return None


def shard_records(records: list[dict], plan: list[list[str]]) -> list[list[dict]]:
    """The records of each shard, in the plan's order. Every planned question must be in exactly one record."""
    by_id: dict[str, dict] = {}
    for index, record in enumerate(records):
        qid = record_question_id(record)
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


def default_dispatch(task: GrpoRawTask, repo: str, seed_key: str) -> ShardDispatch:
    """One absolute GRPO eval job of the repo on the shard file, full weights only, through the existing dispatch."""
    from validator.evaluation.docker_evaluation import run_evaluation_basilica_grpo_absolute

    async def dispatch(shard: int, dataset_url: str) -> DockerEvaluationResults:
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
) -> CombinedEval:
    """Evaluate repo on every shard of the plan and combine, or raise ShardCombineError (a missing or failed shard, a
    changed revision, mismatched fingerprints). records are the prepared test file's records holding every planned
    question. Nothing is stored here (store_sharded_eval)."""
    set_hash = question_set_sha256(plan)
    shard_files = shard_records(records, plan)
    dispatch = dispatch or default_dispatch(task, repo, seed_key)
    upload = upload or default_upload(f"{task.task_id}/{set_hash[:12]}")
    revision = await resolve_revision(repo)
    semaphore = asyncio.Semaphore(max_concurrent_shards or len(plan))

    async def run_shard(shard: int) -> ShardResult | BaseException:
        async with semaphore:
            try:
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


async def store_sharded_eval(
    tournament_id: str, round_number: int, hotkey: str, combined: CombinedEval, psql_db: PSQLDB
) -> None:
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

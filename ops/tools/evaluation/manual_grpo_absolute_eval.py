"""Score model repos on a GRPO task with the absolute-scoring evaluator, in Docker on local GPUs.

Usage:
    python -m ops.tools.evaluation.manual_grpo_absolute_eval <task_id> <model_repo> [<model_repo> ...]
        [--gpu-ids 0] [--score-base] [--system-prompt-file PATH]

Loads the task with the validator's own loader (validator.db.sql.tasks.get_task, DATABASE_URL e.g. from .vali.env) and
builds its dataset type with the validator's builder (validator.scoring.tasks.evaluation_dataset_type), so the reward
functions, their order, the system prompt, the rollout and SFT columns and, on an Affine task, the IFEval weight are
exactly what the validator evaluates and the eval-set fingerprint matches production. Downloads the test data and runs
gradientsio/grpo-evaluator:basilica through validator.evaluation.local_evaluation.run_evaluation_docker_grpo
(absolute_scoring=True), one container per repo. The sampling seeds are keyed by the task id, as the validator keys
them. --score-base also scores the task's model and logs its result. --system-prompt-file overrides the task's system
prompt (the fingerprint then differs from production's).

Side effects: pulls the image if it is missing, downloads models into the local Hugging Face cache, prints each repo's
result. Writes nothing to the database.
"""

import argparse
import asyncio
import os
import tempfile
from pathlib import Path
from uuid import UUID

from dotenv import load_dotenv

from core.downloads import download_s3_file
from core.logging import get_logger
from core.models.dataset_models import FileFormat
from core.models.dataset_models import GrpoDatasetType
from core.models.payload_models import EvaluationResultText
from core.models.task_models import TaskType
from validator.db.database import PSQLDB
from validator.db.sql.tasks import get_task
from validator.evaluation.local_evaluation import run_evaluation_docker_grpo
from validator.scoring.tasks import evaluation_dataset_type
from validator.tasks.models import GrpoRawTask


logger = get_logger(__name__)


async def load_task(task_id: UUID, system_prompt_override: str | None) -> tuple[str, str | None, GrpoDatasetType]:
    """(model id, test data url, dataset type) of the task, as the validator loads and builds them."""
    psql_db = PSQLDB(from_env=False, connection_string=os.environ["DATABASE_URL"])
    await psql_db.connect()
    try:
        task = await get_task(task_id, psql_db)
        if task is None or task.task_type != TaskType.GRPOTASK:
            raise ValueError(f"GRPO task {task_id} not found")
        dataset_type = await task_dataset_type(task, psql_db, system_prompt_override)
    finally:
        await psql_db.close()
    return task.model_id, task.test_data, dataset_type


async def task_dataset_type(task: GrpoRawTask, psql_db: PSQLDB, system_prompt_override: str | None = None) -> GrpoDatasetType:
    """The validator's evaluation dataset type for the task; a system prompt override replaces the task's own."""
    dataset_type = await evaluation_dataset_type(task, psql_db)
    if system_prompt_override is not None:
        dataset_type = dataset_type.model_copy(update={"system_prompt": system_prompt_override})
    return dataset_type


async def main() -> None:
    parser = argparse.ArgumentParser(description="Score repos on a GRPO task with the absolute-scoring evaluator")
    parser.add_argument("task_id", type=UUID)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--gpu-ids", type=int, nargs="+", default=[0])
    parser.add_argument("--score-base", action="store_true", help="Also score the task's model")
    parser.add_argument("--system-prompt-file", type=Path, default=None, help="Override the task's system prompt")
    args = parser.parse_args()

    load_dotenv(".vali.env")
    system_prompt_override = args.system_prompt_file.read_text() if args.system_prompt_file else None
    original_model, test_data, dataset_type = await load_task(args.task_id, system_prompt_override)
    if not test_data:
        raise ValueError(f"GRPO task {args.task_id} has no test data")

    with tempfile.TemporaryDirectory(prefix="grpo-absolute-") as work_dir:
        dataset = await download_s3_file(test_data, save_path=work_dir)
        results = await run_evaluation_docker_grpo(
            dataset,
            args.models,
            original_model,
            dataset_type,
            FileFormat.JSON,
            args.gpu_ids,
            absolute_scoring=True,
            seed_key=str(args.task_id),
            score_base_model=args.score_base,
        )

    for repo, result in results.results.items():
        if isinstance(result, EvaluationResultText):
            capped = result.grpo.capped_rate
            print(f"{repo}: score {result.eval_loss:.4f}, capped {capped:.1%}, fingerprint {result.eval_set_fingerprint}")
        else:
            print(f"{repo}: {type(result).__name__}: {result}")


if __name__ == "__main__":
    asyncio.run(main())

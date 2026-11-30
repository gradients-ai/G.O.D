"""Score model repos on a GRPO task with the absolute-scoring evaluator, in Docker on local GPUs.

Usage:
    python -m ops.tools.evaluation.manual_grpo_absolute_eval <task_id> <model_repo> [<model_repo> ...]
        [--gpu-ids 0] [--score-base] [--system-prompt-file PATH]

Reads the task's model, test data, prompt and extra columns and reward functions from the validator database
(DATABASE_URL, e.g. from .vali.env), downloads the test data and runs gradientsio/grpo-evaluator:basilica through
validator.evaluation.local_evaluation.run_evaluation_docker_grpo(absolute_scoring=True), one container per repo. The
sampling seeds are keyed by the task id, as the validator keys them. --score-base also scores the task's model and logs
its result. --system-prompt-file sets the system prompt the task's dataset type carries.

Side effects: pulls the image if it is missing, downloads models into the local Hugging Face cache, prints each repo's
result. Writes nothing to the database.
"""

import argparse
import asyncio
import os
import tempfile
from pathlib import Path
from uuid import UUID

import asyncpg
from dotenv import load_dotenv

from core.downloads import download_s3_file
from core.logging import get_logger
from core.models.dataset_models import FileFormat
from core.models.dataset_models import GrpoDatasetType
from core.models.payload_models import EvaluationResultText
from core.models.reward_models import RewardFunction
from validator.evaluation.local_evaluation import run_evaluation_docker_grpo


logger = get_logger(__name__)

TASK_QUERY = """
    SELECT t.model_id, t.test_data, gt.field_prompt, gt.extra_column
    FROM tasks t
    JOIN grpo_tasks gt ON t.task_id = gt.task_id
    WHERE t.task_id = $1
"""
REWARD_QUERY = """
    SELECT rf.reward_id, rf.reward_func, gtf.reward_weight, rf.func_hash, rf.is_generic
    FROM grpo_task_functions gtf
    JOIN reward_functions rf ON gtf.reward_id = rf.reward_id
    WHERE gtf.task_id = $1
    ORDER BY rf.reward_id
"""


async def load_task(task_id: UUID, system_prompt: str | None) -> tuple[str, str, GrpoDatasetType]:
    """(model id, test data url, dataset type) of the task."""
    connection = await asyncpg.connect(os.environ["DATABASE_URL"])
    try:
        task = await connection.fetchrow(TASK_QUERY, task_id)
        if task is None:
            raise ValueError(f"GRPO task {task_id} not found")
        reward_rows = await connection.fetch(REWARD_QUERY, task_id)
    finally:
        await connection.close()
    reward_functions = [
        RewardFunction(
            reward_id=str(row["reward_id"]),
            reward_func=row["reward_func"],
            reward_weight=float(row["reward_weight"]),
            func_hash=row["func_hash"],
            is_generic=row["is_generic"],
        )
        for row in reward_rows
    ]
    dataset_type = GrpoDatasetType(
        field_prompt=task["field_prompt"],
        extra_column=task["extra_column"],
        reward_functions=reward_functions,
        system_prompt=system_prompt,
    )
    return task["model_id"], task["test_data"], dataset_type


async def main() -> None:
    parser = argparse.ArgumentParser(description="Score repos on a GRPO task with the absolute-scoring evaluator")
    parser.add_argument("task_id", type=UUID)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--gpu-ids", type=int, nargs="+", default=[0])
    parser.add_argument("--score-base", action="store_true", help="Also score the task's model")
    parser.add_argument("--system-prompt-file", type=Path, default=None)
    args = parser.parse_args()

    load_dotenv(".vali.env")
    system_prompt = args.system_prompt_file.read_text() if args.system_prompt_file else None
    original_model, test_data, dataset_type = await load_task(args.task_id, system_prompt)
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

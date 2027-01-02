"""The round task of a Cascade tournament stage (stages.py): IF, maths and code alike.

Kept here rather than in the synthetic task scheduler: a stage task reads only the stage's frozen file set, never the
content service's live Affine builds (create_affine_grpo_task is not used).
"""

from datetime import datetime
from datetime import timedelta

import validator.infrastructure.service_constants as service_cst
from core.constants.environments import TrainingStartPoint
from core.logging import get_logger
from core.models.dataset_models import FileFormat
from core.models.task_models import TaskStatus
from validator.app.config import Config
from validator.db.sql.tasks import add_task
from validator.side_tournament import stage_data
from validator.side_tournament import stages
from validator.tasks.models import GrpoRawTask
from validator.tasks.models import RawTask
from validator.tournament import constants as t_cst


logger = get_logger(__name__)


async def create_side_stage_task(
    config: Config,
    stage: stages.Stage | str,
    hours: float,
    source_ref: str | None = None,
) -> RawTask:
    """A GrpoRawTask on AFFINE_GRPO_MODEL_ID from the stage's frozen file set (stage_data: its questions file at a presigned
    url, the task's train and test file both, which prep presigns again and cuts), graded by the stage's reward function
    (stages.reward_function_factory), with the stage's extra GRPO columns and system prompt (StageSpec.rollouts_column,
    sft_column, system_prompt): maths keeps the Affine build's rollouts and SFT columns and Affine's system prompt; IF and
    code have neither (their instructions are in each prompt). Its ds is the file set's source_ref; a source_ref given
    (the pool's) that is not it raises ValueError and stores nothing. Every stage task is OWN_PREVIOUS_ROUND (the 2xH100
    pin, the model-prep skip and the full-weights evaluation). Raises stages.StageDatasetNotConfigured (a
    NotImplementedError) while the stage's file set has no version.
    """
    stage = stages.as_stage(stage)
    item = stages.spec(stage)
    files = await stage_data.stage_files(stage)
    if source_ref is not None and source_ref != files.source_ref:
        raise ValueError(f"The {stage.value} question set is {files.source_ref}, the pool was drawn from {source_ref}")
    current_time = datetime.utcnow()
    task = GrpoRawTask(
        model_id=t_cst.AFFINE_GRPO_MODEL_ID,
        ds=files.source_ref,
        file_format=FileFormat.S3,
        training_data=files.url,
        test_data=files.url,
        field_prompt="prompt",
        extra_column="extra",
        field_rollouts=item.rollouts_column,
        field_sft=item.sft_column,
        system_prompt=stages.system_prompt(stage),
        reward_functions=[stages.reward_function_factory(stage)(reward_weight=1.0)],
        status=TaskStatus.PENDING,
        is_organic=False,
        created_at=current_time,
        termination_at=current_time + timedelta(hours=hours),
        hours_to_complete=hours,
        account_id=service_cst.NULL_ACCOUNT_ID,
        yarn_factor=None,
        augmentation_config=None,
        training_start_point=TrainingStartPoint.OWN_PREVIOUS_ROUND,
    )
    task = await add_task(task, config.psql_db)
    logger.info(f"SIDE_STAGE_TASK: saved {stage.value} task {task.task_id} on {task.model_id}, ds={task.ds}, hours={hours}")
    return task

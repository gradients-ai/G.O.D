"""GPU requirement computation for tournament evaluation and training."""

from core.constants.environments import TrainingStartPoint
from core.logging import get_logger
from core.models.task_models import TaskType
from validator.side_tournament import stages as _side_stages
from validator.tasks.models import AnyTypeRawTask
from validator.tasks.models import EnvRawTask
from validator.tasks.models import InstructTextRawTask
from validator.tasks.requests import get_model_num_params
from validator.tournament.constants import AFFINE_GRPO_MODEL_ID
from validator.tournament.models import GpuRequirement


logger = get_logger(__name__)

TOURNAMENT_GPU_THRESHOLD_FOR_2X_H100 = 4.0
TOURNAMENT_GPU_THRESHOLD_FOR_4X_H100 = 12.0
TOURNAMENT_GPU_THRESHOLD_FOR_8X_H100 = 40.0
TOURNAMENT_DPO_GPU_MULTIPLIER = 3
TOURNAMENT_GRPO_GPU_MULTIPLIER = 2
TOURNAMENT_KL_GPU_MULTIPLIER = 2
# The Cascade tournament's round shape, GPUs and training hours per entrant (WanderingWeights, 2027-01-01 and 2027-01-02;
# everything fits one 8x H100 box). Change a round's shape here only (he may move R1 to 1 GPU x 2 h):
#   round 1 (IF, every entrant, in batches on the box)     SIDE_R1_GPU_REQUIREMENT x SIDE_R1_HOURS
#   round 2 (maths, R1's top 9, in batches on the box)     SIDE_R2_GPU_REQUIREMENT x SIDE_R2_HOURS
#   code round (the final, R2's top 3, all at once)        SIDE_FINAL_GPU_REQUIREMENT x SIDE_FINAL_HOURS
# The final's finalists (stages.FINAL_FIELD, 3) train side by side: 3 x 2 H100 = 6 of the box's SIDE_BOX_GPU_COUNT, in one
# window of SIDE_FINAL_HOURS, with 2 GPUs spare (checked below).
# A side round task is told apart by its stage (the task's ds, side_stage_of_ds), so two rounds may share their hours.
SIDE_R1_GPU_REQUIREMENT = GpuRequirement.H100_2X
SIDE_R1_HOURS = 1.0
SIDE_R2_GPU_REQUIREMENT = GpuRequirement.H100_2X
SIDE_R2_HOURS = 2.0
SIDE_FINAL_GPU_REQUIREMENT = GpuRequirement.H100_2X
SIDE_FINAL_HOURS = 4.0  # placeholder (WanderingWeights, 2027-01-01)
SIDE_MAX_GPU_COUNT = 4  # "absolute max is 4x" per entrant
SIDE_BOX_GPU_COUNT = 8  # the Cascade tournament's training box: one 8x H100
# stage value (validator/side_tournament/stages.Stage) -> its round's GPUs per entrant
SIDE_STAGE_GPU_REQUIREMENTS: dict[str, GpuRequirement] = {
    "if": SIDE_R1_GPU_REQUIREMENT,
    "maths": SIDE_R2_GPU_REQUIREMENT,
    "code": SIDE_FINAL_GPU_REQUIREMENT,
}
if any(item.gpu_count > SIDE_MAX_GPU_COUNT for item in SIDE_STAGE_GPU_REQUIREMENTS.values()):
    raise ValueError(f"A Cascade round is set above {SIDE_MAX_GPU_COUNT} GPUs per entrant")
if _side_stages.FINAL_FIELD * SIDE_FINAL_GPU_REQUIREMENT.gpu_count > SIDE_BOX_GPU_COUNT:
    raise ValueError(f"The Cascade final's {_side_stages.FINAL_FIELD} finalists do not fit one {SIDE_BOX_GPU_COUNT}-GPU box")


def side_stage_of_ds(ds: str | None) -> str | None:
    """The Cascade stage of a side round task from its ds ("side-<stage>:<version>", stages.StageDataset.source_ref), or
    None for any other task."""
    if not ds or not ds.startswith("side-") or ":" not in ds:
        return None
    stage = ds[len("side-") : ds.index(":")]
    return stage if stage in SIDE_STAGE_GPU_REQUIREMENTS else None


def is_side_final_task(
    task_type: TaskType,
    model_id: str | None,
    training_start_point: TrainingStartPoint | None,
    hours_to_complete: float | None,
) -> bool:
    """Whether a task is the side tournament's final: the Affine GRPO task on OWN_PREVIOUS_ROUND of SIDE_FINAL_HOURS or more."""
    return (
        task_type == TaskType.GRPOTASK
        and model_id == AFFINE_GRPO_MODEL_ID
        and training_start_point == TrainingStartPoint.OWN_PREVIOUS_ROUND
        and hours_to_complete is not None
        and hours_to_complete >= SIDE_FINAL_HOURS
    )


def get_tournament_gpu_requirement(
    task_type: TaskType,
    model_params_count: int,
    model_id: str | None = None,
    gpu_multiplier: int | None = None,
    use_kl: bool = False,
    training_start_point: TrainingStartPoint | None = None,
    environment_count: int | None = None,
    hours_to_complete: float | None = None,
    side_stage: str | None = None,
) -> GpuRequirement:
    """Compute GPU requirement based on model size, task type, and optional multiplier.

    When ``use_kl`` is set (instruct KL tasks), the effective model size is scaled by
    TOURNAMENT_KL_GPU_MULTIPLIER to account for the frozen reference model held resident
    alongside the trainable model.

    Continuous-SFT gets a FIXED 2xH100, checked first so we never hit the (gated/custom-arch)
    HuggingFace param fetch below. So does a GRPO task on AFFINE_GRPO_MODEL_ID (the Affine GRPO task), which the
    doubled GRPO size would otherwise put on 4xH100.

    A Cascade round task (OWN_PREVIOUS_ROUND, side_stage from its ds) gets its round's SIDE_STAGE_GPU_REQUIREMENTS.
    """
    if training_start_point == TrainingStartPoint.CONTINUOUS_SFT:
        return GpuRequirement.H100_2X

    if training_start_point == TrainingStartPoint.OWN_PREVIOUS_ROUND and side_stage in SIDE_STAGE_GPU_REQUIREMENTS:
        return SIDE_STAGE_GPU_REQUIREMENTS[side_stage]

    if is_side_final_task(task_type, model_id, training_start_point, hours_to_complete):
        return SIDE_FINAL_GPU_REQUIREMENT

    if task_type == TaskType.GRPOTASK and model_id == AFFINE_GRPO_MODEL_ID:
        return GpuRequirement.H100_2X

    if task_type == TaskType.IMAGETASK:
        return GpuRequirement.H100_1X

    if task_type == TaskType.ENVIRONMENTTASK and gpu_multiplier is None:
        return GpuRequirement.H100_4X

    if not model_params_count and model_id:
        logger.info(f"model_params_count is {model_params_count}, fetching from HuggingFace for model {model_id}")
        try:
            model_params_count = get_model_num_params(model_id)
            logger.info(f"Fetched model_params_count: {model_params_count} for model {model_id}")
        except Exception:
            model_params_count = 0

        if not model_params_count:
            logger.warning(f"Could not determine model size for {model_id}, defaulting to H100_1X")
            return GpuRequirement.H100_1X

    params_b = model_params_count / 1_000_000_000

    if task_type == TaskType.DPOTASK:
        params_b *= TOURNAMENT_DPO_GPU_MULTIPLIER
    elif task_type == TaskType.GRPOTASK:
        params_b *= TOURNAMENT_GRPO_GPU_MULTIPLIER
    elif task_type == TaskType.ENVIRONMENTTASK and gpu_multiplier is not None:
        params_b *= gpu_multiplier

    if use_kl:
        params_b *= TOURNAMENT_KL_GPU_MULTIPLIER

    if params_b <= TOURNAMENT_GPU_THRESHOLD_FOR_2X_H100:
        return GpuRequirement.H100_1X
    elif params_b <= TOURNAMENT_GPU_THRESHOLD_FOR_4X_H100:
        return GpuRequirement.H100_2X
    elif params_b <= TOURNAMENT_GPU_THRESHOLD_FOR_8X_H100:
        return GpuRequirement.H100_4X
    else:
        return GpuRequirement.H100_8X


def get_task_gpu_requirement(task: AnyTypeRawTask) -> GpuRequirement:
    """Compute a task's GPU requirement, including environment-count scaling."""
    return get_tournament_gpu_requirement(
        task.task_type,
        task.model_params_count,
        task.model_id,
        use_kl=task.use_kl if isinstance(task, InstructTextRawTask) else False,
        training_start_point=task.training_start_point,
        hours_to_complete=task.hours_to_complete,
        side_stage=side_stage_of_ds(getattr(task, "ds", None)),
        environment_count=len(task.environment_names) if isinstance(task, EnvRawTask) else None,
    )

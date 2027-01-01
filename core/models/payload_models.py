import logging
import re
from datetime import datetime
from enum import Enum
from typing import Literal
from uuid import UUID
from uuid import uuid4

from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import field_validator
from pydantic import model_validator

from core.constants.datasets import MAX_IMAGE_TEXT_PAIRS
from core.constants.datasets import MIN_IMAGE_TEXT_PAIRS
from core.constants.environments import EnvironmentName
from core.constants.training import YARN_VALID_FACTORS
from core.git import validate_github_repo_url
from core.models.dataset_models import ChatTemplateDatasetType
from core.models.dataset_models import EnvironmentDatasetType
from core.models.dataset_models import FileFormat
from core.models.dataset_models import GrpoDatasetType
from core.models.dataset_models import ImageTextPair
from core.models.dataset_models import InstructTextDatasetType
from core.models.dataset_models import TextDatasetType
from core.models.grpo_eval_models import GrpoEvalReport
from core.models.image_models import ImageModelType
from core.models.image_models import ImageTrainingMode
from core.models.image_models import supports_image_training_mode
from core.models.model_prep_models import AugmentationCalibration
from core.models.model_prep_models import AugmentationConfig
from core.models.model_prep_models import BaselineStats
from core.models.quant_artifact_models import QuantDecodeRequest
from core.models.quant_artifact_models import QuantDecodeResult
from core.models.quant_models import QuantCalibrationRequest
from core.models.quant_models import QuantEvalGpu
from core.models.quant_models import QuantFreeformRule
from core.models.quant_models import QuantPenaltyUnit
from core.models.quant_models import QuantReferenceScore
from core.models.quant_models import QuantTarget
from core.models.quant_models import QuantTaskSpec
from core.models.reward_models import RewardFunction
from core.models.task_models import QUANT_TASK_TYPES
from core.models.task_models import MinerTaskResult
from core.models.task_models import TaskMinerResult
from core.models.task_models import TaskStatus
from core.models.task_models import TaskType


logger = logging.getLogger(__name__)

FREEFORM_TARGET_FIELDS = ("bar_cap", "bar", "knee", "knee_loss", "penalty_curvature", "cap", "cap_loss")
# A free Affine compression task's target (penalty_unit "pass_rate") states its line as a loss and a pass rate, and no ratio.
PASS_RATE_TARGET_FIELDS = (
    "bar", "knee_loss", "cap_loss", "allowed_pass_rate_drop", "min_pass_rate", "pass_rate_test_confidence"
)
# Freeform-only target fields a freeform target may leave unset (a ratio task states no nats budget).
FREEFORM_OPTIONAL_TARGET_FIELDS = (
    "penalty_unit",
    "budget_nats",
    "cap_nats",
    "penalty_curvature_nats",
    "allowed_pass_rate_drop",
    "min_pass_rate",
    "pass_rate_test_confidence",
)


class TrainRequest(BaseModel):
    model: str = Field(..., description="Name or path of the model to be trained", min_length=1)
    task_id: str
    hours_to_complete: float
    expected_repo_name: str | None = None
    baseline_stats: BaselineStats | None = None


class TrainRequestText(TrainRequest):
    dataset: str = Field(
        ...,
        description="Path to the dataset file or Hugging Face dataset name",
        min_length=1,
    )
    dataset_type: TextDatasetType
    file_format: FileFormat
    use_kl: bool = False
    kl_coef: float | None = None


class TrainRequestQuant(TrainRequest):
    model_config = ConfigDict(extra="forbid")

    dataset: str = Field(
        ...,
        description="Path to the dataset file or Hugging Face dataset name",
        min_length=1,
    )
    # The held-out loss is read like instruct/chat text; an Affine compression task carries the Affine GRPO columns.
    dataset_type: InstructTextDatasetType | ChatTemplateDatasetType | GrpoDatasetType
    file_format: FileFormat
    task_type: TaskType
    quant_spec: QuantTaskSpec | None = Field(
        None,
        description=(
            "Fixed track only: one format for all layers, mixed precision under a bits budget (kind=mixed) or one MLX "
            "format (kind=mlx); None for freeform"
        ),
    )
    decode: QuantDecodeRequest | None = Field(
        None, description="Freeform only: decode the uploaded artifact on the trainer; None skips the decode"
    )
    quant_target: QuantTarget = Field(
        ..., description="The miner's published reference bar (bar fields freeform only); every compression task has one"
    )
    calibration: QuantCalibrationRequest = Field(
        ...,
        description=(
            "The calibration rows the trainer hands the miner; every compression task has them, with the reference's losses "
            "on them except on an Affine compression task (GRPO columns, graded by pass rate)"
        ),
    )

    @field_validator("task_type")
    @classmethod
    def validate_task_type(cls, v: TaskType) -> TaskType:
        if v not in QUANT_TASK_TYPES:
            raise ValueError(f"task_type must be one of {sorted(t.value for t in QUANT_TASK_TYPES)}")
        return v

    @model_validator(mode="after")
    def validate_quant_spec(self) -> "TrainRequestQuant":
        if self.task_type == TaskType.QUANTFIXEDTASK and self.quant_spec is None:
            raise ValueError("QuantFixedTask requires quant_spec")
        if self.task_type == TaskType.QUANTFREEFORMTASK and self.quant_spec is not None:
            raise ValueError("QuantFreeformTask must not set quant_spec")
        return self

    @model_validator(mode="after")
    def validate_quant_target(self) -> "TrainRequestQuant":
        target = self.quant_target
        if target is None:  # only a StoredTrainRequestQuant
            return self
        freeform_values = [getattr(target, name) for name in FREEFORM_TARGET_FIELDS]
        optional_values = [getattr(target, name) for name in FREEFORM_OPTIONAL_TARGET_FIELDS]
        if self.task_type == TaskType.QUANTFIXEDTASK and any(value is not None for value in freeform_values + optional_values):
            raise ValueError(
                f"QuantFixedTask quant_target must not set {', '.join(FREEFORM_TARGET_FIELDS + FREEFORM_OPTIONAL_TARGET_FIELDS)}"
            )
        if self.task_type != TaskType.QUANTFREEFORMTASK:
            return self
        required = PASS_RATE_TARGET_FIELDS if target.penalty_unit == QuantPenaltyUnit.PASS_RATE else FREEFORM_TARGET_FIELDS
        if any(getattr(target, name) is None for name in required):
            raise ValueError(f"QuantFreeformTask quant_target requires {', '.join(required)}")
        return self

    @model_validator(mode="after")
    def validate_calibration_reference(self) -> "TrainRequestQuant":
        """The reference's losses on the calibration rows are required on every compression task scored on loss; an
        Affine compression task (GRPO columns) is graded by pass rate and has none."""
        calibration = self.calibration
        if calibration is None or calibration.reference is not None or isinstance(self.dataset_type, GrpoDatasetType):
            return self
        if isinstance(self, StoredTrainRequestQuant):  # an old job stored without reference losses
            return self
        raise ValueError("calibration.reference is required on a compression task that is not an Affine compression task")


class TrainRequestGrpo(TrainRequest):
    dataset: str = Field(
        ...,
        description="Path to the dataset file or Hugging Face dataset name",
        min_length=1,
    )
    dataset_type: GrpoDatasetType
    file_format: FileFormat


class TrainRequestEnvironment(TrainRequest):
    dataset: str = Field(
        ...,
        description="Path to the dataset file or Hugging Face dataset name",
        min_length=1,
    )
    dataset_type: EnvironmentDatasetType
    file_format: FileFormat


class TrainRequestImage(TrainRequest):
    model_config = ConfigDict(protected_namespaces=())
    dataset_zip: str = Field(
        ...,
        description="Link to dataset zip file",
        min_length=1,
    )
    model_type: ImageModelType = ImageModelType.FLUX
    training_mode: ImageTrainingMode = ImageTrainingMode.TEXT_TO_IMAGE
    trigger_word: str | None = None

    @model_validator(mode="after")
    def validate_model_training_mode(self):
        if not supports_image_training_mode(self.model_type, self.training_mode):
            raise ValueError(f"{self.model_type.value} does not support {self.training_mode.value} training")
        return self


class StoredQuantCalibrationRequest(QuantCalibrationRequest):
    """A calibration request as read back from the trainer's task history: an old job's may have no reference."""


class StoredTrainRequestQuant(TrainRequestQuant):
    """A quant request as read back from the trainer's task history: older jobs may have no calibration, no calibration
    reference or no target. Such a job is only read (its status, its decode result), never started again; live requests use
    TrainRequestQuant."""

    quant_target: QuantTarget | None = Field(None, description="None on a job stored without a target")
    calibration: StoredQuantCalibrationRequest | None = Field(None, description="None on a job stored without calibration")


def _stored_quant_request_is_complete(training_data: dict) -> bool:
    """Whether a stored quant job carries the target, the calibration and the calibration reference (none on an Affine
    compression task, whose dataset_type is GRPO columns), so it validates strict."""
    calibration = training_data.get("calibration")
    dataset_type = training_data.get("dataset_type")
    is_affine = isinstance(dataset_type, dict) and "reward_functions" in dataset_type
    return (
        training_data.get("quant_target") is not None
        and isinstance(calibration, dict)
        and (calibration.get("reference") is not None or is_affine)
    )


def _is_quant_task_type(value) -> bool:
    try:
        return TaskType(value) in QUANT_TASK_TYPES
    except ValueError:
        return False


class TrainerProxyRequest(BaseModel):
    training_data: TrainRequestImage | TrainRequestQuant | TrainRequestText
    github_repo: str
    gpu_ids: list[int]
    hotkey: str
    github_commit_hash: str | None = None
    github_token: str | None = None
    requested_datasets: list[str] | None = None
    prebuilt_image: str | None = Field(
        default=None,
        description=(
            "The job's image, built before training on the image build box, as registry/repo@sha256:digest. The trainer "
            "pulls and runs it; it never builds the repository's Dockerfile, so its training endpoint refuses a request "
            "without one. None only on requests the trainer rebuilds from its job history (the decode re-run)."
        ),
        examples=["203.0.113.10:5000/god/trainers@sha256:4eabcff204e555b1db0f13b07bf37ead6098a9d8df806cdb8141647c64abc7bf"],
    )

    @field_validator("github_repo")
    @classmethod
    def validate_github_repo(cls, value: str) -> str:
        return validate_github_repo_url(value)

    @model_validator(mode="before")
    @classmethod
    def validate_quant_payload_strictly(cls, data):
        """A quant payload must validate as TrainRequestQuant or fail: the union would otherwise fall back to
        TrainRequestText (which ignores unknown fields) and silently train plain SFT."""
        if isinstance(data, dict):
            training_data = data.get("training_data")
            if isinstance(training_data, dict) and _is_quant_task_type(training_data.get("task_type")):
                return {**data, "training_data": TrainRequestQuant.model_validate(training_data)}
        return data


class TrainerJob(BaseModel):
    """Base for any job running on a trainer that occupies GPUs."""

    job_type: str
    gpu_ids: list[int]
    status: TaskStatus
    started_at: datetime | None = None
    finished_at: datetime | None = None
    container_name: str | None = None
    logs: list[str] = []


class TrainerCancelRequest(BaseModel):
    """The validator asks a trainer to stop one running training (a boss-round task closed while it trained)."""

    task_id: str
    hotkey: str
    reason: str


# A prebuilt tournament image as the validator hands it out: `<host[:port]>/god/trainers@sha256:<digest>` (the one
# registry repository of validator/tournament/image_builds.py, REGISTRY_REPOSITORY).
PREBUILT_TRAINER_IMAGE_PATTERN = re.compile(r"[A-Za-z0-9.-]+(:[0-9]{1,5})?/god/trainers@sha256:[0-9a-f]{64}")
TRAINER_PREPULL_MAX_IMAGES = 80


class TrainerPrepullStatus(str, Enum):
    QUEUED = "queued"
    PULLING = "pulling"
    PULLED = "pulled"
    FAILED = "failed"  # the pull failed; queued again by the next request that names it
    SKIPPED_DISK = "skipped_disk"  # too little free space on the Docker root; queued again by the next request


class TrainerPrepullRequest(BaseModel):
    """The validator asks a trainer to pull prebuilt tournament images ahead of the start, so a job finds its image
    on the host. Idempotent: a ref already queued, pulling or pulled is left alone."""

    image_refs: list[str] = Field(
        ...,
        max_length=TRAINER_PREPULL_MAX_IMAGES,
        description="Images to pull, each `<host[:port]>/god/trainers@sha256:<64 hex>`.",
        examples=[["registry.example:5000/god/trainers@sha256:" + "0" * 64]],
    )

    @field_validator("image_refs")
    @classmethod
    def _refs_are_prebuilt_images(cls, refs: list[str]) -> list[str]:
        for ref in refs:
            if not PREBUILT_TRAINER_IMAGE_PATTERN.fullmatch(ref):
                raise ValueError(f"{ref!r} is not a prebuilt image ref (<host[:port]>/god/trainers@sha256:<64 hex>)")
        return list(dict.fromkeys(refs))


class TrainerPrepullResponse(BaseModel):
    """The state of each requested ref after the request (the pulls run in the background)."""

    statuses: dict[str, TrainerPrepullStatus]


class TrainerTaskLog(TrainerJob):
    """Training job tracked in the trainer's task history."""

    job_type: Literal["training"] = "training"
    training_data: TrainRequestImage | TrainRequestQuant | TrainRequestText
    github_repo: str
    hotkey: str
    github_commit_hash: str | None = None
    github_token: str | None = None
    requested_datasets: list[str] | None = None
    wandb_url: str | None = None
    quant_decode: QuantDecodeResult | None = None

    @model_validator(mode="before")
    @classmethod
    def validate_quant_training_data_with_stored_tolerance(cls, data):
        """A quant job stored without a target, a calibration or a calibration reference (null or missing) still loads, as a
        StoredTrainRequestQuant; a stored job that has all three validates as the strict TrainRequestQuant."""
        if isinstance(data, dict):
            training_data = data.get("training_data")
            if isinstance(training_data, dict) and _is_quant_task_type(training_data.get("task_type")):
                request_cls = TrainRequestQuant if _stored_quant_request_is_complete(training_data) else StoredTrainRequestQuant
                return {**data, "training_data": request_cls.model_validate(training_data)}
        return data


class ModelPrepJob(TrainerJob):
    """Model prep job tracked in the trainer's task history."""

    job_type: Literal["model_prep"] = "model_prep"
    task_id: str
    model_id: str
    hotkey: str | None = None  # Set for per-miner preps
    result: "ModelPrepResponse | None" = None

    model_config = ConfigDict(protected_namespaces=())


class TrainingRepoResponse(BaseModel):
    github_repo: str = Field(..., description="The GitHub repository URL: https://github.com/<owner>/<repo>")
    commit_hash: str = Field(..., description="The commit hash of the repository")
    github_token: str | None = Field(default=None, description="Optional GitHub token for private repositories")
    requested_datasets: list[str] | None = Field(
        default=None, description="Optional list of HuggingFace dataset repo IDs from the whitelist"
    )

    @field_validator("github_repo")
    @classmethod
    def validate_github_repo(cls, value: str) -> str:
        return validate_github_repo_url(value)


class EnvConfig(BaseModel):
    """Per-environment config for model prep evaluation.

    num_episodes is retained for compatibility; environment baselines are time-budgeted.
    """

    env_image: str
    env_server_command: list[str] | None = None
    task_id_min: int
    task_id_max: int
    num_episodes: int = 100
    eval_payload_extra: dict | None = None


class ModelPrepRequest(BaseModel):
    task_id: str
    model_id: str
    training_data_url: str
    task_type: str = TaskType.INSTRUCTTEXTTASK.value
    augmentation_config: AugmentationConfig | None = None
    gpu_ids: list[int] = [0]
    reward_functions: list[RewardFunction] | None = None
    env_configs: dict[EnvironmentName, EnvConfig] | None = None
    hotkey: str | None = None  # Per-miner prep key for recovery after restart

    model_config = ConfigDict(protected_namespaces=())


class ModelPrepResponse(BaseModel):
    augmented_model_id: str | None = None
    baseline_stats: BaselineStats | None = None
    augmentation_calibration: AugmentationCalibration | None = None


class DiffusionLosses(BaseModel):
    text_guided_losses: list[float]
    no_text_losses: list[float]


class EvaluationResultImage(BaseModel):
    eval_loss: DiffusionLosses | float
    is_finetune: bool | None = None


class EvaluationResultText(BaseModel):
    is_finetune: bool
    # None only for a quant scored fail, where quant_failure says why the submission was not scored.
    eval_loss: float | None
    # Held-out loss per example, in eval-set order. Emitted by the instruct and DPO evaluators
    # alongside eval_loss, which is unchanged and remains the ranking metric. Consumed only by the
    # paired boss-round comparison. Absent for evaluators that do not produce it, and for results
    # produced before the evaluator emitted it.
    per_example_losses: list[float] | None = None
    eval_set_fingerprint: str | None = None
    # True when EMIT_PER_EXAMPLE_LOSSES was requested but the vector pass failed after eval_loss
    # succeeded. Distinguishes "attempted and failed" from "never emitted" for boss-round fallbacks.
    per_example_losses_failed: bool = False
    # Quant evaluator outputs. quant_failure marks a scored fail: the submission did not load or failed
    # the structural check, so it ranks last on the task rather than counting as an evaluation error.
    quant_failure: str | None = None
    artifact_bytes: int | None = None
    decoder_bytes: int | None = None
    kernel_classes: dict[str, str] | None = None
    eval_gpu: QuantEvalGpu | None = None
    # The bf16 reference scored in the same deployment, set when that deployment's SKU was not cached yet.
    quant_reference: QuantReferenceScore | None = None
    # The same model's score on the task's calibration rows, set when a reference-only deployment was given them too.
    quant_calibration_reference: QuantReferenceScore | None = None
    # GRPO absolute scoring only: samples, capped and empty-answer rates and the generation settings. eval_loss is then
    # the mean sample score (higher is better) and per_example_losses is 1 - each prompt's mean sample score; on an Affine
    # task with IFEval (grpo.ifeval) eval_loss adds 0.5 x the IFEval score and the vector holds weighted entries of both
    # parts, with mean 1.5 - eval_loss.
    grpo: GrpoEvalReport | None = None

    @model_validator(mode="after")
    def validate_missing_loss_is_quant_failure(self) -> "EvaluationResultText":
        if self.eval_loss is None and self.quant_failure is None:
            raise ValueError("eval_loss may only be None for a quant scored fail (quant_failure set)")
        return self


class DockerEvaluationResults(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    results: dict[str, EvaluationResultText | EvaluationResultImage | Exception]
    base_model_params_count: int = 0


class DpoDatasetColumnsResponse(BaseModel):
    field_prompt: str
    field_chosen: str | None = None
    field_rejected: str | None = None


class InstructTextDatasetColumnsResponse(BaseModel):
    field_instruction: str
    field_input: str | None = None
    field_output: str | None = None


class NewTaskRequest(BaseModel):
    account_id: UUID
    hours_to_complete: float = Field(
        ...,
        gt=0,
        description="The number of hours to complete the task (fractional hours allowed, e.g. 0.5)",
        examples=[1, 0.5],
    )
    result_model_name: str | None = Field(None, description="The name to give to a model that is created by this task")
    backend: str = Field(
        default="runpod", description="The backend to use for training: 'runpod' or 'oblivus'", examples=["runpod", "oblivus"]
    )
    yarn_factor: int | None = Field(
        None,
        description=f"YaRN extension factor for extending context length (powers of 2: {YARN_VALID_FACTORS})",
        examples=[2, 4, 8, 16],
    )

    @field_validator("yarn_factor")
    @classmethod
    def validate_yarn_factor(cls, v: int | None) -> int | None:
        if v is None:
            return v
        if not isinstance(v, int):
            raise ValueError("yarn_factor must be an integer")
        if v not in YARN_VALID_FACTORS:
            raise ValueError(f"yarn_factor must be a power of 2: {YARN_VALID_FACTORS}")
        return v


class NewTaskRequestInstructText(NewTaskRequest):
    field_instruction: str = Field(..., description="The column name for the instruction", examples=["instruction"])
    field_input: str | None = Field(None, description="The column name for the input", examples=["input"])
    field_output: str | None = Field(None, description="The column name for the output", examples=["output"])
    field_system: str | None = Field(None, description="The column name for the system (prompt)", examples=["system"])

    ds_repo: str = Field(..., description="The repository for the dataset", examples=["yahma/alpaca-cleaned"])
    file_format: FileFormat = Field(
        FileFormat.HF, description="The format of the dataset", examples=[FileFormat.HF, FileFormat.S3]
    )
    model_repo: str = Field(..., description="The repository for the model", examples=["Qwen/Qwen2.5-Coder-32B-Instruct"])
    format: None = None
    no_input_format: None = None

    # Turn off protected namespace for model
    model_config = ConfigDict(protected_namespaces=())

    @model_validator(mode="before")
    def convert_empty_strings(cls, values: dict) -> dict:
        string_fields = ["field_instruction", "field_input", "field_output", "field_system"]
        for field in string_fields:
            if field in values and isinstance(values[field], str):
                values[field] = values[field].strip() or None
        return values


class NewTaskRequestChat(NewTaskRequest):
    chat_template: str = Field(..., description="The chat template of the dataset", examples=["chatml"])
    chat_column: str | None = Field(None, description="The column name containing the conversations", examples=["conversations"])
    chat_role_field: str | None = Field(None, description="The column name for the role", examples=["from"])
    chat_content_field: str | None = Field(None, description="The column name for the content", examples=["value"])
    chat_user_reference: str | None = Field(None, description="The user reference", examples=["user"])
    chat_assistant_reference: str | None = Field(None, description="The assistant reference", examples=["assistant"])

    ds_repo: str = Field(..., description="The repository for the dataset", examples=["Magpie-Align/Magpie-Pro-300K-Filtered"])
    file_format: FileFormat = Field(
        FileFormat.HF, description="The format of the dataset", examples=[FileFormat.HF, FileFormat.S3]
    )
    model_repo: str = Field(..., description="The repository for the model", examples=["Qwen/Qwen2.5-Coder-32B-Instruct"])

    # Turn off protected namespace for model
    model_config = ConfigDict(protected_namespaces=())

    @model_validator(mode="before")
    def convert_empty_strings(cls, values):
        string_fields = [
            "chat_column",
            "chat_role_field",
            "chat_content_field",
            "chat_user_reference",
            "chat_assistant_reference",
        ]
        for field in string_fields:
            if field in values and isinstance(values[field], str):
                values[field] = values[field].strip() or None
        return values


class NewTaskRequestDPO(NewTaskRequest):
    field_prompt: str = Field(..., description="The column name for the prompt", examples=["prompt"])
    field_system: str | None = Field(None, description="The column name for the system (prompt)", examples=["system"])
    field_chosen: str = Field(..., description="The column name for the chosen response", examples=["chosen"])
    field_rejected: str = Field(..., description="The column name for the rejected response", examples=["rejected"])

    prompt_format: str | None = Field(None, description="The format of the prompt", examples=["{system} {prompt}"])
    chosen_format: str | None = Field(None, description="The format of the chosen response", examples=["{chosen} <|endoftext|>"])
    rejected_format: str | None = Field(
        None, description="The format of the rejected response", examples=["{rejected} <|endoftext|>"]
    )

    ds_repo: str = Field(..., description="The repository for the dataset", examples=["Intel/orca_dpo_pairs"])
    file_format: FileFormat = Field(
        FileFormat.HF, description="The format of the dataset", examples=[FileFormat.HF, FileFormat.S3]
    )
    model_repo: str = Field(..., description="The repository for the model", examples=["Qwen/Qwen2.5-Coder-32B-Instruct"])

    # Turn off protected namespace for model
    model_config = ConfigDict(protected_namespaces=())

    @model_validator(mode="before")
    def convert_empty_strings(cls, values: dict) -> dict:
        string_fields = ["field_prompt", "field_system", "field_chosen", "field_rejected"]
        for field in string_fields:
            if field in values and isinstance(values[field], str):
                values[field] = values[field].strip() or None
        return values


class RewardFunctionReference(BaseModel):
    """Model representing a reference to a reward function by ID"""

    reward_id: str = Field(
        ..., description="UUID of the reward function in the database", examples=["550e8400-e29b-41d4-a716-446655440000"]
    )
    reward_weight: float = Field(..., ge=0, description="Weight for this reward function")


class NewTaskRequestGrpo(NewTaskRequest):
    field_prompt: str = Field(..., description="The column name for the prompt", examples=["prompt"])
    extra_column: str | None = Field(None, description="The column name for the extra data", examples=["extra_data"])

    ds_repo: str = Field(..., description="The repository for the dataset", examples=["trl-lib/tldr"])
    file_format: FileFormat = Field(
        FileFormat.HF, description="The format of the dataset", examples=[FileFormat.HF, FileFormat.S3]
    )
    model_repo: str = Field(..., description="The repository for the model", examples=["Qwen/Qwen2.5-Coder-32B-Instruct"])

    reward_functions: list[RewardFunctionReference]

    # Turn off protected namespace for model
    model_config = ConfigDict(protected_namespaces=())

    @model_validator(mode="before")
    def convert_empty_strings(cls, values: dict) -> dict:
        string_fields = ["field_prompt"]
        for field in string_fields:
            if field in values and isinstance(values[field], str):
                values[field] = values[field].strip() or None
        return values

    @model_validator(mode="after")
    def validate_reward_lists(self) -> "NewTaskRequestGrpo":
        if len(self.reward_functions) == 0:
            raise ValueError("reward_functions must not be empty")
        return self


class NewTaskRequestImage(NewTaskRequest):
    model_config = ConfigDict(protected_namespaces=())
    model_repo: str = Field(..., description="The model repository to use")
    image_text_pairs: list[ImageTextPair] = Field(
        ...,
        description="List of image and text file URL pairs",
        min_length=MIN_IMAGE_TEXT_PAIRS,
        max_length=MAX_IMAGE_TEXT_PAIRS,
    )
    ds_id: str = Field(
        default_factory=lambda: str(uuid4()),
        description="A ds name. The actual dataset is provided via the image_text_pairs",
    )
    model_type: ImageModelType = ImageModelType.FLUX
    training_mode: ImageTrainingMode = ImageTrainingMode.TEXT_TO_IMAGE
    trigger_word: str | None = Field(None, description="Optional trigger word or phrase for image training")

    @model_validator(mode="after")
    def validate_model_training_mode(self):
        if not supports_image_training_mode(self.model_type, self.training_mode):
            raise ValueError(f"{self.model_type.value} does not support {self.training_mode.value} training")
        if self.training_mode == ImageTrainingMode.EDIT and any(
            pair.source_image_url is None for pair in self.image_text_pairs
        ):
            raise ValueError("Every image-edit pair must include source_image_url")
        return self


class NewTaskRequestImageZip(NewTaskRequest):
    model_config = ConfigDict(protected_namespaces=())
    model_repo: str = Field(..., description="The model repository to use")
    ds: str = Field(
        ...,
        description=(
            "Public or presigned URL to a zip file containing image files and matching .txt caption files. "
            "Each image and caption must share the same filename stem."
        ),
    )
    model_type: ImageModelType = ImageModelType.FLUX
    training_mode: ImageTrainingMode = ImageTrainingMode.TEXT_TO_IMAGE
    trigger_word: str | None = Field(None, description="Optional trigger word or phrase for image training")

    @model_validator(mode="after")
    def validate_model_training_mode(self):
        if not supports_image_training_mode(self.model_type, self.training_mode):
            raise ValueError(f"{self.model_type.value} does not support {self.training_mode.value} training")
        return self


class NewTaskWithCustomDatasetRequest(NewTaskRequestInstructText):
    ds_repo: str | None = Field(None, description="Optional: The original repository of the dataset")
    training_data: str = Field(..., description="The prepared training dataset")
    test_data: str | None = Field(None, description="The prepared test dataset")
    file_format: FileFormat = Field(
        FileFormat.S3, description="The format of the dataset", examples=[FileFormat.HF, FileFormat.S3]
    )


class NewTaskWithCustomDatasetRequestChat(NewTaskRequestChat):
    ds_repo: str | None = Field(None, description="Optional: The original repository of the dataset")
    training_data: str = Field(..., description="The prepared training dataset")
    test_data: str | None = Field(None, description="The prepared test dataset")
    file_format: FileFormat = Field(
        FileFormat.S3, description="The format of the dataset", examples=[FileFormat.HF, FileFormat.S3]
    )


class NewTaskResponse(BaseModel):
    success: bool = Field(..., description="Whether the task was created successfully")
    task_id: UUID | None = Field(..., description="The ID of the task")
    created_at: datetime = Field(..., description="The creation time of the task")
    account_id: UUID | None = Field(..., description="The account ID who owns the task")


class TaskResultResponse(BaseModel):
    id: UUID
    miner_results: list[MinerTaskResult] | None


class AllOfNodeResults(BaseModel):
    success: bool
    hotkey: str
    task_results: list[TaskMinerResult] | None


class TaskDetails(BaseModel):
    id: UUID
    account_id: UUID
    status: TaskStatus
    started_at: datetime | None
    finished_at: datetime | None
    created_at: datetime
    hours_to_complete: float
    trained_model_repository: str | None
    task_type: TaskType
    result_model_name: str | None = None


class InstructTextTaskDetails(TaskDetails):
    task_type: TaskType = TaskType.INSTRUCTTEXTTASK
    base_model_repository: str
    ds_repo: str

    field_system: str | None = Field(None, description="The column name for the `system (prompt)`", examples=["system"])
    field_instruction: str = Field(
        ..., description="The column name for the instruction - always needs to be provided", examples=["instruction"]
    )
    field_input: str | None = Field(None, description="The column name for the `input`", examples=["input"])
    field_output: str | None = Field(None, description="The column name for the `output`", examples=["output"])

    # NOTE: ATM can not be defined by the user, but should be able to in the future
    format: None = Field(None, description="The column name for the `format`", examples=["{instruction} {input}"])
    no_input_format: None = Field(
        None, description="If the field_input is not provided, what format should we use? ", examples=["{instruction}"]
    )
    system_format: None = Field(None, description="How to format the `system (prompt)`", examples=["{system}"])

    # Turn off protected namespace for model
    model_config = ConfigDict(protected_namespaces=())


class ChatTaskDetails(TaskDetails):
    task_type: TaskType = TaskType.CHATTASK
    base_model_repository: str
    ds_repo: str

    chat_template: str = Field(..., description="The chat template used", examples=["chatml"])
    chat_column: str | None = Field(None, description="The column name for the chat conversations", examples=["conversations"])
    chat_role_field: str = Field(..., description="The column name to specify the role in the conversation ", examples=["from"])
    chat_content_field: str = Field(..., description="The column name to specify the text content", examples=["value"])
    chat_user_reference: str | None = Field(None, description="The column name to specify the user", examples=["user"])
    chat_assistant_reference: str | None = Field(
        None, description="The column name to specify the assistant", examples=["assistant"]
    )

    # Turn off protected namespace for model
    model_config = ConfigDict(protected_namespaces=())


class DpoTaskDetails(TaskDetails):
    task_type: TaskType = TaskType.DPOTASK
    base_model_repository: str
    ds_repo: str

    field_prompt: str = Field(..., description="The column name for the prompt", examples=["prompt"])
    field_system: str | None = Field(None, description="The column name for the `system (prompt)`", examples=["system"])
    field_chosen: str = Field(..., description="The column name for the chosen response", examples=["chosen"])
    field_rejected: str = Field(..., description="The column name for the rejected response", examples=["rejected"])

    prompt_format: str | None = Field(None, description="The format of the prompt", examples=["{system} {prompt}"])
    chosen_format: str | None = Field(None, description="The format of the chosen response", examples=["{chosen} <|endoftext|>"])
    rejected_format: str | None = Field(
        None, description="The format of the rejected response", examples=["{rejected} <|endoftext|>"]
    )

    # Turn off protected namespace for model
    model_config = ConfigDict(protected_namespaces=())


class GrpoTaskDetails(TaskDetails):
    task_type: TaskType = TaskType.GRPOTASK
    base_model_repository: str
    ds_repo: str

    field_prompt: str = Field(..., description="The column name for the prompt", examples=["prompt"])
    reward_functions: list[RewardFunction]

    # Turn off protected namespace for model
    model_config = ConfigDict(protected_namespaces=())


class EnvironmentTaskDetails(TaskDetails):
    task_type: TaskType = TaskType.ENVIRONMENTTASK
    environment_names: list[EnvironmentName] = []
    base_model_repository: str
    ds_repo: str

    # Turn off protected namespace for model
    model_config = ConfigDict(protected_namespaces=())


class QuantFreeformTaskDetails(TaskDetails, QuantFreeformRule):
    """Public view of a freeform quant task: no dataset, calibration or seed information. The task's loss rule is in
    QuantFreeformRule's fields."""

    task_type: TaskType = TaskType.QUANTFREEFORMTASK
    base_model_repository: str

    model_config = ConfigDict(protected_namespaces=())


class QuantFixedTaskDetails(TaskDetails):
    """Public view of a fixed-format quant task: the format every entrant must produce, nothing internal."""

    task_type: TaskType = TaskType.QUANTFIXEDTASK
    base_model_repository: str
    quant_spec: QuantTaskSpec

    model_config = ConfigDict(protected_namespaces=())


class ImageTaskDetails(TaskDetails):
    task_type: TaskType = TaskType.IMAGETASK
    image_text_pairs: list[ImageTextPair] | None = None
    ds_repo: str | None = None
    base_model_repository: str = Field(..., description="The repository for the model")
    model_type: ImageModelType = ImageModelType.FLUX
    training_mode: ImageTrainingMode = ImageTrainingMode.TEXT_TO_IMAGE
    trigger_word: str | None = None

    model_config = ConfigDict(protected_namespaces=())


class ImageModelInfo(BaseModel):
    model_id: str
    model_type: ImageModelType

    model_config = ConfigDict(protected_namespaces=())


class ImageModelsResponse(BaseModel):
    models: list[ImageModelInfo]


class GpuRequirementSummary(BaseModel):
    gpu_type: str
    count: int
    total_hours: float


class TournamentGpuRequirementsResponse(BaseModel):
    gpu_requirements: list[GpuRequirementSummary]
    total_tasks: int
    total_hours: float


class BenchmarkResult(BaseModel):
    """Individual benchmark result for a participant"""

    copy_task_id: str
    participant_hotkey: str
    tournament_id: str | None
    quality_score: float
    test_loss: float | None
    synth_loss: float | None
    repo: str | None
    completed_at: datetime | None
    created_at: datetime
    model_id: str
    dataset: str
    task_type: str


class BenchmarkRootTaskResults(BaseModel):
    """Results for a specific benchmark root task"""

    root_task_id: str
    model_id: str
    dataset: str
    task_type: str
    results: list[BenchmarkResult]


# Type alias for task details types
AnyTypeTaskDetails = (
    InstructTextTaskDetails
    | ChatTaskDetails
    | ImageTaskDetails
    | DpoTaskDetails
    | GrpoTaskDetails
    | EnvironmentTaskDetails
    | QuantFixedTaskDetails
    | QuantFreeformTaskDetails
)


class DstackRunStatus(BaseModel):
    """Dstack run status response model"""

    status: str = Field(..., description="Run status: submitted, provisioning, running, done, failed, aborted, terminated")
    latest_job_submission: dict | None = None

    def get_status(self) -> str:
        """Get the status string, handling both string and dict formats"""
        if isinstance(self.status, dict):
            return self.status.get("status", "Unknown")
        return str(self.status)

    def is_provisioning(self) -> bool:
        """Check if run is in provisioning state"""
        status = self.get_status().lower()
        return "provisioning" in status or "submitted" in status

    def is_running(self) -> bool:
        """Check if run is in running state"""
        status = self.get_status().lower()
        return "running" in status

    def is_done(self) -> bool:
        """Check if run is done (successfully completed)"""
        status = self.get_status().lower()
        return status == "done"

    def is_failed(self) -> bool:
        """Check if run has failed"""
        status = self.get_status().lower()
        return status in ["failed", "aborted", "terminated"]

    def got_no_offers(self) -> bool:
        """Check if run got no offers"""
        if self.latest_job_submission is None:
            return False
        return self.latest_job_submission.get("status_message", "Unknown") == "no offers"

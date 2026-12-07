"""
Pydantic models for model prep: augmentation config and baseline stats.
Per-type stats models for instruct, DPO, GRPO tasks.
"""

import json
from enum import Enum
from typing import Annotated
from typing import Literal
from typing import Union

from pydantic import BaseModel
from pydantic import Discriminator
from pydantic import Field
from pydantic import Tag
from pydantic import model_validator

from core.constants.environments import EnvironmentName


# --- Augmentation models ---

class ModelPrepResult(BaseModel):
    """Result of LoRA detection and optional merge."""

    effective_model_path: str = Field(description="Path or repo ID to use for loading (merged if LoRA)")
    base_model_id: str | None = Field(default=None, description="Original base model if LoRA was merged")
    was_lora: bool = Field(default=False, description="Whether the input was a LoRA adapter")



class AugmentationType(str, Enum):
    GAUSSIAN_NOISE = "gaussian_noise"
    WEIGHT_SCALING = "weight_scaling"
    MAGNITUDE_PRUNING = "magnitude_pruning"
    LAYER_REINIT = "layer_reinit"


class AugmentationScope(str, Enum):
    SINGLE_LAYER = "single_layer"
    LAYER_TYPE_GROUP = "layer_type_group"
    MULTI_LAYER = "multi_layer"
    ALL_LAYERS = "all_layers"


class AugmentationOpType(str, Enum):
    NOISE = "noise"
    SHUFFLE = "shuffle"
    GAIN = "gain"
    LOWRANK = "lowrank"
    WASH = "wash"


class ShuffleSelector(str, Enum):
    SMALL_MAGNITUDE = "small_magnitude"
    RANDOM = "random"
    ROWS = "rows"


class AugmentationLayerGroup(str, Enum):
    """Layer groups an op can target; the values match the weight-stats group names."""

    ATTENTION_QKV = "attention_qkv"
    ATTENTION_OUTPUT = "attention_output"
    FFN_UP = "ffn_up"
    FFN_DOWN = "ffn_down"


class DepthProfile(BaseModel):
    """Smooth intensity multiplier over depth: clip(1 + sum_k amplitudes[k] * cos(pi * (k + 1) * x + phases[k]), low, high).

    x is the block's position in [0, 1]. Every targeted layer gets a non-zero multiplier, so an op never
    leaves an on/off boundary between neighbouring blocks.
    """

    amplitudes: list[float]
    phases: list[float]
    low: float = 0.3
    high: float = 2.0

    @model_validator(mode="after")
    def same_length(self) -> "DepthProfile":
        if len(self.amplitudes) != len(self.phases):
            raise ValueError("amplitudes and phases must have the same length")
        return self


class AugmentationOp(BaseModel):
    """One weight modification. intensity is the nominal strength, multiplied by the config's damage scale.

    noise: standard deviation of the added noise, relative to the tensor's standard deviation.
    shuffle: fraction of the selector's set (entries, or rows for ROWS) whose magnitudes are permuted.
    gain: fraction of rows and of columns whose norms are exchanged; depth_gain is the amplitude of the per-tensor
        log-offset over depth.
    lowrank: singular value of each added direction, relative to the tensor's largest singular value.
    wash: standard deviation of noise added to every float tensor, relative to the tensor's; never scaled.
    """

    op_type: AugmentationOpType
    intensity: float
    layer_groups: list[AugmentationLayerGroup] = Field(default_factory=list, description="Empty targets every group")
    profile: DepthProfile | None = None
    selector: ShuffleSelector | None = None
    rank: int | None = None
    depth_gain: float | None = None

    @model_validator(mode="after")
    def op_fields_present(self) -> "AugmentationOp":
        if self.op_type == AugmentationOpType.SHUFFLE and self.selector is None:
            raise ValueError("a shuffle op needs a selector")
        if self.op_type == AugmentationOpType.LOWRANK and self.rank is None:
            raise ValueError("a lowrank op needs a rank")
        return self


AUGMENTATION_VERSION_SINGLE = 1
AUGMENTATION_VERSION_MIXED = 2


class AugmentationConfig(BaseModel):
    """Version 1 is one type, scope and intensity. Version 2 is a mix of ops calibrated to a loss target.

    A stored config without a version is version 1.
    """

    version: int = AUGMENTATION_VERSION_SINGLE
    seed: int
    aug_type: AugmentationType | None = None
    scope: AugmentationScope | None = None
    intensity: float | None = None
    ops: list[AugmentationOp] = Field(default_factory=list)
    target_loss_ratio: float | None = Field(default=None, description="Augmented init loss over the base init loss")
    min_loss_increase: float | None = Field(default=None, description="Floor on the init loss increase, in nats")
    damage_scale: float | None = Field(default=None, description="Calibrated multiplier on op intensities; None before prep")

    @model_validator(mode="before")
    @classmethod
    def parse_json_string(cls, data):
        if isinstance(data, str):
            return json.loads(data)
        return data

    @model_validator(mode="after")
    def version_fields_present(self) -> "AugmentationConfig":
        if self.version == AUGMENTATION_VERSION_SINGLE:
            if self.aug_type is None or self.scope is None or self.intensity is None:
                raise ValueError("a version 1 config needs aug_type, scope and intensity")
        elif self.version == AUGMENTATION_VERSION_MIXED:
            if not self.ops or self.target_loss_ratio is None or self.min_loss_increase is None:
                raise ValueError("a version 2 config needs ops, target_loss_ratio and min_loss_increase")
        else:
            raise ValueError(f"unknown augmentation config version: {self.version}")
        return self

    def target_loss(self, base_loss: float) -> float:
        """Init loss the calibrated augmentation aims for, given the base model's init loss."""
        return max(base_loss * self.target_loss_ratio, base_loss + self.min_loss_increase)


class AugmentationCalibration(BaseModel):
    """Outcome of calibrating a version 2 config on the prep trainer. Never sent to training jobs."""

    damage_scale: float
    base_loss: float
    augmented_loss: float
    target_loss: float
    in_band: bool
    steps: int


# --- Shared stats building blocks ---

class SeqLengthDistribution(BaseModel):
    mean: float
    p50: int
    p95: int
    p99: int
    max: int


class LayerGroupWeightStats(BaseModel):
    weight_rms: float
    weight_norm: float
    max_abs: float


class WeightStats(BaseModel):
    by_group: dict[str, LayerGroupWeightStats]


# --- Per-type dataset stats ---

class DatasetStatsBase(BaseModel):
    # Full-dataset token estimate. num_records == 0 marks legacy rows whose
    # total_tokens covered only a small sample and should not drive time budgets.
    total_tokens: int
    num_records: int = 0
    seq_length_distribution: SeqLengthDistribution
    near_duplicate_rate: float
    bits_per_byte: float | None = None
    vocab_size: int
    unique_tokens_in_data: int = 0
    vocab_coverage_ratio: float = 0.0


class InstructDatasetStats(DatasetStatsBase):
    prompt_tokens: int
    completion_tokens: int
    completion_length_distribution: SeqLengthDistribution


class DpoDatasetStats(DatasetStatsBase):
    prompt_tokens: int
    chosen_tokens: int
    rejected_tokens: int
    chosen_length_distribution: SeqLengthDistribution
    rejected_length_distribution: SeqLengthDistribution
    chosen_rejected_length_ratio: float


class GrpoDatasetStats(DatasetStatsBase):
    prompt_tokens: int
    prompt_length_distribution: SeqLengthDistribution


# --- Per-type training dynamics ---

class TrainingDynamicsBase(BaseModel):
    init_loss: float
    init_loss_std: float = 0.0
    activation_rms: dict[str, float]
    output_entropy: float
    output_entropy_std: float = 0.0


class InstructTrainingDynamics(TrainingDynamicsBase):
    masked_completion_loss: float


class DpoTrainingDynamics(TrainingDynamicsBase):
    ref_log_prob_chosen: float
    ref_log_prob_rejected: float
    implicit_reward_gap: float


class GrpoTrainingDynamics(TrainingDynamicsBase):
    baseline_reward_scores: dict[str, float]


# --- Throughput probe ---

class ThroughputStats(BaseModel):
    """Timed fwd+bwd on the loaded model in the prep container."""

    tokens_per_sec: float
    seq_len: int
    micro_batch_size: int
    n_gpus: int
    gpu_name: str = ""


# --- Device probes (quant prep) ---

class DeviceProbeStats(BaseModel):
    """Measurements of the prep device from quant model prep.

    The quant hours price token work with train_tokens_per_sec. The CPU reading is recorded for information
    only. Every field is optional: a probe that fails or is not run leaves its field None. Readers
    ignore unknown keys.
    """

    # Fwd+bwd on the loaded model, same batch shape as ThroughputStats: median over timed windows.
    train_tokens_per_sec: float | None = None
    train_window_tokens_per_sec: list[float] | None = None  # one rate per timed window, in order
    train_timed_seconds: float | None = None  # summed window seconds
    # Host, inside the container (so under its CPU quota). Information only.
    cpu_single_thread_seconds: float | None = None  # fixed numpy workload on one thread; lower is faster
    # Identity.
    gpu_name: str | None = None
    gpu_sm_count: int | None = None
    gpu_vram_gb: float | None = None
    cpu_model: str | None = None
    cpu_count: int | None = None  # CPUs visible to the container
    cpu_quota: float | None = None  # cgroup CPU limit in cores; None when unlimited or unreadable
    ram_gb: float | None = None  # cgroup memory limit, else host RAM
    probe_seconds: float | None = None  # wall time of all the device probes


# --- Per-type baseline stats ---

class InstructBaselineStats(BaseModel):
    task_type: Literal["instruct"] = "instruct"
    dataset: InstructDatasetStats
    weights: WeightStats
    training: InstructTrainingDynamics | None = None  # None for quant prep, which skips the training-dynamics passes
    throughput: ThroughputStats | None = None
    device: DeviceProbeStats | None = None  # quant prep only


class DpoBaselineStats(BaseModel):
    task_type: Literal["dpo"] = "dpo"
    dataset: DpoDatasetStats
    weights: WeightStats
    training: DpoTrainingDynamics
    throughput: ThroughputStats | None = None


class GrpoBaselineStats(BaseModel):
    task_type: Literal["grpo"] = "grpo"
    dataset: GrpoDatasetStats
    weights: WeightStats
    training: GrpoTrainingDynamics
    throughput: ThroughputStats | None = None


# --- Environment stats ---

class EnvBaselineConfig(BaseModel):
    """Per-environment baseline config passed into the model prep container.

    url is the env server sidecar; None for envs baselined in-harness.
    num_episodes is retained for compatibility; environment baselines use a
    model-prep time budget.
    """

    url: str | None = None
    task_id_min: int
    task_id_max: int
    num_episodes: int
    eval_payload_extra: dict | None = None


class EnvStats(BaseModel):
    num_episodes: int
    mean_score: float = 0.0
    std_score: float = 0.0
    min_score: float = 0.0
    max_score: float = 0.0
    median_score: float = 0.0


class EnvBaselineStats(BaseModel):
    task_type: Literal["env"] = "env"
    weights: WeightStats
    env_stats: dict[EnvironmentName, EnvStats]


def _baseline_stats_discriminator(v) -> str:
    if isinstance(v, dict):
        return v.get("task_type", "instruct")
    return getattr(v, "task_type", "instruct")


BaselineStats = Annotated[
    Union[
        Annotated[InstructBaselineStats, Tag("instruct")],
        Annotated[DpoBaselineStats, Tag("dpo")],
        Annotated[GrpoBaselineStats, Tag("grpo")],
        Annotated[EnvBaselineStats, Tag("env")],
    ],
    Discriminator(_baseline_stats_discriminator),
]

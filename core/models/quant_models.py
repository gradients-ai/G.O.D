from enum import Enum
from typing import Any
from typing import Literal

from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import SerializerFunctionWrapHandler
from pydantic import model_serializer
from pydantic import model_validator


QUANT_GROUP_SIZES = frozenset({32, 64, 128})


class QuantActivationFormat(str, Enum):
    BF16 = "bf16"
    INT8 = "int8"
    FP8 = "fp8"


class QuantWeightType(str, Enum):
    """How quantised weights are encoded: integers, or 4-bit floats (E2M1) with NVFP4 or MXFP4 block scales."""

    INT = "int"
    NVFP4 = "nvfp4"
    MXFP4 = "mxfp4"


class QuantFloatWeightLayout(BaseModel):
    """The fixed group size and scale dtype of a 4-bit float weight type."""

    model_config = ConfigDict(frozen=True)

    group_size: int
    scale_dtype: str
    label: str


QUANT_FLOAT_WEIGHT_LAYOUTS: dict[QuantWeightType, QuantFloatWeightLayout] = {
    QuantWeightType.NVFP4: QuantFloatWeightLayout(group_size=16, scale_dtype="float8_e4m3fn", label="NVFP4"),
    QuantWeightType.MXFP4: QuantFloatWeightLayout(group_size=32, scale_dtype="float8_e8m0fnu", label="MXFP4"),
}
QUANT_INT_SCALE_DTYPE = "bfloat16"


class QuantFixedSpec(BaseModel):
    """The weight/activation format a fixed-track quant task requires every entrant to produce.

    weight_type is left out of the serialised spec when it is int, so an integer format's JSON has the same bytes
    with or without the field.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    weight_bits: int = Field(ge=2, le=8)
    weight_type: QuantWeightType = QuantWeightType.INT
    activation: QuantActivationFormat
    group_size: int
    symmetric: bool
    scale_dtype: Literal["bfloat16", "float8_e4m3fn", "float8_e8m0fnu"] = "bfloat16"
    kv_cache_dtype: Literal["bfloat16"] = "bfloat16"
    act_order: Literal[False] = False  # no g_idx / act-order reordering

    @model_validator(mode="after")
    def validate_layout(self) -> "QuantFixedSpec":
        float_layout = QUANT_FLOAT_WEIGHT_LAYOUTS.get(self.weight_type)
        if float_layout is None:
            if self.group_size not in QUANT_GROUP_SIZES:
                raise ValueError(f"group_size must be one of {sorted(QUANT_GROUP_SIZES)}")
            if self.scale_dtype != QUANT_INT_SCALE_DTYPE:
                raise ValueError(f"integer weights take {QUANT_INT_SCALE_DTYPE} scales")
            return self
        expected = (4, QuantActivationFormat.BF16, float_layout.group_size, True, float_layout.scale_dtype)
        actual = (self.weight_bits, self.activation, self.group_size, self.symmetric, self.scale_dtype)
        if actual != expected:
            raise ValueError(
                f"{self.weight_type.value} weights are 4-bit, bf16 activations, group {float_layout.group_size}, "
                f"symmetric, {float_layout.scale_dtype} scales"
            )
        return self

    @model_serializer(mode="wrap")
    def serialize_without_default_weight_type(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data = handler(self)
        if self.weight_type == QuantWeightType.INT:
            data.pop("weight_type", None)
        return data

    @property
    def is_float(self) -> bool:
        return self.weight_type in QUANT_FLOAT_WEIGHT_LAYOUTS

    @property
    def name(self) -> str:
        """Short label, e.g. W4A16-sym-g128, W4A8fp8-sym-g128 or NVFP4A16-g16."""
        if self.is_float:
            return f"{QUANT_FLOAT_WEIGHT_LAYOUTS[self.weight_type].label}A16-g{self.group_size}"
        if self.activation == QuantActivationFormat.BF16:
            activation = "A16"
        else:
            activation = f"A8{self.activation.value}"
        symmetry = "sym" if self.symmetric else "asym"
        return f"W{self.weight_bits}{activation}-{symmetry}-g{self.group_size}"


class QuantEvalSku(BaseModel):
    """A GPU SKU quant evals may run on: torch's device name and SM count must both match."""

    label: str
    device_name: str
    sm_count: int
    runpod_gpu_type: str


class QuantEvalGpu(BaseModel):
    """The GPU a quant submission was scored on.

    name and sm_count are what the container read; sku is the allowed SKU label they matched, or None
    when QUANT_EVAL_ALLOW_ANY_GPU admitted an unlisted GPU (override True). Neither is set by the probe.
    """

    name: str
    sm_count: int
    sku: str | None = None
    override: bool = False

    @property
    def reference_key(self) -> str:
        """What the per-SKU bf16 reference cache is keyed by: the SKU label, or the raw GPU for an override,
        so a test-box result is normalised by a reference from the same unlisted GPU and never by a prod SKU's."""
        return self.sku if self.sku is not None else f"override:{self.name}/{self.sm_count}"


class QuantReferenceScore(BaseModel):
    """The bf16 reference model scored in the same deployment as a quant submission, so on the same GPU.

    Every quant loss on a task is compared as a multiple of this, measured on its own SKU.
    """

    model: str
    eval_loss: float
    per_example_losses: list[float]
    eval_set_fingerprint: str
    eval_gpu: QuantEvalGpu


class QuantFreeformPenalty(BaseModel):
    """How a freeform entry's normalised loss r = served loss / same-SKU bf16 reference prices its bytes.

    Effective size S = total_bytes x exp(curvature x max(0, r - knee)^2); lowest S wins. Above cap the
    entry is out (ranks after every under-cap entry, closest r first). knee and cap are ratios (1.04,
    1.08), unlike the task's pinned columns, which are the excess over the reference (0.04, 0.08) as
    bar_cap is. A cliff is knee == cap with curvature 0: P == 1 under the cap.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    knee: float = Field(gt=0, description="Normalised loss up to which bytes count unpenalised")
    curvature: float = Field(ge=0, description="Quadratic coefficient on the excess over the knee, per unit ratio squared")
    cap: float = Field(gt=0, description="Normalised loss above which an entry is out")

    @model_validator(mode="after")
    def validate_cap_at_or_above_knee(self) -> "QuantFreeformPenalty":
        if self.cap < self.knee:
            raise ValueError(f"cap {self.cap} must be at or above the knee {self.knee}")
        return self

    @classmethod
    def cliff(cls, cap: float) -> "QuantFreeformPenalty":
        """A step rule: in at or under cap with no penalty, out above it."""
        return cls(knee=cap, curvature=0.0, cap=cap)

    @property
    def is_cliff(self) -> bool:
        return self.curvature == 0.0

    def ln_penalty_under_cap(self, r: float) -> float:
        """ln P for an entry already known to be under the cap: curvature x max(0, r - knee)^2.

        The cap check itself is made on the absolute loss (test_loss <= cap x reference) by the ranking,
        so a row one rounding away from the cap is never priced as None here.
        """
        return self.curvature * max(0.0, r - self.knee) ** 2

    def ln_penalty(self, r: float) -> float | None:
        """ln P at normalised loss r; None above the cap (the entry is out)."""
        if r > self.cap:
            return None
        return self.ln_penalty_under_cap(r)


class QuantTarget(BaseModel):
    """The reference bar a miner's quant submission is judged against, published in its train request.

    A cross-runtime contract (validator -> trainer -> miner container as the QUANT_TARGET env var, never a flag):
    changing a field name or meaning breaks miner code. reference_loss is the miner's own bf16 model
    measured by the quant evaluator on the task's eval set. Fixed submissions are ranked by loss divided
    by it; freeform submissions are ranked by effective size, bytes x exp(penalty_curvature x
    max(0, loss / reference_loss - knee)^2), and are out above cap. bar_cap and bar duplicate the knee-based
    values.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    reference_model: str = Field(description="The bf16 repo the miner's loss is normalised by (its own starting model)")
    reference_loss: float = Field(gt=0, description="Eval loss of reference_model on the task's eval set, on reference_sku")
    reference_sku: str = Field(description="The GPU SKU label reference_loss was measured on")
    bar_cap: float | None = Field(None, ge=0, description="Freeform only: knee - 1, the unpenalised relative loss increase")
    bar: float | None = Field(None, description="Freeform only: knee_loss, (1 + bar_cap) * reference_loss")
    knee: float | None = Field(None, gt=0, description="Freeform only: normalised loss up to which bytes are unpenalised")
    knee_loss: float | None = Field(None, gt=0, description="Freeform only: knee * reference_loss")
    penalty_curvature: float | None = Field(None, ge=0, description="Freeform only: ln P = curvature * max(0, r - knee)**2")
    cap: float | None = Field(None, gt=0, description="Freeform only: normalised loss above which the entry is out")
    cap_loss: float | None = Field(None, gt=0, description="Freeform only: cap * reference_loss")

    @property
    def penalty(self) -> QuantFreeformPenalty | None:
        """The freeform penalty this target was published with; None on the fixed track."""
        if self.knee is None or self.penalty_curvature is None or self.cap is None:
            return None
        return QuantFreeformPenalty(knee=self.knee, curvature=self.penalty_curvature, cap=self.cap)


class QuantCalibrationReference(BaseModel):
    """The bf16 reference's loss on the calibration rows: validator -> trainer, inside the train request."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str  # the bf16 repo scored (the miner's own starting model)
    loss: float  # flat mean over examples with a supervised token (quant_loss convention)
    per_example_losses: list[float | None]  # file order; None where an example has no scored token
    sku: str  # QuantEvalGpu.reference_key it was measured on


class QuantCalibrationRequest(BaseModel):
    """TrainRequestQuant.calibration: where the trainer fetches the calibration examples and what they must match."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    examples_url: str = Field(..., min_length=1)  # presigned GET of the tokenised JSONL; never logged
    eval_set_fingerprint: str  # quant_eval_set_fingerprint of those examples
    n_examples: int = Field(..., gt=0)
    reference: QuantCalibrationReference


class QuantCalibrationExample(BaseModel):
    """One row of the file the miner reads."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    input_ids: list[int]
    labels: list[int]  # -100 masks; quant_loss convention (position 0 never scored)
    reference_loss: float | None  # the bf16 reference's loss on this example; None where it has no supervised token


class QuantCalibrationSet(BaseModel):
    """The JSON file at $QUANT_CALIBRATION_PATH."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str
    eval_set_fingerprint: str
    reference_model: str
    reference_loss: float
    reference_sku: str
    examples: list[QuantCalibrationExample]


class QuantFormat(str, Enum):
    W4A16_SYM_G128 = "W4A16-sym-g128"
    W4A8_FP8_G128 = "W4A8fp8-sym-g128"
    W3A16_ASYM_G128 = "W3A16-asym-g128"
    W3A16_SYM_G128 = "W3A16-sym-g128"
    W2A16_ASYM_G128 = "W2A16-asym-g128"
    W2A16_ASYM_G64 = "W2A16-asym-g64"
    W2A16_SYM_G64 = "W2A16-sym-g64"
    W2A16_ASYM_G32 = "W2A16-asym-g32"
    NVFP4A16_G16 = "NVFP4A16-g16"
    MXFP4A16_G32 = "MXFP4A16-g32"

    def spec(self) -> QuantFixedSpec:
        return _QUANT_FORMAT_SPECS[self]


def _int_spec(bits: int, group_size: int, symmetric: bool, activation=QuantActivationFormat.BF16) -> QuantFixedSpec:
    return QuantFixedSpec(weight_bits=bits, activation=activation, group_size=group_size, symmetric=symmetric)


def _float_spec(weight_type: QuantWeightType) -> QuantFixedSpec:
    layout = QUANT_FLOAT_WEIGHT_LAYOUTS[weight_type]
    return QuantFixedSpec(
        weight_bits=4,
        weight_type=weight_type,
        activation=QuantActivationFormat.BF16,
        group_size=layout.group_size,
        symmetric=True,
        scale_dtype=layout.scale_dtype,
    )


_QUANT_FORMAT_SPECS: dict[QuantFormat, QuantFixedSpec] = {
    QuantFormat.W4A16_SYM_G128: _int_spec(4, 128, symmetric=True),
    QuantFormat.W4A8_FP8_G128: _int_spec(4, 128, symmetric=True, activation=QuantActivationFormat.FP8),
    QuantFormat.W3A16_ASYM_G128: _int_spec(3, 128, symmetric=False),
    QuantFormat.W3A16_SYM_G128: _int_spec(3, 128, symmetric=True),
    QuantFormat.W2A16_ASYM_G128: _int_spec(2, 128, symmetric=False),
    QuantFormat.W2A16_ASYM_G64: _int_spec(2, 64, symmetric=False),
    QuantFormat.W2A16_SYM_G64: _int_spec(2, 64, symmetric=True),
    QuantFormat.W2A16_ASYM_G32: _int_spec(2, 32, symmetric=False),
    QuantFormat.NVFP4A16_G16: _float_spec(QuantWeightType.NVFP4),
    QuantFormat.MXFP4A16_G32: _float_spec(QuantWeightType.MXFP4),
}

# The formats fixed tasks draw from: every fixed task, in every round, takes one of these. Edit this tuple to add or drop a
# format. The other QuantFormats remain valid specs (old tasks keep scoring).
LAUNCH_QUANT_FORMATS: tuple[QuantFormat, ...] = (
    QuantFormat.W3A16_ASYM_G128,
    QuantFormat.W3A16_SYM_G128,
    QuantFormat.W2A16_ASYM_G128,
    QuantFormat.W2A16_ASYM_G64,
    QuantFormat.W2A16_SYM_G64,
    QuantFormat.W2A16_ASYM_G32,
    QuantFormat.NVFP4A16_G16,
    QuantFormat.MXFP4A16_G32,
)


class QuantWorkload(BaseModel):
    """The work a quant job is priced for: token work, model-size work and host time, each with a size."""

    model_config = ConfigDict(frozen=True)

    eval_passes: int  # forward-only passes over the held-out split
    forward_tokens: int  # further forward-only tokens
    train_tokens: int  # forward+backward tokens
    train_max_epochs: float | None  # cap on train_tokens in epochs of the train split; None = uncapped
    model_seconds_per_b_params: float  # work that scales with model size: seconds per 1e9 params on the reference GPU
    host_seconds_per_b_params: float  # host / I/O work that scales with model size (load, save, upload)
    host_fixed_seconds: float  # host / I/O work that does not
    hours_slack: float  # headroom multiplier on the summed seconds


class QuantHoursBreakdown(BaseModel):
    """The three priced terms of a stats-based quant budget and the resulting hours."""

    token_seconds: float
    model_seconds: float
    host_seconds: float
    gpus: int
    train_tokens: int  # forward+backward tokens actually priced, after the epoch cap
    slack: float  # the workload's hours_slack applied to the summed seconds
    hours: float  # clamped, quarter-hour, boss multiplier applied

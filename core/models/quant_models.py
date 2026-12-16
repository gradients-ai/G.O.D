import math
from enum import Enum
from typing import Literal

from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import field_validator
from pydantic import model_validator


QUANT_GROUP_SIZES = frozenset({32, 64, 128})
# Bits of one stored scale (bf16) and of one packing word (int32), as the pack-quantized layout stores them.
QUANT_SCALE_BITS = 16
QUANT_PACK_WORD_BITS = 32


class QuantActivationFormat(str, Enum):
    BF16 = "bf16"
    INT8 = "int8"
    FP8 = "fp8"


class QuantFixedSpec(BaseModel):
    """The weight/activation format a fixed-track quant task requires every entrant to produce."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    weight_bits: int = Field(ge=2, le=8)
    activation: QuantActivationFormat
    group_size: int
    symmetric: bool
    scale_dtype: Literal["bfloat16"] = "bfloat16"
    kv_cache_dtype: Literal["bfloat16"] = "bfloat16"
    act_order: Literal[False] = False  # no g_idx / act-order reordering

    @field_validator("group_size")
    @classmethod
    def validate_group_size(cls, v: int) -> int:
        if v not in QUANT_GROUP_SIZES:
            raise ValueError(f"group_size must be one of {sorted(QUANT_GROUP_SIZES)}")
        return v

    @property
    def name(self) -> str:
        """Short label, e.g. W4A16-sym-g128 or W4A8fp8-sym-g128."""
        if self.activation == QuantActivationFormat.BF16:
            activation = "A16"
        else:
            activation = f"A8{self.activation.value}"
        symmetry = "sym" if self.symmetric else "asym"
        return f"W{self.weight_bits}{activation}-{symmetry}-g{self.group_size}"

    def stored_bits(self, out_features: int, in_features: int) -> int:
        """Bits one [out, in] Linear weight takes in this format, as the pack-quantized layout stores it: the packed
        weights (int32 words along the input dimension), the bf16 scales and, when asymmetric, the packed zero points
        (int32 words along the output dimension). The unpacked-shape tensor (two int64) is not counted."""
        groups = in_features // self.group_size
        bits = out_features * math.ceil(in_features * self.weight_bits / QUANT_PACK_WORD_BITS) * QUANT_PACK_WORD_BITS
        bits += out_features * groups * QUANT_SCALE_BITS
        if not self.symmetric:
            bits += math.ceil(out_features * self.weight_bits / QUANT_PACK_WORD_BITS) * groups * QUANT_PACK_WORD_BITS
        return bits


# Mixed precision: the weight bit-widths, group sizes and symmetries a layer may take, and the budgets a task is set with
# (average stored bits per weight, see QuantMixedSpec).
QUANT_MIXED_WEIGHT_BITS = (2, 3, 4)
QUANT_MIXED_GROUP_SIZES = (32, 64, 128)
QUANT_MIXED_SYMMETRIES = (True, False)


class QuantMixedSpec(BaseModel):
    """A fixed-track task in mixed precision: every quantised Linear layer picks its own format from layer_formats()
    (int weights of QUANT_MIXED_WEIGHT_BITS bits, any group size of QUANT_MIXED_GROUP_SIZES, symmetric or not, bf16
    activations), and the model's average stored bits per weight must be at most max_bits_per_weight.

    The average is total stored bits (packed weights, bf16 scales and packed zero points: QuantFixedSpec.stored_bits)
    over all quantised Linear layers, divided by their weight count (out x in). Embeddings and lm_head stay bf16 and
    are not counted. Layers vLLM fuses (q/k/v, gate/up) must share one format.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["mixed"] = "mixed"
    max_bits_per_weight: float = Field(gt=0)
    weight_bits: tuple[int, ...] = QUANT_MIXED_WEIGHT_BITS
    group_sizes: tuple[int, ...] = QUANT_MIXED_GROUP_SIZES
    symmetric: tuple[bool, ...] = QUANT_MIXED_SYMMETRIES
    activation: Literal[QuantActivationFormat.BF16] = QuantActivationFormat.BF16
    scale_dtype: Literal["bfloat16"] = "bfloat16"
    kv_cache_dtype: Literal["bfloat16"] = "bfloat16"
    act_order: Literal[False] = False

    @field_validator("group_sizes")
    @classmethod
    def validate_group_sizes(cls, v: tuple[int, ...]) -> tuple[int, ...]:
        if not v or not set(v) <= QUANT_GROUP_SIZES:
            raise ValueError(f"group_sizes must be a non-empty subset of {sorted(QUANT_GROUP_SIZES)}")
        return v

    @property
    def name(self) -> str:
        """Short label, e.g. mixed-3.0bpw."""
        return f"mixed-{self.max_bits_per_weight:.1f}bpw"

    def layer_formats(self) -> tuple[QuantFixedSpec, ...]:
        """Every format a layer may take."""
        return tuple(
            QuantFixedSpec(weight_bits=bits, activation=self.activation, group_size=group_size, symmetric=symmetric)
            for bits in self.weight_bits
            for group_size in self.group_sizes
            for symmetric in self.symmetric
        )

    def allows(self, layer_format: QuantFixedSpec) -> bool:
        return layer_format in self.layer_formats()


# MLX (Apple Silicon): the weight bit-widths and group sizes of the affine formats a task is set with (see QuantMlxSpec).
QUANT_MLX_WEIGHT_BITS = (2, 3, 4)
QUANT_MLX_GROUP_SIZES = (32, 64, 128)
# The float dtypes an MLX checkpoint may store its scales, biases and unquantised tensors in (safetensors names).
QUANT_MLX_FLOAT_DTYPES = ("BF16", "F16")


class QuantMlxSpec(BaseModel):
    """A fixed-track task in one MLX affine format: every quantised layer is stored as mlx.core.quantize writes it
    (packed uint32 `weight`, one `scales` and one `biases` value per group of group_size input weights,
    w = scales * q + biases), all with these bits and this group size. The upload is an MLX checkpoint (as
    mlx_lm.convert saves it); the validator decodes it to bf16 and scores that.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["mlx"] = "mlx"
    bits: int
    group_size: int
    mode: Literal["affine"] = "affine"

    @field_validator("bits")
    @classmethod
    def validate_bits(cls, v: int) -> int:
        if v not in QUANT_MLX_WEIGHT_BITS:
            raise ValueError(f"bits must be one of {list(QUANT_MLX_WEIGHT_BITS)}")
        return v

    @field_validator("group_size")
    @classmethod
    def validate_group_size(cls, v: int) -> int:
        if v not in QUANT_MLX_GROUP_SIZES:
            raise ValueError(f"group_size must be one of {list(QUANT_MLX_GROUP_SIZES)}")
        return v

    @property
    def name(self) -> str:
        """Short label, e.g. mlx-4bit-g64."""
        return f"mlx-{self.bits}bit-g{self.group_size}"


# GGUF (llama.cpp): the named file types a task is set with (see QuantGgufSpec) and each one's width class, the whole
# bits of its main tensor type. A file type is a fixed mixture: e.g. Q4_K_M stores most tensors Q4_K and some Q6_K.
QUANT_GGUF_FILE_TYPE_BITS: dict[str, int] = {
    "Q2_K": 2,
    "IQ2_XXS": 2,
    "IQ2_XS": 2,
    "IQ2_S": 2,
    "IQ2_M": 2,
    "Q3_K_M": 3,
    "IQ3_XXS": 3,
    "IQ3_XS": 3,
    "IQ3_S": 3,
    "IQ3_M": 3,
    "Q4_K_M": 4,
    "IQ4_XS": 4,
}


class QuantGgufSpec(BaseModel):
    """A fixed-track task in one GGUF file type: the upload is a single .gguf file of the input model in which every
    tensor has the type llama.cpp's llama-quantize gives it for this file type when run with an importance matrix and no
    type overrides (validator/evaluation/quant_gguf.py). The validator scores the file itself in llama.cpp.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["gguf"] = "gguf"
    file_type: str

    @field_validator("file_type")
    @classmethod
    def validate_file_type(cls, v: str) -> str:
        if v not in QUANT_GGUF_FILE_TYPE_BITS:
            raise ValueError(f"file_type must be one of {list(QUANT_GGUF_FILE_TYPE_BITS)}")
        return v

    @property
    def name(self) -> str:
        """Short label, e.g. gguf-Q4_K_M."""
        return f"gguf-{self.file_type}"

    @property
    def bits(self) -> int:
        """The width class: the whole bits of the file type's main tensor type."""
        return QUANT_GGUF_FILE_TYPE_BITS[self.file_type]


# What a fixed-track task requires: one format for every layer, a per-layer choice under a bits budget, one MLX format or
# one GGUF file type.
QuantTaskSpec = QuantFixedSpec | QuantMixedSpec | QuantMlxSpec | QuantGgufSpec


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


# The one-sided confidence of the paired per-question test that decides whether a free Affine entry qualifies (published
# with the rule; validator/scoring/affine_quant_ranking.py uses the boss round's bootstrap confidence, checked equal by a test).
PASS_RATE_TEST_CONFIDENCE = 0.99


class QuantPenaltyUnit(str, Enum):
    """What a freeform penalty's knee and cap are measured in.

    RATIO: the normalised loss r = test_loss / reference_loss (knee 1.04, cap 1.08).
    NATS: the extra loss in nats per token, test_loss - reference_loss (knee 0.04, cap 0.08).
    PASS_RATE: an Affine compression task's free rule (scoring/affine_quant_ranking.py), never a task's own unit: the drop
    in pass rate below the bf16 reference's, test_loss - reference_loss with loss = 1 - pass rate (fractions of 1).
    """

    RATIO = "ratio"
    NATS = "nats"
    PASS_RATE = "pass_rate"

    @property
    def is_difference(self) -> bool:
        """Whether a level in this unit is test_loss - reference_loss (else the ratio test_loss / reference_loss)."""
        return self != QuantPenaltyUnit.RATIO


class QuantFreeformPenalty(BaseModel):
    """How a freeform entry's loss level, against the same-SKU bf16 reference, prices its bytes.

    The level is r = test_loss / reference_loss for unit RATIO and the extra loss test_loss - reference_loss
    (nats per token) for unit NATS. Effective size S = total_bytes x exp(curvature x max(0, level - knee)^2);
    lowest S wins. Above cap the entry is out (ranks after every under-cap entry, closest level first). knee
    and cap are in the policy's unit (ratio: 1.04 / 1.08; nats: 0.04 / 0.08), unlike the task's pinned columns,
    which are the same numbers in the task's unit as the excess over the reference (ratio: 0.04 / 0.08) as bar_cap
    is. A cliff is knee == cap with curvature 0: P == 1 under the cap.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    knee: float = Field(ge=0, description="Level up to which bytes count unpenalised, in the policy's unit")
    curvature: float = Field(ge=0, description="Quadratic coefficient on the excess over the knee, per unit squared")
    cap: float = Field(gt=0, description="Level above which an entry is out, in the policy's unit")
    unit: QuantPenaltyUnit = QuantPenaltyUnit.RATIO

    @model_validator(mode="after")
    def validate_cap_at_or_above_knee(self) -> "QuantFreeformPenalty":
        if self.cap < self.knee:
            raise ValueError(f"cap {self.cap} must be at or above the knee {self.knee}")
        return self

    @classmethod
    def cliff(cls, cap: float, unit: QuantPenaltyUnit = QuantPenaltyUnit.RATIO) -> "QuantFreeformPenalty":
        """A step rule: in at or under cap with no penalty, out above it."""
        return cls(knee=cap, curvature=0.0, cap=cap, unit=unit)

    @property
    def is_cliff(self) -> bool:
        return self.curvature == 0.0

    def level(self, test_loss: float, reference_loss: float) -> float:
        """The entry's level: test_loss / reference_loss for RATIO, test_loss - reference_loss for NATS and PASS_RATE."""
        if self.unit.is_difference:
            return test_loss - reference_loss
        return test_loss / reference_loss

    def knee_loss(self, reference_loss: float) -> float:
        """The absolute loss up to which bytes are unpenalised on a reference of reference_loss."""
        return self._absolute(self.knee, reference_loss)

    def cap_loss(self, reference_loss: float) -> float:
        """The absolute loss above which an entry is out on a reference of reference_loss."""
        return self._absolute(self.cap, reference_loss)

    def _absolute(self, level: float, reference_loss: float) -> float:
        # A reference of 0 is possible only in PASS_RATE terms (a reference that passes every prompt).
        if not math.isfinite(reference_loss) or reference_loss < 0 or (reference_loss == 0 and not self.unit.is_difference):
            raise ValueError(f"Reference loss must be finite and positive, got {reference_loss}")
        if self.unit.is_difference:
            return reference_loss + level
        return level * reference_loss

    def ln_penalty_under_cap(self, level: float) -> float:
        """ln P for an entry already known to be under the cap: curvature x max(0, level - knee)^2.

        The cap check itself is made on the absolute loss (test_loss <= cap_loss(reference)) by the ranking,
        so a row one rounding away from the cap is never priced as None here.
        """
        return self.curvature * max(0.0, level - self.knee) ** 2

    def ln_penalty(self, level: float) -> float | None:
        """ln P at the given level; None above the cap (the entry is out)."""
        if level > self.cap:
            return None
        return self.ln_penalty_under_cap(level)


class QuantFreeformRule(BaseModel):
    """A freeform task's loss rule as shown publicly, in the unit the task was set in.

    penalty_unit is None on a task that is not freeform. A ratio task states knee, cap and penalty_curvature:
    ln P = penalty_curvature x max(0, test_loss / reference_loss - knee)^2, out above cap. A nats task states budget_nats,
    cap_nats and penalty_curvature_nats: ln P = penalty_curvature_nats x max(0, test_loss - reference_loss - budget_nats)^2,
    out above cap_nats. A pass-rate task (an Affine compression task) states allowed_pass_rate_drop and
    pass_rate_test_confidence: an entry fails to qualify only when a paired per-question test against the bf16 reference is
    that confident its pass rate is more than allowed_pass_rate_drop below the reference's. The other units' fields are None.
    """

    penalty_unit: QuantPenaltyUnit | None = Field(None, description="Freeform only: the unit the task's loss rule is set in")
    knee: float | None = Field(None, description="Ratio tasks only: normalised loss up to which bytes are unpenalised")
    cap: float | None = Field(None, description="Ratio tasks only: normalised loss above which an entry is out")
    penalty_curvature: float | None = Field(None, description="Ratio tasks only: ln P = curvature * max(0, r - knee)**2")
    budget_nats: float | None = Field(None, description="Nats tasks only: extra loss per token that is unpenalised")
    cap_nats: float | None = Field(None, description="Nats tasks only: extra loss per token above which an entry is out")
    penalty_curvature_nats: float | None = Field(
        None, description="Nats tasks only: ln P = curvature * max(0, extra - budget_nats)**2, extra in nats per token"
    )
    allowed_pass_rate_drop: float | None = Field(
        None, description="Pass-rate tasks only: how far (fractions of 1) an entry's pass rate may be below the reference's"
    )
    pass_rate_test_confidence: float | None = Field(
        None,
        description=(
            "Pass-rate tasks only: an entry is out only when the paired per-question test is this confident (one-sided) "
            "that its pass rate is more than allowed_pass_rate_drop below the reference's"
        ),
    )

    @classmethod
    def of(cls, policy: QuantFreeformPenalty) -> "QuantFreeformRule":
        if policy.unit == QuantPenaltyUnit.PASS_RATE:
            return cls(
                penalty_unit=policy.unit,
                allowed_pass_rate_drop=policy.cap,
                pass_rate_test_confidence=PASS_RATE_TEST_CONFIDENCE,
            )
        if policy.unit == QuantPenaltyUnit.NATS:
            return cls(
                penalty_unit=policy.unit, budget_nats=policy.knee, cap_nats=policy.cap, penalty_curvature_nats=policy.curvature
            )
        return cls(penalty_unit=policy.unit, knee=policy.knee, cap=policy.cap, penalty_curvature=policy.curvature)


class QuantTarget(BaseModel):
    """The reference bar a miner's quant submission is judged against, published in its train request.

    A cross-runtime contract (validator -> trainer -> miner container as the QUANT_TARGET env var, never a flag):
    changing a field name or meaning breaks miner code. reference_loss is the miner's own bf16 model
    measured by the quant evaluator on the task's eval set. Fixed submissions are ranked by loss divided
    by it; freeform submissions are ranked by effective size, bytes x exp(penalty_curvature x
    max(0, loss / reference_loss - knee)^2), and are out above cap. bar_cap, bar, knee, knee_loss, cap,
    cap_loss and penalty_curvature always describe that ratio formula exactly for this task's reference_loss.
    penalty_unit names the rule the task was set under; for "nats" the budget_nats, cap_nats and
    penalty_curvature_nats fields state it directly: ln P = penalty_curvature_nats x
    max(0, loss - reference_loss - budget_nats)^2, out above reference_loss + cap_nats.

    An Affine compression task is graded by pass rate: reference_pass_rate is set and every loss is 1 - a pass rate (so
    reference_loss may be 0). Its free rule has penalty_unit "pass_rate": the entry is compared with the reference question by
    question, and fails to qualify only when that paired test is pass_rate_test_confidence sure (one-sided) that its pass
    rate is more than allowed_pass_rate_drop below the reference's; there is no byte penalty. min_pass_rate =
    reference_pass_rate - allowed_pass_rate_drop (knee_loss = cap_loss = bar = 1 - min_pass_rate) is that line on the
    reference's pass rate, an indication only: an entry somewhat below it can qualify when the test cannot tell. The ratio
    and nats fields are None.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    reference_model: str = Field(description="The bf16 repo the miner's loss is normalised by (its own starting model)")
    reference_loss: float = Field(
        ge=0, description="Eval loss of reference_model on the task's eval set, on reference_sku (> 0 unless pass-rate graded)"
    )
    reference_sku: str = Field(description="The GPU SKU label reference_loss was measured on")
    bar_cap: float | None = Field(None, ge=0, description="Freeform only: knee - 1, the unpenalised relative loss increase")
    bar: float | None = Field(None, description="Freeform only: knee_loss, (1 + bar_cap) * reference_loss")
    knee: float | None = Field(None, gt=0, description="Freeform only: normalised loss up to which bytes are unpenalised")
    knee_loss: float | None = Field(None, gt=0, description="Freeform only: knee * reference_loss")
    penalty_curvature: float | None = Field(None, ge=0, description="Freeform only: ln P = curvature * max(0, r - knee)**2")
    cap: float | None = Field(None, gt=0, description="Freeform only: normalised loss above which the entry is out")
    cap_loss: float | None = Field(None, gt=0, description="Freeform only: cap * reference_loss")
    penalty_unit: QuantPenaltyUnit | None = Field(None, description="Freeform only: the unit the task's budget is set in")
    budget_nats: float | None = Field(None, ge=0, description="Nats tasks only: extra loss per token that is unpenalised")
    cap_nats: float | None = Field(None, gt=0, description="Nats tasks only: extra loss per token above which the entry is out")
    penalty_curvature_nats: float | None = Field(
        None, ge=0, description="Nats tasks only: ln P = curvature * max(0, extra - budget_nats)**2, extra in nats per token"
    )
    reference_pass_rate: float | None = Field(
        None, ge=0, le=1, description="Pass-rate graded (Affine) tasks only: the reference's pass rate, 1 - reference_loss"
    )
    allowed_pass_rate_drop: float | None = Field(
        None, ge=0, description="Free pass-rate tasks only: how far below reference_pass_rate an entry may be and qualify"
    )
    min_pass_rate: float | None = Field(
        None,
        description=(
            "Free pass-rate tasks only: reference_pass_rate - allowed_pass_rate_drop, an indication; qualification is the "
            "paired test (pass_rate_test_confidence)"
        ),
    )
    pass_rate_test_confidence: float | None = Field(
        None,
        gt=0,
        lt=1,
        description=(
            "Free pass-rate tasks only: an entry is out only when the paired per-question test is this confident (one-sided) "
            "that its pass rate is more than allowed_pass_rate_drop below the reference's"
        ),
    )

    @model_validator(mode="after")
    def validate_nats_fields(self) -> "QuantTarget":
        nats_values = [self.budget_nats, self.cap_nats, self.penalty_curvature_nats]
        if self.penalty_unit == QuantPenaltyUnit.NATS:
            if any(value is None for value in nats_values):
                raise ValueError("a nats target requires budget_nats, cap_nats and penalty_curvature_nats")
        elif any(value is not None for value in nats_values):
            raise ValueError("budget_nats, cap_nats and penalty_curvature_nats are set only on a nats target")
        return self

    @model_validator(mode="after")
    def validate_pass_rate_fields(self) -> "QuantTarget":
        drop_values = [self.allowed_pass_rate_drop, self.min_pass_rate, self.pass_rate_test_confidence]
        if self.penalty_unit == QuantPenaltyUnit.PASS_RATE:
            if self.reference_pass_rate is None or any(value is None for value in drop_values):
                raise ValueError(
                    "a pass-rate target requires reference_pass_rate, allowed_pass_rate_drop, min_pass_rate and "
                    "pass_rate_test_confidence"
                )
        elif any(value is not None for value in drop_values):
            raise ValueError(
                "allowed_pass_rate_drop, min_pass_rate and pass_rate_test_confidence are set only on a pass-rate target"
            )
        if self.reference_pass_rate is None and self.reference_loss <= 0:
            raise ValueError("reference_loss must be positive on a task graded on loss")
        return self

    @property
    def penalty(self) -> QuantFreeformPenalty | None:
        """The freeform penalty this target was published with; None on the fixed track."""
        if self.penalty_unit == QuantPenaltyUnit.PASS_RATE:
            return QuantFreeformPenalty.cliff(self.allowed_pass_rate_drop, unit=QuantPenaltyUnit.PASS_RATE)
        if self.penalty_unit == QuantPenaltyUnit.NATS:
            return QuantFreeformPenalty(
                knee=self.budget_nats, curvature=self.penalty_curvature_nats, cap=self.cap_nats, unit=QuantPenaltyUnit.NATS
            )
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
    # None on an Affine compression task (GRPO columns, graded by pass rate): no reference loss is measured on its rows.
    reference: QuantCalibrationReference | None = None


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
    # None on an Affine compression task, which is graded by pass rate and has no reference loss on its calibration rows
    # (every examples[].reference_loss is then None too).
    reference_model: str | None
    reference_loss: float | None
    reference_sku: str | None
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

    def spec(self) -> QuantFixedSpec:
        return _QUANT_FORMAT_SPECS[self]


_QUANT_FORMAT_SPECS: dict[QuantFormat, QuantFixedSpec] = {
    QuantFormat.W4A16_SYM_G128: QuantFixedSpec(
        weight_bits=4, activation=QuantActivationFormat.BF16, group_size=128, symmetric=True
    ),
    QuantFormat.W4A8_FP8_G128: QuantFixedSpec(
        weight_bits=4, activation=QuantActivationFormat.FP8, group_size=128, symmetric=True
    ),
    QuantFormat.W3A16_ASYM_G128: QuantFixedSpec(
        weight_bits=3, activation=QuantActivationFormat.BF16, group_size=128, symmetric=False
    ),
    QuantFormat.W3A16_SYM_G128: QuantFixedSpec(
        weight_bits=3, activation=QuantActivationFormat.BF16, group_size=128, symmetric=True
    ),
    QuantFormat.W2A16_ASYM_G128: QuantFixedSpec(
        weight_bits=2, activation=QuantActivationFormat.BF16, group_size=128, symmetric=False
    ),
    QuantFormat.W2A16_ASYM_G64: QuantFixedSpec(
        weight_bits=2, activation=QuantActivationFormat.BF16, group_size=64, symmetric=False
    ),
    QuantFormat.W2A16_SYM_G64: QuantFixedSpec(
        weight_bits=2, activation=QuantActivationFormat.BF16, group_size=64, symmetric=True
    ),
    QuantFormat.W2A16_ASYM_G32: QuantFixedSpec(
        weight_bits=2, activation=QuantActivationFormat.BF16, group_size=32, symmetric=False
    ),
}

class QuantMixedFormat(str, Enum):
    """The mixed-precision budgets a fixed-track task is drawn with (average stored bits per weight)."""

    MIXED_2_5 = "mixed-2.5bpw"
    MIXED_3_0 = "mixed-3.0bpw"
    MIXED_3_5 = "mixed-3.5bpw"

    def spec(self) -> QuantMixedSpec:
        return _QUANT_MIXED_FORMAT_SPECS[self]


_QUANT_MIXED_FORMAT_SPECS: dict[QuantMixedFormat, QuantMixedSpec] = {
    QuantMixedFormat.MIXED_2_5: QuantMixedSpec(max_bits_per_weight=2.5),
    QuantMixedFormat.MIXED_3_0: QuantMixedSpec(max_bits_per_weight=3.0),
    QuantMixedFormat.MIXED_3_5: QuantMixedSpec(max_bits_per_weight=3.5),
}

class QuantMlxFormat(str, Enum):
    """The MLX affine formats a fixed-track task is drawn with: bits x group size."""

    MLX_2BIT_G32 = "mlx-2bit-g32"
    MLX_2BIT_G64 = "mlx-2bit-g64"
    MLX_2BIT_G128 = "mlx-2bit-g128"
    MLX_3BIT_G32 = "mlx-3bit-g32"
    MLX_3BIT_G64 = "mlx-3bit-g64"
    MLX_3BIT_G128 = "mlx-3bit-g128"
    MLX_4BIT_G32 = "mlx-4bit-g32"
    MLX_4BIT_G64 = "mlx-4bit-g64"
    MLX_4BIT_G128 = "mlx-4bit-g128"

    def spec(self) -> QuantMlxSpec:
        return _QUANT_MLX_FORMAT_SPECS[self]


_QUANT_MLX_FORMAT_SPECS: dict[QuantMlxFormat, QuantMlxSpec] = {
    QuantMlxFormat(f"mlx-{bits}bit-g{group_size}"): QuantMlxSpec(bits=bits, group_size=group_size)
    for bits in QUANT_MLX_WEIGHT_BITS
    for group_size in QUANT_MLX_GROUP_SIZES
}


class QuantGgufFormat(str, Enum):
    """The GGUF file types a fixed-track task is drawn with."""

    GGUF_Q2_K = "gguf-Q2_K"
    GGUF_IQ2_XXS = "gguf-IQ2_XXS"
    GGUF_IQ2_XS = "gguf-IQ2_XS"
    GGUF_IQ2_S = "gguf-IQ2_S"
    GGUF_IQ2_M = "gguf-IQ2_M"
    GGUF_Q3_K_M = "gguf-Q3_K_M"
    GGUF_IQ3_XXS = "gguf-IQ3_XXS"
    GGUF_IQ3_XS = "gguf-IQ3_XS"
    GGUF_IQ3_S = "gguf-IQ3_S"
    GGUF_IQ3_M = "gguf-IQ3_M"
    GGUF_Q4_K_M = "gguf-Q4_K_M"
    GGUF_IQ4_XS = "gguf-IQ4_XS"

    def spec(self) -> QuantGgufSpec:
        return _QUANT_GGUF_FORMAT_SPECS[self]


_QUANT_GGUF_FORMAT_SPECS: dict[QuantGgufFormat, QuantGgufSpec] = {
    QuantGgufFormat(f"gguf-{file_type}"): QuantGgufSpec(file_type=file_type) for file_type in QUANT_GGUF_FILE_TYPE_BITS
}


class QuantKind(str, Enum):
    """The kinds of compression task. free is the freeform track (no spec); every other kind is a fixed-track task with
    a spec of its own type, judged on loss."""

    FREE = "free"
    FIXED = "fixed"
    MIXED = "mixed"
    MLX = "mlx"
    GGUF = "gguf"


# Each fixed-track kind's spec type and named formats. A new kind adds its entry here (and its member above).
QUANT_KIND_SPEC_TYPES: dict[QuantKind, type[BaseModel]] = {
    QuantKind.FIXED: QuantFixedSpec,
    QuantKind.MIXED: QuantMixedSpec,
    QuantKind.MLX: QuantMlxSpec,
    QuantKind.GGUF: QuantGgufSpec,
}
QUANT_KIND_FORMATS: dict[QuantKind, type[Enum]] = {
    QuantKind.FIXED: QuantFormat,
    QuantKind.MIXED: QuantMixedFormat,
    QuantKind.MLX: QuantMlxFormat,
    QuantKind.GGUF: QuantGgufFormat,
}

# Any format a fixed-track task can be set with.
AnyQuantFormat = QuantFormat | QuantMixedFormat | QuantMlxFormat | QuantGgufFormat


def quant_kind_of(spec: QuantTaskSpec | None) -> QuantKind:
    """The kind of task a spec makes; no spec is the freeform track."""
    if spec is None:
        return QuantKind.FREE
    return next(kind for kind, spec_type in QUANT_KIND_SPEC_TYPES.items() if isinstance(spec, spec_type))


def quant_format_of(spec: QuantTaskSpec | None) -> AnyQuantFormat | None:
    """The named format a spec is, or None (no spec, or a spec no format names)."""
    if spec is None:
        return None
    formats = QUANT_KIND_FORMATS[quant_kind_of(spec)]
    return next((quant_format for quant_format in formats if quant_format.spec() == spec), None)


def parse_quant_format(value: str) -> AnyQuantFormat:
    """The named format with this value, of whichever kind; ValueError when no kind has it."""
    for formats in QUANT_KIND_FORMATS.values():
        try:
            return formats(value)
        except ValueError:
            continue
    raise ValueError(f"{value!r} is not a quant format")


# Fixed-track formats drawn for new tasks. The other QuantFormats remain valid specs.
LAUNCH_QUANT_FORMATS: tuple[QuantFormat, ...] = (
    QuantFormat.W3A16_ASYM_G128,
    QuantFormat.W3A16_SYM_G128,
    QuantFormat.W2A16_ASYM_G128,
    QuantFormat.W2A16_ASYM_G64,
    QuantFormat.W2A16_SYM_G64,
    QuantFormat.W2A16_ASYM_G32,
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

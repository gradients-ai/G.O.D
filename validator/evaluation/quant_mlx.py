"""MLX layout check: an MLX checkpoint must be the base model in exactly one named affine format.

An MLX task (QuantMlxSpec: bits and group size) takes the upload mlx_lm.convert saves: safetensors shards under the base
model's own tensor names and a config.json with `quantization: {group_size, bits}`. A quantised layer replaces its
[out, in] float `weight` with three tensors, as mlx.core.quantize writes them:

- weight: U32 [out, in * bits / 32], the quantised values packed along the input dimension as one little-endian
  bitstream per row (value j sits at bit j * bits; a 3-bit value may straddle two words).
- scales, biases: [out, in / group_size], one pair per group of group_size consecutive input weights, both float16 or
  both bfloat16. The weights of a group are scales * q + biases.

What must hold (check_mlx_submission, mlx_config_failure):

- Every Linear weight the fixed track quantises (2-D, not an embedding, not lm_head) is quantised in the task's format.
- The token embedding and lm_head may be quantised in the task's format (mlx_lm.convert's default) or left float, as
  the fixed and mixed tracks leave them. Nothing is quantised in any other width or group size.
- Every other tensor of the base is present with the base's shape, float16 or bfloat16; nothing else is stored. A tied
  base may store an lm_head or leave it out (it is not used).
- config.json states the format and nothing per layer.
- On a Qwen3.5 base, mlx_lm's own Qwen3.5 layout of the same tensors is accepted too (stored_layout).

Both sides come from safetensors headers and config.json (never weights), so the check runs before any GPU is spent and
again in the evaluator before the decode (quant_mlx_decode). Stdlib + huggingface_hub + pydantic only; no torch.
"""

import asyncio

from pydantic import BaseModel

from core.constants.credentials import HUGGINGFACE_TOKEN
from core.models.quant_models import QUANT_MLX_FLOAT_DTYPES
from core.models.quant_models import QUANT_PACK_WORD_BITS
from core.models.quant_models import QuantMlxSpec
from validator.evaluation.quant_structure import LM_HEAD_WEIGHT
from validator.evaluation.quant_structure import MAX_REPORTED_NAMES
from validator.evaluation.quant_structure import STRUCTURAL_FAILURE_MAX_CHARS
from validator.evaluation.quant_structure import WEIGHT_SUFFIX
from validator.evaluation.quant_structure import StructuralMismatch
from validator.evaluation.quant_structure import TensorSet
from validator.evaluation.quant_structure import TensorSpec
from validator.evaluation.quant_structure import _check_base
from validator.evaluation.quant_structure import _is_embedding
from validator.evaluation.quant_structure import _is_quantised_weight
from validator.evaluation.quant_structure import fetch_model_config
from validator.evaluation.quant_structure import fetch_tensor_set


MLX_PACKED_DTYPE = "U32"
MLX_WEIGHT = "weight"
MLX_SCALES = "scales"
MLX_BIASES = "biases"
MLX_QUANTISED_SUFFIXES = (MLX_WEIGHT, MLX_SCALES, MLX_BIASES)
MLX_CONFIG_KEY = "quantization"
# mlx_lm writes the same block a second time under this key; when present it must say the same.
MLX_CONFIG_MIRROR_KEY = "quantization_config"
MLX_MODE = "affine"

# mlx_lm's own Qwen3.5 layout (mlx_lm.models.qwen3_5, what mlx_lm.convert saves and what its sanitize turns any Qwen3.5
# checkpoint into on load): every name under `language_model.`, the linear-attention conv1d weight [C, K, 1] instead of
# [C, 1, K], and the zero-centred RMSNorm weights stored + 1.0. mlx_lm reads a checkpoint as its own layout when every conv1d
# weight's last dim is 1; otherwise it moves the axis and adds the 1.0 itself. The check and the decode follow the same rule,
# so an upload passes in either layout and is decoded to what mlx_lm runs on a Mac.
# The text-only Qwen3.5 base (model.* names). A qwen3_5 VLM base names its tensors model.language_model.* and is not mapped.
MLX_LM_PREFIXED_MODEL_TYPES = frozenset({"qwen3_5_text"})
# mlx_lm drops these on load and shifts the norms when they are present: a base with them is not mapped.
MLX_LM_DROPPED_PREFIX = "mtp."
MLX_LM_NAME_PREFIX = "language_model."
MLX_LM_CONV_SUFFIX = ".conv1d.weight"
MLX_LM_SHIFTED_NORM_SUFFIXES = (
    ".input_layernorm.weight",
    ".post_attention_layernorm.weight",
    "model.norm.weight",
    ".q_norm.weight",
    ".k_norm.weight",
)
MLX_LM_NORM_SHIFT = 1.0


class MlxBase(BaseModel):
    """What an MLX submission is held to, from its base model.

    linear: the [out, in] shape of every Linear weight that must be quantised, by module prefix. either: the same for the
    layers that may be quantised or left float (token embedding, lm_head). unquantised: the shape of every other tensor,
    by name. unused: tensors the submission may store or leave out and the decode drops (a tied base's lm_head).
    mlx_lm_layout: the base is a Qwen3.5 model, so mlx_lm's own layout of it is accepted too (see MlxStoredLayout).
    """

    linear: dict[str, list[int]]
    either: dict[str, list[int]]
    unquantised: dict[str, list[int]]
    unused: list[str] = []
    mlx_lm_layout: bool = False


class MlxStoredLayout(BaseModel):
    """How a submission stores the base's tensors: the stored name of each base-named tensor, the conv1d weights stored
    [C, K, 1] (to move back to the base's [C, 1, K]) and the norm weights stored + 1.0 (to take the 1.0 off)."""

    names: dict[str, str] = {}
    transposed: list[str] = []
    shifted: list[str] = []

    def stored_name(self, name: str) -> str:
        return self.names.get(name, name)


def expected_mlx_base(base: TensorSet, base_config: dict, spec: QuantMlxSpec) -> MlxBase:
    """Raises ValueError for a base we cannot hold a submission to (see quant_structure._check_base)."""
    tied = _check_base(base, base_config, spec.group_size)
    linear: dict[str, list[int]] = {}
    either: dict[str, list[int]] = {}
    unquantised: dict[str, list[int]] = {}
    unused: list[str] = []
    for name, tensor in base.tensors.items():
        prefix = name[: -len(WEIGHT_SUFFIX)]
        if name == LM_HEAD_WEIGHT and tied:
            unused.append(prefix)
        elif _is_quantised_weight(name, tensor):
            linear[prefix] = list(tensor.shape)
        elif len(tensor.shape) == 2 and name.endswith(WEIGHT_SUFFIX) and (_is_embedding(name) or name == LM_HEAD_WEIGHT):
            either[prefix] = list(tensor.shape)
        else:
            unquantised[name] = list(tensor.shape)
    mlx_lm_layout = base_config.get("model_type") in MLX_LM_PREFIXED_MODEL_TYPES
    if mlx_lm_layout and any(name.startswith(MLX_LM_DROPPED_PREFIX) for name in base.tensors):
        raise ValueError(f"a Qwen3.5 base with {MLX_LM_DROPPED_PREFIX}* tensors: mlx_lm drops them on load")
    return MlxBase(linear=linear, either=either, unquantised=unquantised, unused=unused, mlx_lm_layout=mlx_lm_layout)


def _is_conv_weight(name: str, shape: list[int]) -> bool:
    return name.endswith(MLX_LM_CONV_SUFFIX) and len(shape) == 3 and shape[1] == 1


def stored_layout(actual: TensorSet, base: MlxBase) -> tuple[TensorSet, MlxStoredLayout] | str:
    """The submission under the base's names and shapes, and how it stores them; a failure reason when its names or conv
    layout cannot be read as one layout. A base without mlx_lm_layout takes the names as they are."""
    if not base.mlx_lm_layout:
        return actual, MlxStoredLayout()
    tensors: dict[str, TensorSpec] = {}
    names: dict[str, str] = {}
    for stored, tensor in actual.tensors.items():
        name = stored.removeprefix(MLX_LM_NAME_PREFIX)
        if name in tensors:
            return f"structural: {name} is stored both with and without the {MLX_LM_NAME_PREFIX!r} prefix"
        tensors[name] = tensor
        if name != stored:
            names[name] = stored
    convs = {name: shape for name, shape in base.unquantised.items() if _is_conv_weight(name, shape)}
    transposed = [
        name
        for name, shape in convs.items()
        if name in tensors and tensors[name].shape == [shape[0], shape[2], 1] and shape[2] != 1
    ]
    if transposed and len(transposed) != len(convs):
        return "structural: conv1d weights mix the [C, K, 1] and [C, 1, K] layouts"
    shifted: list[str] = []
    if transposed:
        for name in transposed:
            tensors[name] = tensors[name].model_copy(update={"shape": convs[name]})
        shifted = [
            name
            for name, shape in base.unquantised.items()
            if len(shape) == 1 and any(name.endswith(suffix) for suffix in MLX_LM_SHIFTED_NORM_SUFFIXES)
        ]
    return TensorSet(tensors=tensors), MlxStoredLayout(names=names, transposed=transposed, shifted=shifted)


def mlx_packed_layout(out_features: int, in_features: int, spec: QuantMlxSpec) -> dict[str, list[int]]:
    """The shapes of the three tensors that replace one [out, in] weight, keyed by suffix. in_features is a multiple of
    the group size, and every allowed group size x bits fills whole 32-bit words."""
    groups = in_features // spec.group_size
    return {
        MLX_WEIGHT: [out_features, in_features * spec.bits // QUANT_PACK_WORD_BITS],
        MLX_SCALES: [out_features, groups],
        MLX_BIASES: [out_features, groups],
    }


def _described(tensors: dict[str, TensorSpec]) -> dict[str, str]:
    return {suffix: f"{tensor.dtype}{tensor.shape}" for suffix, tensor in sorted(tensors.items())}


def _quantised_failure(tensors: dict[str, TensorSpec], shape: list[int], spec: QuantMlxSpec) -> str | None:
    """Why a layer's weight / scales / biases are not the packed layout of spec for an [out, in] weight, or None."""
    out_features, in_features = shape
    if in_features % spec.group_size:
        return f"in_features {in_features} is not a multiple of group size {spec.group_size}"
    expected = mlx_packed_layout(out_features, in_features, spec)
    if set(tensors) != set(expected) or any(tensors[suffix].shape != expected[suffix] for suffix in expected):
        return f"is {_described(tensors)}, {spec.name} stores {expected}"
    if tensors[MLX_WEIGHT].dtype != MLX_PACKED_DTYPE:
        return f"weight is {tensors[MLX_WEIGHT].dtype}, not {MLX_PACKED_DTYPE}"
    float_dtypes = {tensors[MLX_SCALES].dtype, tensors[MLX_BIASES].dtype}
    if len(float_dtypes) != 1 or not float_dtypes <= set(QUANT_MLX_FLOAT_DTYPES):
        return f"scales and biases are {sorted(float_dtypes)}, not both one of {list(QUANT_MLX_FLOAT_DTYPES)}"
    return None


def _float_failure(tensor: TensorSpec, shape: list[int]) -> str | None:
    if tensor.shape != shape:
        return f"has shape {tensor.shape}, the base has {shape}"
    if tensor.dtype not in QUANT_MLX_FLOAT_DTYPES:
        return f"is {tensor.dtype}, not one of {list(QUANT_MLX_FLOAT_DTYPES)}"
    return None


def _is_stored_quantised(tensors: dict[str, TensorSpec]) -> bool:
    """mlx_lm's own rule on load: a layer with scales is quantised."""
    return MLX_SCALES in tensors or MLX_BIASES in tensors


def mlx_quantised_layers(actual: TensorSet, base: MlxBase) -> list[str]:
    """The module prefixes a submission that passed check_mlx_submission stores quantised (the decode's work list).
    actual is under the base's names (stored_layout)."""
    return [prefix for prefix in [*base.linear, *base.either] if f"{prefix}.{MLX_SCALES}" in actual.tensors]


def check_mlx_submission(actual: TensorSet, base: MlxBase, spec: QuantMlxSpec) -> str | None:
    """None when the tensor set is the base in the task's MLX format; otherwise why not (a scored fail)."""
    view = stored_layout(actual, base)
    if isinstance(view, str):
        return view
    actual = view[0]
    layers: dict[str, dict[str, TensorSpec]] = {prefix: {} for prefix in [*base.linear, *base.either, *base.unused]}
    others: dict[str, TensorSpec] = {}
    for name, tensor in actual.tensors.items():
        prefix, _, suffix = name.rpartition(".")
        if prefix in layers and suffix in MLX_QUANTISED_SUFFIXES and name not in base.unquantised:
            layers[prefix][suffix] = tensor
        else:
            others[name] = tensor

    problems: list[str] = []
    for prefix, shape in base.linear.items():
        failure = _quantised_failure(layers[prefix], shape, spec) if layers[prefix] else "is missing"
        if failure is not None:
            problems.append(f"{prefix} {failure}")
    for prefix, shape in base.either.items():
        tensors = layers[prefix]
        if not tensors:
            failure = "is missing"
        elif _is_stored_quantised(tensors):
            failure = _quantised_failure(tensors, shape, spec)
        else:
            failure = _float_failure(tensors[MLX_WEIGHT], shape)
        if failure is not None:
            problems.append(f"{prefix} {failure}")
    for prefix in base.unused:
        # A tied base's head is never read (the decode drops it; the upload byte cap bounds it). Only a partly packed
        # head (scales or biases without the rest) is rejected; its shapes and dtypes are not checked.
        tensors = layers[prefix]
        if _is_stored_quantised(tensors) and set(tensors) != set(MLX_QUANTISED_SUFFIXES):
            problems.append(f"{prefix} is {_described(tensors)}")
    for name, shape in base.unquantised.items():
        if name not in others:
            problems.append(f"{name} is missing")
            continue
        failure = _float_failure(others.pop(name), shape)
        if failure is not None:
            problems.append(f"{name} {failure}")
    if others:
        problems.append(f"{len(others)} tensors the base does not have, e.g. {sorted(others)[:MAX_REPORTED_NAMES]}")
    if not problems:
        return None
    shown = "; ".join(problems[:MAX_REPORTED_NAMES])
    return f"structural: {len(problems)} problems with the {spec.name} layout: {shown}"[:STRUCTURAL_FAILURE_MAX_CHARS]


def mlx_config_failure(config: object, spec: QuantMlxSpec) -> str | None:
    """Why parsed config.json does not state the task's format for every layer, or None when it does."""
    if not isinstance(config, dict):
        return "config.json is not a JSON object"
    quantization = config.get(MLX_CONFIG_KEY)
    if not isinstance(quantization, dict):
        return f"config.json has no {MLX_CONFIG_KEY} block"
    expected = {"group_size": spec.group_size, "bits": spec.bits}
    stated = {key: quantization.get(key) for key in expected}
    # bool is an int in Python: True == 1 must not pass for a number.
    if stated != expected or any(isinstance(value, bool) for value in stated.values()):
        return f"{MLX_CONFIG_KEY} is {stated}, the task is {expected}"
    if quantization.get("mode", MLX_MODE) != MLX_MODE:
        return f"{MLX_CONFIG_KEY}.mode must be {MLX_MODE!r}"
    extra = sorted(set(quantization) - {*expected, "mode"})
    if extra:
        return (
            f"{MLX_CONFIG_KEY} must hold only group_size, bits and mode (no per-layer entries): got {extra[:MAX_REPORTED_NAMES]}"
        )
    mirror = config.get(MLX_CONFIG_MIRROR_KEY)
    if mirror is not None and mirror != quantization:
        return f"{MLX_CONFIG_MIRROR_KEY} differs from {MLX_CONFIG_KEY}"
    return None


def mlx_layout_failure(actual: TensorSet, config: object, base: MlxBase, spec: QuantMlxSpec) -> str | None:
    """The whole layout check on an already-read submission: tensors, then config."""
    failure = check_mlx_submission(actual, base, spec)
    if failure is not None:
        return failure
    failure = mlx_config_failure(config, spec)
    return None if failure is None else f"structural: {failure}"[:STRUCTURAL_FAILURE_MAX_CHARS]


async def expected_mlx_base_for(base_repo: str, spec: QuantMlxSpec, token: str | None = HUGGINGFACE_TOKEN) -> MlxBase:
    """What every entrant of an MLX task is held to, from the input it was given. ValueError for an unsupported base;
    raises StructuralCheckUnavailable."""
    try:
        base = await asyncio.to_thread(fetch_tensor_set, base_repo, token)
        base_config = await asyncio.to_thread(fetch_model_config, base_repo, token)
    except StructuralMismatch as e:
        raise ValueError(f"unsupported base model {base_repo}: {e}") from e
    return expected_mlx_base(base, base_config, spec)


async def mlx_submission_failure(
    repo: str, base: MlxBase, spec: QuantMlxSpec, token: str | None = HUGGINGFACE_TOKEN
) -> str | None:
    """Scored-fail reason for an MLX repo, or None when it passes. Raises StructuralCheckUnavailable."""
    try:
        actual = await asyncio.to_thread(fetch_tensor_set, repo, token)
        config = await asyncio.to_thread(fetch_model_config, repo, token)
    except StructuralMismatch as e:
        return f"structural: {e}"
    return mlx_layout_failure(actual, config, base, spec)

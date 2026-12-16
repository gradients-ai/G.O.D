"""Fixed-track structural pre-check: a submission's tensor set must equal what the base model implies.

The expected set (name, dtype, shape per tensor) is computed from the base model's safetensors header and
config.json under the task's QuantFixedSpec; the actual set is read from the submission's shard headers.
Both come from hub metadata only (never weights), so the check runs before any GPU is spent. A smaller
group, fp32 scales, an extra bf16 layer, g_idx or activation scales all change the set and fail here.
Config semantics (format, one group, no kv_cache_scheme) stay with the evaluator's config check.

Stdlib + huggingface_hub + pydantic only; no torch.
"""

import asyncio
import json
import math
import os
from fractions import Fraction

from huggingface_hub import HfApi
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError
from huggingface_hub.errors import NotASafetensorsRepoError
from huggingface_hub.errors import SafetensorsParsingError
from pydantic import BaseModel

import validator.evaluation.constants as vcst
from core.constants.credentials import HUGGINGFACE_TOKEN
from core.models.quant_models import QuantFixedSpec
from core.models.quant_models import QuantMixedSpec
from core.models.quant_models import QuantTaskSpec
from validator.evaluation.quant_config_check import mixed_config_mismatch
from validator.evaluation.quant_config_check import mixed_layer_formats_bounded


QUANT_EMBEDDING_MARKERS = ("embed_tokens",)
LM_HEAD_WEIGHT = "lm_head.weight"
WEIGHT_SUFFIX = ".weight"
CONFIG_FILENAME = "config.json"
# Everything not quantised is stored bf16 whatever the base dtype; other dtypes fail the structural check.
UNQUANTISED_DTYPE = "BF16"
PACK_WORD_BITS = 32
STRUCTURAL_FAILURE_MAX_CHARS = 350
MAX_REPORTED_NAMES = 5


class StructuralCheckUnavailable(Exception):
    """Hub metadata could not be read: infrastructure, retried, never a scored fail."""


class StructuralMismatch(Exception):
    """The repo's content cannot pass the check (e.g. no safetensors weights): a scored fail."""


class TensorSpec(BaseModel):
    dtype: str  # safetensors dtype name: BF16, I32, I64, F32, ...
    shape: list[int]


class TensorSet(BaseModel):
    """tensors must all be present; optional ones may be absent but, when present, must match their spec."""

    tensors: dict[str, TensorSpec]
    optional: dict[str, TensorSpec] = {}


def fetch_tensor_set(repo: str, token: str | None = HUGGINGFACE_TOKEN) -> TensorSet:
    """Every tensor declared by the repo's safetensors shard headers (headers only, never weights)."""
    try:
        metadata = HfApi(token=token).get_safetensors_metadata(repo)
    except NotASafetensorsRepoError as e:
        raise StructuralMismatch("no safetensors weights") from e
    except SafetensorsParsingError as e:
        raise StructuralMismatch("unreadable safetensors header") from e
    except Exception as e:
        raise StructuralCheckUnavailable(f"could not read safetensors metadata for {repo}: {e}") from e
    return TensorSet(
        tensors={
            name: TensorSpec(dtype=info.dtype, shape=list(info.shape))
            for file_metadata in metadata.files_metadata.values()
            for name, info in file_metadata.tensors.items()
        }
    )


def _check_config_size(size: int | None) -> None:
    if size is None:
        raise StructuralMismatch(f"{CONFIG_FILENAME} is not a file")
    if size > vcst.QUANT_CONFIG_MAX_BYTES:
        raise StructuralMismatch(f"{CONFIG_FILENAME} is {size} bytes, over the {vcst.QUANT_CONFIG_MAX_BYTES} byte cap")


def fetch_model_config(repo: str, token: str | None = HUGGINGFACE_TOKEN) -> dict:
    """The repo's parsed config.json. StructuralMismatch when the repo has none, it is over QUANT_CONFIG_MAX_BYTES or it
    is not JSON. The size is read from the hub before downloading, so an oversized file never reaches the disk."""
    try:
        listed = HfApi(token=token).get_paths_info(repo, [CONFIG_FILENAME])
    except Exception as e:
        raise StructuralCheckUnavailable(f"could not read the {CONFIG_FILENAME} size for {repo}: {e}") from e
    if not listed:
        raise StructuralMismatch(f"no {CONFIG_FILENAME}")
    _check_config_size(getattr(listed[0], "size", None))
    try:
        path = hf_hub_download(repo, CONFIG_FILENAME, token=token)
    except EntryNotFoundError as e:
        raise StructuralMismatch(f"no {CONFIG_FILENAME}") from e
    except Exception as e:
        raise StructuralCheckUnavailable(f"could not download {CONFIG_FILENAME} for {repo}: {e}") from e
    # Checked again: the file can change between the size read and the download.
    _check_config_size(os.path.getsize(path))
    with open(path) as f:
        try:
            return json.load(f)
        except (ValueError, RecursionError) as e:
            raise StructuralMismatch(f"{CONFIG_FILENAME} is not JSON") from e


def packed_layout(out_features: int, in_features: int, spec: QuantFixedSpec) -> dict[str, TensorSpec]:
    """Tensors replacing one quantised Linear weight [out, in], keyed by suffix after the module prefix.

    The dense pack-quantized layout (cross-element int32 packing, no padding bits): what the evaluator's
    vLLM 0.31.0 allocates for a compressed-tensors checkpoint (CompressedTensorsWNA16 / W4A8Fp8
    create_weights) and what compressed-tensors >= 0.18 writes. Checkpoints must be pack-quantized; 3-bit is a
    contiguous bitstream. The reader is the contract, not the installed packer: the image's compressed-tensors
    is 0.17.0 (vLLM 0.31.0 pins it), whose own packer pads 3-bit to 10 values per word, but vLLM never calls it
    on load. ops/docker/scripts/check_quant_packed_layout.py asserts this function against vLLM's allocations at
    image build time. Checked against the checkpoint headers in tests/validator/evaluation/fixtures/quant_headers.

    - weight_packed: I32 [out, ceil(in * bits / 32)], packed along the input dimension.
    - weight_scale: BF16 [out, in // group_size].
    - weight_shape: I64 [2], the unpacked [out, in].
    - asymmetric only, weight_zero_point: I32 [ceil(out * bits / 32), in // group_size], packed along dim 0.

    Never present: weight (unpacked), weight_g_idx (act_order is False), input_scale / input_zero_point
    (activations are dynamic per token) and any k/v scale (bf16 KV cache).
    """
    bits = spec.weight_bits
    groups = in_features // spec.group_size
    layout = {
        "weight_packed": TensorSpec(dtype="I32", shape=[out_features, math.ceil(in_features * bits / PACK_WORD_BITS)]),
        "weight_scale": TensorSpec(dtype="BF16", shape=[out_features, groups]),
        "weight_shape": TensorSpec(dtype="I64", shape=[2]),
    }
    if not spec.symmetric:
        layout["weight_zero_point"] = TensorSpec(dtype="I32", shape=[math.ceil(out_features * bits / PACK_WORD_BITS), groups])
    return layout


def _is_embedding(name: str) -> bool:
    return any(marker in name for marker in QUANT_EMBEDDING_MARKERS)


def _is_quantised_weight(name: str, tensor: TensorSpec) -> bool:
    return len(tensor.shape) == 2 and name.endswith(WEIGHT_SUFFIX) and not _is_embedding(name) and name != LM_HEAD_WEIGHT


def _check_base(base: TensorSet, base_config: dict, group_size: int) -> bool:
    """Our assumptions about the base model; a ValueError is our bug or an unsupported base, never a miner fail.

    Returns whether the base is tied. A tied base (tie_word_embeddings true) may still store a redundant
    lm_head.weight: vLLM's loaders skip it (the head aliases the embedding), so real bases carry one.
    """
    embeddings = [tensor for name, tensor in base.tensors.items() if _is_embedding(name)]
    if len(embeddings) != 1 or embeddings[0].shape[0] != base_config["vocab_size"]:
        raise ValueError(f"expected one embedding with {base_config['vocab_size']} rows, got {embeddings}")
    tied = base_config.get("tie_word_embeddings")
    if tied is None:
        # No key: the default belongs to the model class (True for Gemma, False for Llama), so the base's own
        # tensors decide.
        tied = LM_HEAD_WEIGHT not in base.tensors
    if not tied and LM_HEAD_WEIGHT not in base.tensors:
        raise ValueError(f"{LM_HEAD_WEIGHT} missing although tie_word_embeddings={tied}")
    indivisible = [
        name for name, tensor in base.tensors.items() if _is_quantised_weight(name, tensor) and tensor.shape[1] % group_size
    ]
    if indivisible:
        raise ValueError(f"in_features not a multiple of group size {group_size}: {indivisible[:MAX_REPORTED_NAMES]}")
    return bool(tied)


def expected_fixed_tensor_set(base: TensorSet, base_config: dict, spec: QuantFixedSpec) -> TensorSet:
    """Untied: lm_head.weight is required (BF16, base shape). Tied: a stored base head is optional, as an inert
    BF16 copy at the embedding's shape; a tied base without one expects none."""
    tied = _check_base(base, base_config, spec.group_size)
    expected: dict[str, TensorSpec] = {}
    optional: dict[str, TensorSpec] = {}
    for name, tensor in base.tensors.items():
        if tied and name == LM_HEAD_WEIGHT:
            embedding = next(t for n, t in base.tensors.items() if _is_embedding(n))
            optional[name] = TensorSpec(dtype=UNQUANTISED_DTYPE, shape=embedding.shape)
            continue
        if not _is_quantised_weight(name, tensor):
            expected[name] = TensorSpec(dtype=UNQUANTISED_DTYPE, shape=tensor.shape)
            continue
        prefix = name[: -len(WEIGHT_SUFFIX)]
        out_features, in_features = tensor.shape
        for suffix, packed in packed_layout(out_features, in_features, spec).items():
            expected[f"{prefix}.{suffix}"] = packed
    return TensorSet(tensors=expected, optional=optional)


def _listed(names: list[str]) -> str:
    shown = ", ".join(names[:MAX_REPORTED_NAMES])
    more = len(names) - MAX_REPORTED_NAMES
    return f"[{shown}{f', +{more} more' if more > 0 else ''}]"


def _described(tensor: TensorSpec) -> str:
    return f"{tensor.dtype}{tensor.shape}"


def check_fixed_submission(actual: TensorSet, expected: TensorSet) -> str | None:
    """None when {name: (dtype, shape)} matches exactly (optional tensors may be absent); otherwise why, capped."""
    allowed = {**expected.optional, **expected.tensors}
    missing = sorted(expected.tensors.keys() - actual.tensors.keys())
    extra = sorted(actual.tensors.keys() - allowed.keys())
    mismatched = sorted(name for name in allowed.keys() & actual.tensors.keys() if allowed[name] != actual.tensors[name])
    if not (missing or extra or mismatched):
        return None
    parts = []
    if missing:
        parts.append(f"missing {_listed(missing)}")
    if extra:
        parts.append(f"extra {_listed(extra)}")
    if mismatched:
        first = mismatched[0]
        parts.append(f"first mismatch {first} expected {_described(allowed[first])} got {_described(actual.tensors[first])}")
    return f"structural: {', '.join(parts)}"[:STRUCTURAL_FAILURE_MAX_CHARS]


class MixedBase(BaseModel):
    """What a mixed-precision submission is held to, from its base model: the tensors that stay bf16 (as in
    expected_fixed_tensor_set) and the [out, in] shape of every Linear weight that must be quantised, by module prefix."""

    unquantised: TensorSet
    linear: dict[str, list[int]]


class MixedLayout(BaseModel):
    """A mixed-precision submission as its shard headers store it: each quantised layer's format and the stored bits."""

    layer_formats: dict[str, QuantFixedSpec]
    stored_bits: int
    weights: int

    @property
    def bits_per_weight(self) -> float:
        return self.stored_bits / self.weights


def expected_mixed_base(base: TensorSet, base_config: dict, spec: QuantMixedSpec) -> MixedBase:
    """Every Linear weight's in_features must divide by the smallest allowed group size; larger groups are open to a
    layer only where they divide too (layer_format_of)."""
    tied = _check_base(base, base_config, min(spec.group_sizes))
    unquantised: dict[str, TensorSpec] = {}
    optional: dict[str, TensorSpec] = {}
    linear: dict[str, list[int]] = {}
    for name, tensor in base.tensors.items():
        if tied and name == LM_HEAD_WEIGHT:
            embedding = next(t for n, t in base.tensors.items() if _is_embedding(n))
            optional[name] = TensorSpec(dtype=UNQUANTISED_DTYPE, shape=embedding.shape)
        elif _is_quantised_weight(name, tensor):
            linear[name[: -len(WEIGHT_SUFFIX)]] = list(tensor.shape)
        else:
            unquantised[name] = TensorSpec(dtype=UNQUANTISED_DTYPE, shape=tensor.shape)
    return MixedBase(unquantised=TensorSet(tensors=unquantised, optional=optional), linear=linear)


def layer_format_of(
    tensors: dict[str, TensorSpec], out_features: int, in_features: int, spec: QuantMixedSpec
) -> QuantFixedSpec | None:
    """The allowed format whose packed layout is exactly tensors (keyed by suffix), or None. The layout pins the format:
    the packed width gives the bits, the scale width the group size and a zero point the asymmetry."""
    for layer_format in spec.layer_formats():
        if in_features % layer_format.group_size:
            continue
        if packed_layout(out_features, in_features, layer_format) == tensors:
            return layer_format
    return None


def _fused_siblings(prefix: str) -> list[str]:
    parent, _, leaf = prefix.rpartition(".")
    # Sibling layers vLLM loads as one fused layer: in mixed precision they share one format.
    for group in vcst.QUANT_FUSED_LINEAR_SHARDS.values():
        if leaf in group:
            return [f"{parent}.{member}" for member in group]
    return [prefix]


def _formats_described(formats: dict[str, QuantFixedSpec], names: list[str]) -> str:
    return ", ".join(f"{name}={formats[name].name}" for name in names[:MAX_REPORTED_NAMES])


def check_mixed_submission(actual: TensorSet, base: MixedBase, spec: QuantMixedSpec) -> tuple[str | None, MixedLayout | None]:
    """(None, layout) when the tensor set is the base's bf16 tensors plus every Linear in one allowed packed format, fused
    siblings share a format and the average stored bits per weight is within the budget; otherwise (why, layout or None)."""
    by_prefix: dict[str, dict[str, TensorSpec]] = {prefix: {} for prefix in base.linear}
    others: dict[str, TensorSpec] = {}
    kept = base.unquantised.tensors.keys() | base.unquantised.optional.keys()
    for name, tensor in actual.tensors.items():
        prefix, _, suffix = name.rpartition(".")
        if prefix in by_prefix and name not in kept:  # a layer's bias stays bf16, like the base's
            by_prefix[prefix][suffix] = tensor
        else:
            others[name] = tensor
    failure = check_fixed_submission(TensorSet(tensors=others), base.unquantised)
    if failure is not None:
        return failure, None

    formats: dict[str, QuantFixedSpec] = {}
    unmatched: list[str] = []
    for prefix, (out_features, in_features) in base.linear.items():
        layer_format = layer_format_of(by_prefix[prefix], out_features, in_features, spec)
        if layer_format is None:
            unmatched.append(prefix)
        else:
            formats[prefix] = layer_format
    if unmatched:
        first = unmatched[0]
        got = {suffix: _described(tensor) for suffix, tensor in sorted(by_prefix[first].items())}
        return (
            f"structural: {len(unmatched)} layers are in no allowed {spec.name} format, e.g. {first} {got}"[
                :STRUCTURAL_FAILURE_MAX_CHARS
            ],
            None,
        )

    for prefix in sorted(formats):
        siblings = [name for name in _fused_siblings(prefix) if name in formats]
        if len({formats[name] for name in siblings}) > 1:
            return f"structural: fused layers differ in format: {_formats_described(formats, siblings)}"[
                :STRUCTURAL_FAILURE_MAX_CHARS
            ], None

    layout = MixedLayout(
        layer_formats=formats,
        stored_bits=sum(formats[prefix].stored_bits(*shape) for prefix, shape in base.linear.items()),
        weights=sum(out_features * in_features for out_features, in_features in base.linear.values()),
    )
    if layout.stored_bits > Fraction(spec.max_bits_per_weight) * layout.weights:
        return (
            f"structural: {layout.bits_per_weight:.4f} bits per weight, over the {spec.max_bits_per_weight} budget",
            layout,
        )
    return None, layout


async def expected_tensor_set_for(
    base_repo: str, spec: QuantTaskSpec, token: str | None = HUGGINGFACE_TOKEN
) -> TensorSet | MixedBase:
    """What every entrant of a task is held to, computed once per task from the input it was given: the exact tensor set
    for one format, the base's bf16 tensors and Linear shapes for mixed precision."""
    try:
        base = await asyncio.to_thread(fetch_tensor_set, base_repo, token)
        base_config = await asyncio.to_thread(fetch_model_config, base_repo, token)
    except StructuralMismatch as e:
        raise ValueError(f"unsupported base model {base_repo}: {e}") from e
    if isinstance(spec, QuantMixedSpec):
        return expected_mixed_base(base, base_config, spec)
    return expected_fixed_tensor_set(base, base_config, spec)


async def fixed_submission_failure(repo: str, expected: TensorSet, token: str | None = HUGGINGFACE_TOKEN) -> str | None:
    """Scored-fail reason for a fixed-track repo, or None when it passes. Raises StructuralCheckUnavailable."""
    try:
        actual = await asyncio.to_thread(fetch_tensor_set, repo, token)
    except StructuralMismatch as e:
        return f"structural: {e}"
    return check_fixed_submission(actual, expected)


async def mixed_submission_failure(
    repo: str, base: MixedBase, spec: QuantMixedSpec, token: str | None = HUGGINGFACE_TOKEN
) -> str | None:
    """Scored-fail reason for a mixed-precision repo, or None when it passes: its shard headers must pass
    check_mixed_submission and its config.json must give every layer the format its weights are stored in.
    Raises StructuralCheckUnavailable."""
    try:
        actual = await asyncio.to_thread(fetch_tensor_set, repo, token)
        config = await asyncio.to_thread(fetch_model_config, repo, token)
    except StructuralMismatch as e:
        return f"structural: {e}"
    failure, layout = check_mixed_submission(actual, base, spec)
    if failure is not None:
        return failure
    try:
        failure, config_formats = await asyncio.to_thread(
            mixed_layer_formats_bounded, config, spec, list(base.linear), vcst.QUANT_CONFIG_RESOLVE_TIMEOUT_S
        )
    except OSError as e:
        raise StructuralCheckUnavailable(f"could not start the config target resolver for {repo}: {e}") from e
    if failure is None:
        failure = mixed_config_mismatch(config_formats, layout.layer_formats)
    return None if failure is None else f"structural: quantization_config: {failure}"[:STRUCTURAL_FAILURE_MAX_CHARS]

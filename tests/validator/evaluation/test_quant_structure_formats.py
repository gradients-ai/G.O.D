"""Structural check of every fixed format against small synthetic safetensors files.

Each submission is written to disk as a real safetensors file (header plus zeroed data) with the tensors a checkpoint of
that format holds, laid out by hand below rather than by packed_layout. Its header is then read back and compared with
the set the base model implies under the format's spec.
"""

import json
import math
import struct
from pathlib import Path

import pytest

from core.models.quant_models import LAUNCH_QUANT_FORMATS
from core.models.quant_models import QuantFixedSpec
from core.models.quant_models import QuantFormat
from validator.evaluation.quant_structure import TensorSet
from validator.evaluation.quant_structure import TensorSpec
from validator.evaluation.quant_structure import check_fixed_submission
from validator.evaluation.quant_structure import expected_fixed_tensor_set


DTYPE_BYTES = {"BF16": 2, "F32": 4, "I32": 4, "I64": 8}
HIDDEN, INTERMEDIATE, KV, VOCAB = 256, 512, 128, 64
DOWN = "model.layers.0.mlp.down_proj"
Q = "model.layers.0.self_attn.q_proj"
BASE_CONFIG = {"vocab_size": VOCAB, "tie_word_embeddings": False}
# Linear weights [out, in] of a one-block dense model.
LINEARS = {
    Q: (HIDDEN, HIDDEN),
    "model.layers.0.self_attn.k_proj": (KV, HIDDEN),
    "model.layers.0.self_attn.v_proj": (KV, HIDDEN),
    "model.layers.0.self_attn.o_proj": (HIDDEN, HIDDEN),
    "model.layers.0.mlp.gate_proj": (INTERMEDIATE, HIDDEN),
    "model.layers.0.mlp.up_proj": (INTERMEDIATE, HIDDEN),
    DOWN: (HIDDEN, INTERMEDIATE),
}
UNQUANTISED = {
    "model.embed_tokens.weight": [VOCAB, HIDDEN],
    "model.layers.0.input_layernorm.weight": [HIDDEN],
    "model.layers.0.post_attention_layernorm.weight": [HIDDEN],
    "model.norm.weight": [HIDDEN],
    "lm_head.weight": [VOCAB, HIDDEN],
}


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int]]]) -> Path:
    """A valid safetensors file: little-endian u64 header length, the JSON header, then zeroed tensor data."""
    header, offset = {}, 0
    for name, (dtype, shape) in tensors.items():
        size = DTYPE_BYTES[dtype] * math.prod(shape)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + size]}
        offset += size
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + bytes(offset))
    return path


def _read_tensor_set(path: Path) -> TensorSet:
    """What the hub's safetensors metadata reports for the file: name, dtype and shape per tensor."""
    raw = path.read_bytes()
    (length,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8 : 8 + length])
    header.pop("__metadata__", None)
    return TensorSet(tensors={name: TensorSpec(dtype=info["dtype"], shape=info["shape"]) for name, info in header.items()})


def _layer_tensors(out: int, inp: int, spec: QuantFixedSpec) -> dict[str, tuple[str, list[int]]]:
    """compressed-tensors pack-quantized: int32 words along in, zero points packed along out."""
    groups = inp // spec.group_size
    tensors = {
        "weight_packed": ("I32", [out, math.ceil(inp * spec.weight_bits / 32)]),
        "weight_scale": ("BF16", [out, groups]),
        "weight_shape": ("I64", [2]),
    }
    if not spec.symmetric:
        tensors["weight_zero_point"] = ("I32", [math.ceil(out * spec.weight_bits / 32), groups])
    return tensors


def _submission(spec: QuantFixedSpec) -> dict[str, tuple[str, list[int]]]:
    tensors = {name: ("BF16", shape) for name, shape in UNQUANTISED.items()}
    for prefix, (out, inp) in LINEARS.items():
        tensors.update({f"{prefix}.{suffix}": layout for suffix, layout in _layer_tensors(out, inp, spec).items()})
    return tensors


def _base() -> TensorSet:
    tensors = {name: TensorSpec(dtype="BF16", shape=shape) for name, shape in UNQUANTISED.items()}
    tensors.update({f"{prefix}.weight": TensorSpec(dtype="BF16", shape=list(shape)) for prefix, shape in LINEARS.items()})
    return TensorSet(tensors=tensors)


def _expected(spec: QuantFixedSpec) -> TensorSet:
    return expected_fixed_tensor_set(_base(), BASE_CONFIG, spec)


def _check(tmp_path: Path, tensors: dict[str, tuple[str, list[int]]], spec: QuantFixedSpec) -> str | None:
    actual = _read_tensor_set(_write_safetensors(tmp_path / "model.safetensors", tensors))
    return check_fixed_submission(actual, _expected(spec))


def _changed(spec: QuantFixedSpec, **changes: tuple[str, list[int]] | None) -> dict[str, tuple[str, list[int]]]:
    """The honest submission with tensors replaced, added, or removed (None)."""
    tensors = _submission(spec)
    for name, layout in changes.items():
        if layout is None:
            del tensors[name]
        else:
            tensors[name] = layout
    return tensors


@pytest.mark.parametrize("quant_format", list(QuantFormat), ids=lambda f: f.value)
def test_an_honest_checkpoint_passes(tmp_path, quant_format):
    spec = quant_format.spec()

    assert _check(tmp_path, _submission(spec), spec) is None


@pytest.mark.parametrize("quant_format", LAUNCH_QUANT_FORMATS, ids=lambda f: f.value)
@pytest.mark.parametrize("other", list(QuantFormat), ids=lambda f: f.value)
def test_another_formats_checkpoint_fails(tmp_path, quant_format, other):
    spec, other_spec = quant_format.spec(), other.spec()
    if other_spec == spec:
        pytest.skip("same format")

    assert _check(tmp_path, _submission(other_spec), spec).startswith("structural:")


@pytest.mark.parametrize("quant_format", LAUNCH_QUANT_FORMATS, ids=lambda f: f.value)
def test_a_layer_left_bf16_fails(tmp_path, quant_format):
    spec = quant_format.spec()
    tensors = {name: layout for name, layout in _submission(spec).items() if not name.startswith(f"{DOWN}.")}
    tensors[f"{DOWN}.weight"] = ("BF16", [HIDDEN, INTERMEDIATE])

    reason = _check(tmp_path, tensors, spec)

    assert reason.startswith(f"structural: missing [{DOWN}.") and f"{DOWN}.weight_packed" in reason
    assert f"extra [{DOWN}.weight]" in reason


@pytest.mark.parametrize("quant_format", LAUNCH_QUANT_FORMATS, ids=lambda f: f.value)
def test_an_extra_bf16_copy_of_a_weight_fails(tmp_path, quant_format):
    spec = quant_format.spec()

    reason = _check(tmp_path, _changed(spec, **{f"{DOWN}.weight": ("BF16", [HIDDEN, INTERMEDIATE])}), spec)

    assert reason == f"structural: extra [{DOWN}.weight]"


@pytest.mark.parametrize("quant_format", LAUNCH_QUANT_FORMATS, ids=lambda f: f.value)
def test_activation_scales_fail(tmp_path, quant_format):
    spec = quant_format.spec()

    reason = _check(tmp_path, _changed(spec, **{f"{DOWN}.input_scale": ("BF16", [1])}), spec)

    assert reason == f"structural: extra [{DOWN}.input_scale]"


@pytest.mark.parametrize("quant_format", LAUNCH_QUANT_FORMATS, ids=lambda f: f.value)
def test_fp32_scales_fail(tmp_path, quant_format):
    spec = quant_format.spec()
    dtype, shape = _submission(spec)[f"{DOWN}.weight_scale"]

    reason = _check(tmp_path, _changed(spec, **{f"{DOWN}.weight_scale": ("F32", shape)}), spec)

    assert f"first mismatch {DOWN}.weight_scale expected {dtype}{shape} got F32{shape}" in reason


@pytest.mark.parametrize("quant_format", LAUNCH_QUANT_FORMATS, ids=lambda f: f.value)
def test_a_smaller_group_fails(tmp_path, quant_format):
    spec = quant_format.spec()
    dtype, (out, groups) = _submission(spec)[f"{DOWN}.weight_scale"]

    reason = _check(tmp_path, _changed(spec, **{f"{DOWN}.weight_scale": (dtype, [out, groups * 2])}), spec)

    assert f"first mismatch {DOWN}.weight_scale" in reason


@pytest.mark.parametrize("quant_format", [QuantFormat.W3A16_SYM_G128, QuantFormat.W2A16_SYM_G64], ids=lambda f: f.value)
def test_a_zero_point_on_a_symmetric_format_fails(tmp_path, quant_format):
    spec = quant_format.spec()
    zero_point = ("I32", [math.ceil(HIDDEN * spec.weight_bits / 32), INTERMEDIATE // spec.group_size])

    reason = _check(tmp_path, _changed(spec, **{f"{DOWN}.weight_zero_point": zero_point}), spec)

    assert reason == f"structural: extra [{DOWN}.weight_zero_point]"


def test_symmetric_and_asymmetric_two_bit_g64_differ_only_by_zero_points():
    symmetric = _expected(QuantFormat.W2A16_SYM_G64.spec()).tensors
    asymmetric = _expected(QuantFormat.W2A16_ASYM_G64.spec()).tensors

    assert set(asymmetric) - set(symmetric) == {f"{prefix}.weight_zero_point" for prefix in LINEARS}
    assert all(asymmetric[name] == tensor for name, tensor in symmetric.items())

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
from core.models.quant_models import QuantWeightType
from validator.evaluation.quant_structure import TensorSet
from validator.evaluation.quant_structure import TensorSpec
from validator.evaluation.quant_structure import check_fixed_submission
from validator.evaluation.quant_structure import expected_fixed_tensor_set


DTYPE_BYTES = {"BF16": 2, "F32": 4, "I32": 4, "I64": 8, "U8": 1, "F8_E4M3": 1}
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
NEW_FORMATS = (
    QuantFormat.W3A16_SYM_G128,
    QuantFormat.W2A16_ASYM_G128,
    QuantFormat.W2A16_SYM_G64,
    QuantFormat.W2A16_ASYM_G32,
    QuantFormat.W4A8_FP8_G128,
    QuantFormat.NVFP4A16_G16,
    QuantFormat.MXFP4A16_G32,
)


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


def _int_tensors(out: int, inp: int, spec: QuantFixedSpec) -> dict[str, tuple[str, list[int]]]:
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


def _nvfp4_tensors(out: int, inp: int) -> dict[str, tuple[str, list[int]]]:
    return {
        "weight_packed": ("U8", [out, inp // 2]),
        "weight_scale": ("F8_E4M3", [out, inp // 16]),
        "weight_global_scale": ("F32", [1]),
    }


def _mxfp4_tensors(out: int, inp: int) -> dict[str, tuple[str, list[int]]]:
    return {"weight_packed": ("U8", [out, inp // 2]), "weight_scale": ("U8", [out, inp // 32])}


def _layer_tensors(out: int, inp: int, spec: QuantFixedSpec) -> dict[str, tuple[str, list[int]]]:
    if spec.weight_type == QuantWeightType.NVFP4:
        return _nvfp4_tensors(out, inp)
    if spec.weight_type == QuantWeightType.MXFP4:
        return _mxfp4_tensors(out, inp)
    return _int_tensors(out, inp, spec)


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


def test_every_launch_format_is_covered():
    assert set(LAUNCH_QUANT_FORMATS) <= set(NEW_FORMATS) | {QuantFormat.W3A16_ASYM_G128, QuantFormat.W2A16_ASYM_G64}


@pytest.mark.parametrize("quant_format", list(QuantFormat), ids=lambda f: f.value)
def test_an_honest_checkpoint_passes(tmp_path, quant_format):
    spec = quant_format.spec()

    assert _check(tmp_path, _submission(spec), spec) is None


@pytest.mark.parametrize("quant_format", NEW_FORMATS, ids=lambda f: f.value)
@pytest.mark.parametrize("other", list(QuantFormat), ids=lambda f: f.value)
def test_another_formats_checkpoint_fails(tmp_path, quant_format, other):
    spec, other_spec = quant_format.spec(), other.spec()
    if other_spec == spec:
        pytest.skip("same format")
    if _submission(other_spec) == _submission(spec):
        # Identical tensors: the formats differ only in what the config declares (W4A8fp8 vs W4A16), which the config
        # and loaded-layer checks decide.
        assert {quant_format, other} == {QuantFormat.W4A8_FP8_G128, QuantFormat.W4A16_SYM_G128}
        return

    assert _check(tmp_path, _submission(other_spec), spec).startswith("structural:")


@pytest.mark.parametrize("quant_format", NEW_FORMATS, ids=lambda f: f.value)
def test_a_layer_left_bf16_fails(tmp_path, quant_format):
    spec = quant_format.spec()
    tensors = {name: layout for name, layout in _submission(spec).items() if not name.startswith(f"{DOWN}.")}
    tensors[f"{DOWN}.weight"] = ("BF16", [HIDDEN, INTERMEDIATE])

    reason = _check(tmp_path, tensors, spec)

    assert reason.startswith(f"structural: missing [{DOWN}.") and f"{DOWN}.weight_packed" in reason
    assert f"extra [{DOWN}.weight]" in reason


@pytest.mark.parametrize("quant_format", NEW_FORMATS, ids=lambda f: f.value)
def test_an_extra_bf16_copy_of_a_weight_fails(tmp_path, quant_format):
    spec = quant_format.spec()

    reason = _check(tmp_path, _changed(spec, **{f"{DOWN}.weight": ("BF16", [HIDDEN, INTERMEDIATE])}), spec)

    assert reason == f"structural: extra [{DOWN}.weight]"


@pytest.mark.parametrize("quant_format", NEW_FORMATS, ids=lambda f: f.value)
def test_activation_scales_fail(tmp_path, quant_format):
    spec = quant_format.spec()
    smuggled = {f"{DOWN}.input_scale": ("BF16", [1]), f"{DOWN}.input_global_scale": ("F32", [1])}

    reason = _check(tmp_path, _changed(spec, **smuggled), spec)

    assert reason == f"structural: extra [{DOWN}.input_global_scale, {DOWN}.input_scale]"


@pytest.mark.parametrize("quant_format", NEW_FORMATS, ids=lambda f: f.value)
def test_fp32_scales_fail(tmp_path, quant_format):
    spec = quant_format.spec()
    dtype, shape = _submission(spec)[f"{DOWN}.weight_scale"]

    reason = _check(tmp_path, _changed(spec, **{f"{DOWN}.weight_scale": ("F32", shape)}), spec)

    assert f"first mismatch {DOWN}.weight_scale expected {dtype}{shape} got F32{shape}" in reason


@pytest.mark.parametrize("quant_format", NEW_FORMATS, ids=lambda f: f.value)
def test_a_smaller_group_fails(tmp_path, quant_format):
    spec = quant_format.spec()
    dtype, (out, groups) = _submission(spec)[f"{DOWN}.weight_scale"]

    reason = _check(tmp_path, _changed(spec, **{f"{DOWN}.weight_scale": (dtype, [out, groups * 2])}), spec)

    assert f"first mismatch {DOWN}.weight_scale" in reason


@pytest.mark.parametrize(
    "quant_format", [QuantFormat.W3A16_SYM_G128, QuantFormat.W2A16_SYM_G64, QuantFormat.W4A8_FP8_G128], ids=lambda f: f.value
)
def test_a_zero_point_on_a_symmetric_integer_format_fails(tmp_path, quant_format):
    spec = quant_format.spec()
    zero_point = ("I32", [math.ceil(HIDDEN * spec.weight_bits / 32), INTERMEDIATE // spec.group_size])

    reason = _check(tmp_path, _changed(spec, **{f"{DOWN}.weight_zero_point": zero_point}), spec)

    assert reason == f"structural: extra [{DOWN}.weight_zero_point]"


@pytest.mark.parametrize("quant_format", [QuantFormat.NVFP4A16_G16, QuantFormat.MXFP4A16_G32], ids=lambda f: f.value)
@pytest.mark.parametrize(
    "smuggled",
    [
        {"weight_shape": ("I64", [2])},
        {"weight_zero_point": ("U8", [HIDDEN, INTERMEDIATE // 16])},
        {"weight_g_idx": ("I32", [INTERMEDIATE])},
    ],
    ids=["weight-shape", "zero-point", "g-idx"],
)
def test_integer_side_tensors_on_a_float_format_fail(tmp_path, quant_format, smuggled):
    spec = quant_format.spec()
    ((suffix, layout),) = smuggled.items()

    reason = _check(tmp_path, _changed(spec, **{f"{DOWN}.{suffix}": layout}), spec)

    assert reason == f"structural: extra [{DOWN}.{suffix}]"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({f"{DOWN}.weight_scale": ("BF16", [HIDDEN, INTERMEDIATE // 16])}, "expected F8_E4M3[256, 32] got BF16[256, 32]"),
        ({f"{DOWN}.weight_global_scale": None}, f"missing [{DOWN}.weight_global_scale]"),
        ({f"{DOWN}.weight_global_scale": ("F32", [2])}, "expected F32[1] got F32[2]"),
        ({f"{DOWN}.weight_global_scale": ("BF16", [1])}, "expected F32[1] got BF16[1]"),
        ({f"{DOWN}.weight_packed": ("I32", [HIDDEN, INTERMEDIATE // 8])}, "expected U8[256, 256] got I32[256, 64]"),
        ({f"{DOWN}.weight_packed": ("U8", [HIDDEN, INTERMEDIATE])}, "expected U8[256, 256] got U8[256, 512]"),
    ],
    ids=["bf16-scales", "no-global-scale", "per-part-global-scales", "bf16-global-scale", "int32-packing", "8-bit-values"],
)
def test_nvfp4_precision_smuggling_fails(tmp_path, change, message):
    spec = QuantFormat.NVFP4A16_G16.spec()

    assert message in _check(tmp_path, _changed(spec, **change), spec)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({f"{DOWN}.weight_scale": ("F8_E4M3", [HIDDEN, INTERMEDIATE // 32])}, "expected U8[256, 16] got F8_E4M3[256, 16]"),
        ({f"{DOWN}.weight_scale": ("BF16", [HIDDEN, INTERMEDIATE // 32])}, "expected U8[256, 16] got BF16[256, 16]"),
        ({f"{DOWN}.weight_global_scale": ("F32", [1])}, f"extra [{DOWN}.weight_global_scale]"),
        ({f"{DOWN}.weight_packed": ("U8", [HIDDEN, INTERMEDIATE])}, "expected U8[256, 256] got U8[256, 512]"),
    ],
    ids=["fp8-scales", "bf16-scales", "global-scale", "8-bit-values"],
)
def test_mxfp4_precision_smuggling_fails(tmp_path, change, message):
    spec = QuantFormat.MXFP4A16_G32.spec()

    assert message in _check(tmp_path, _changed(spec, **change), spec)


def test_symmetric_and_asymmetric_two_bit_g64_differ_only_by_zero_points():
    symmetric = _expected(QuantFormat.W2A16_SYM_G64.spec()).tensors
    asymmetric = _expected(QuantFormat.W2A16_ASYM_G64.spec()).tensors

    assert set(asymmetric) - set(symmetric) == {f"{prefix}.weight_zero_point" for prefix in LINEARS}
    assert all(asymmetric[name] == tensor for name, tensor in symmetric.items())

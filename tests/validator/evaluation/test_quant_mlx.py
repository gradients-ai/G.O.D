"""MLX compression tasks: the layout check, the decode to bf16 and the evaluator's dispatch by kind."""

import importlib
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import numpy as np
import pytest

import validator.evaluation.constants as vcst
from core.models.quant_models import QuantFormat
from core.models.quant_models import QuantKind
from core.models.quant_models import QuantMixedFormat
from core.models.quant_models import QuantMlxFormat
from core.models.quant_models import QuantMlxSpec
from tests.validator.evaluation import fake_vllm
from tests.validator.evaluation.mlx_reference import mlx_quantize
from tests.validator.evaluation.mlx_reference import pack_bitstream
from validator.evaluation.errors import EVALUATION_ERROR_RESULT_KEY
from validator.evaluation.evaluators import quant
from validator.evaluation.quant_loss import QuantEvalExample
from validator.evaluation.quant_loss import score_examples
from validator.evaluation.quant_mlx import MlxBase
from validator.evaluation.quant_mlx import check_mlx_submission
from validator.evaluation.quant_mlx import expected_mlx_base
from validator.evaluation.quant_mlx import mlx_config_failure
from validator.evaluation.quant_mlx import mlx_layout_failure
from validator.evaluation.quant_mlx import mlx_packed_layout
from validator.evaluation.quant_mlx import mlx_quantised_layers
from validator.evaluation.quant_mlx import stored_layout
from validator.evaluation.quant_structure import TensorSet
from validator.evaluation.quant_structure import TensorSpec


ALL_SPECS = [quant_format.spec() for quant_format in QuantMlxFormat]
SPEC = QuantMlxFormat.MLX_3BIT_G64.spec()
HIDDEN, VOCAB = 128, 50
Q_PROJ = "model.layers.0.self_attn.q_proj"
DOWN_PROJ = "model.layers.0.mlp.down_proj"
EMBED = "model.embed_tokens"
LM_HEAD = "lm_head"
# A one-layer decoder: every dimension divides by 128, so every format applies.
BASE_SHAPES: dict[str, list[int]] = {
    f"{EMBED}.weight": [VOCAB, HIDDEN],
    f"{Q_PROJ}.weight": [HIDDEN, HIDDEN],
    f"{Q_PROJ}.bias": [HIDDEN],
    f"{DOWN_PROJ}.weight": [HIDDEN, 2 * HIDDEN],
    "model.layers.0.input_layernorm.weight": [HIDDEN],
    "model.norm.weight": [HIDDEN],
    f"{LM_HEAD}.weight": [VOCAB, HIDDEN],
}
BASE_CONFIG = {"vocab_size": VOCAB, "tie_word_embeddings": False}


def _base_set(shapes: dict[str, list[int]] = BASE_SHAPES) -> TensorSet:
    return TensorSet(tensors={name: TensorSpec(dtype="BF16", shape=shape) for name, shape in shapes.items()})


def _base(spec: QuantMlxSpec = SPEC) -> MlxBase:
    return expected_mlx_base(_base_set(), BASE_CONFIG, spec)


def _packed(prefix: str, shape: list[int], spec: QuantMlxSpec, float_dtype: str = "BF16") -> dict[str, TensorSpec]:
    layout = mlx_packed_layout(shape[0], shape[1], spec)
    return {
        f"{prefix}.weight": TensorSpec(dtype="U32", shape=layout["weight"]),
        f"{prefix}.scales": TensorSpec(dtype=float_dtype, shape=layout["scales"]),
        f"{prefix}.biases": TensorSpec(dtype=float_dtype, shape=layout["biases"]),
    }


def _honest(spec: QuantMlxSpec = SPEC, quantise_embeddings: bool = False, float_dtype: str = "BF16") -> dict[str, TensorSpec]:
    """The tensor set of an honest upload: both Linear layers packed, the embedding and head packed or float."""
    quantised = [Q_PROJ, DOWN_PROJ] + ([EMBED, LM_HEAD] if quantise_embeddings else [])
    tensors: dict[str, TensorSpec] = {}
    for name, shape in BASE_SHAPES.items():
        prefix = name.removesuffix(".weight")
        if name.endswith(".weight") and prefix in quantised:
            tensors.update(_packed(prefix, shape, spec, float_dtype))
        else:
            tensors[name] = TensorSpec(dtype=float_dtype, shape=shape)
    return tensors


def _config(spec: QuantMlxSpec = SPEC, **extra) -> dict:
    return {"model_type": "qwen2", "quantization": {"group_size": spec.group_size, "bits": spec.bits, **extra}}


class TestExpectedBase:
    def test_linear_layers_must_be_quantised_and_the_embedding_and_head_may_be(self) -> None:
        base = _base()

        assert base.linear == {Q_PROJ: [HIDDEN, HIDDEN], DOWN_PROJ: [HIDDEN, 2 * HIDDEN]}
        assert base.either == {EMBED: [VOCAB, HIDDEN], LM_HEAD: [VOCAB, HIDDEN]}
        assert set(base.unquantised) == {f"{Q_PROJ}.bias", "model.layers.0.input_layernorm.weight", "model.norm.weight"}
        assert base.unused == []

    def test_a_tied_bases_stored_head_is_unused(self) -> None:
        base = expected_mlx_base(_base_set(), {**BASE_CONFIG, "tie_word_embeddings": True}, SPEC)

        assert base.either == {EMBED: [VOCAB, HIDDEN]}
        assert base.unused == [LM_HEAD]

    def test_a_base_the_group_size_does_not_divide_is_unsupported(self) -> None:
        shapes = {**BASE_SHAPES, f"{DOWN_PROJ}.weight": [HIDDEN, 96]}

        with pytest.raises(ValueError):
            expected_mlx_base(_base_set(shapes), BASE_CONFIG, QuantMlxFormat.MLX_4BIT_G64.spec())


class TestLayout:
    @pytest.mark.parametrize("spec", ALL_SPECS, ids=lambda spec: spec.name)
    def test_packed_shapes(self, spec) -> None:
        layout = mlx_packed_layout(HIDDEN, 2 * HIDDEN, spec)

        assert layout == {
            "weight": [HIDDEN, 2 * HIDDEN * spec.bits // 32],
            "scales": [HIDDEN, 2 * HIDDEN // spec.group_size],
            "biases": [HIDDEN, 2 * HIDDEN // spec.group_size],
        }

    @pytest.mark.parametrize("spec", ALL_SPECS, ids=lambda spec: spec.name)
    @pytest.mark.parametrize("quantise_embeddings", [False, True])
    @pytest.mark.parametrize("float_dtype", ["BF16", "F16"])
    def test_an_honest_upload_passes_in_every_format(self, spec, quantise_embeddings, float_dtype) -> None:
        actual = TensorSet(tensors=_honest(spec, quantise_embeddings, float_dtype))

        assert mlx_layout_failure(actual, _config(spec), _base(spec), spec) is None

    def test_what_mlx_lm_convert_writes_by_default_passes(self) -> None:
        # Everything with a 2-D weight quantised, the block mirrored under quantization_config, mode stated.
        config = _config(SPEC, mode="affine")
        config["quantization_config"] = dict(config["quantization"])

        assert mlx_layout_failure(TensorSet(tensors=_honest(quantise_embeddings=True)), config, _base(), SPEC) is None

    def test_only_the_embedding_quantised_passes(self) -> None:
        tensors = _honest()
        del tensors[f"{EMBED}.weight"]
        tensors.update(_packed(EMBED, [VOCAB, HIDDEN], SPEC))

        assert check_mlx_submission(TensorSet(tensors=tensors), _base(), SPEC) is None

    @pytest.mark.parametrize("other", [spec for spec in ALL_SPECS if spec != SPEC], ids=lambda spec: spec.name)
    def test_a_layer_in_any_other_format_fails(self, other) -> None:
        tensors = _honest()
        tensors.update(_packed(DOWN_PROJ, [HIDDEN, 2 * HIDDEN], other))

        failure = check_mlx_submission(TensorSet(tensors=tensors), _base(), SPEC)

        assert failure is not None and DOWN_PROJ in failure and SPEC.name in failure

    def test_an_embedding_in_another_format_fails(self) -> None:
        tensors = _honest(quantise_embeddings=True)
        tensors.update(_packed(EMBED, [VOCAB, HIDDEN], QuantMlxFormat.MLX_4BIT_G64.spec()))

        assert EMBED in check_mlx_submission(TensorSet(tensors=tensors), _base(), SPEC)

    def test_an_unquantised_linear_layer_fails(self) -> None:
        tensors = _honest()
        for suffix in ("weight", "scales", "biases"):
            del tensors[f"{Q_PROJ}.{suffix}"]
        tensors[f"{Q_PROJ}.weight"] = TensorSpec(dtype="BF16", shape=[HIDDEN, HIDDEN])

        assert Q_PROJ in check_mlx_submission(TensorSet(tensors=tensors), _base(), SPEC)

    @pytest.mark.parametrize("missing", [f"{Q_PROJ}.scales", f"{Q_PROJ}.biases", f"{Q_PROJ}.weight", f"{EMBED}.weight"])
    def test_a_missing_tensor_fails(self, missing) -> None:
        tensors = _honest()
        del tensors[missing]

        assert check_mlx_submission(TensorSet(tensors=tensors), _base(), SPEC) is not None

    @pytest.mark.parametrize(
        ("name", "dtype"),
        [
            (f"{Q_PROJ}.weight", "I32"),
            (f"{Q_PROJ}.scales", "F32"),
            (f"{Q_PROJ}.biases", "F16"),  # scales stay BF16: the pair must share a dtype
            ("model.norm.weight", "F32"),
            (f"{EMBED}.weight", "F32"),
            (f"{Q_PROJ}.bias", "F64"),
        ],
    )
    def test_a_wrong_dtype_fails(self, name, dtype) -> None:
        tensors = _honest()
        tensors[name] = TensorSpec(dtype=dtype, shape=tensors[name].shape)

        assert check_mlx_submission(TensorSet(tensors=tensors), _base(), SPEC) is not None

    @pytest.mark.parametrize("name", [f"{Q_PROJ}.weight", f"{Q_PROJ}.scales", "model.norm.weight", f"{LM_HEAD}.weight"])
    def test_a_wrong_shape_fails(self, name) -> None:
        tensors = _honest()
        tensors[name] = TensorSpec(dtype=tensors[name].dtype, shape=[*tensors[name].shape[:-1], tensors[name].shape[-1] + 1])

        assert check_mlx_submission(TensorSet(tensors=tensors), _base(), SPEC) is not None

    @pytest.mark.parametrize("extra", ["model.layers.1.mlp.down_proj.weight", f"{Q_PROJ}.weight_packed", "adapter.scales"])
    def test_a_tensor_the_base_does_not_have_fails(self, extra) -> None:
        tensors = _honest()
        tensors[extra] = TensorSpec(dtype="BF16", shape=[4, 4])

        assert "the base does not have" in check_mlx_submission(TensorSet(tensors=tensors), _base(), SPEC)

    def test_a_tied_base_takes_an_upload_with_or_without_a_head(self) -> None:
        base = expected_mlx_base(_base_set(), {**BASE_CONFIG, "tie_word_embeddings": True}, SPEC)
        with_head = _honest()
        without_head = {name: tensor for name, tensor in with_head.items() if not name.startswith(LM_HEAD)}

        assert check_mlx_submission(TensorSet(tensors=with_head), base, SPEC) is None
        assert check_mlx_submission(TensorSet(tensors=without_head), base, SPEC) is None

    def test_the_reason_is_capped(self) -> None:
        failure = check_mlx_submission(TensorSet(tensors={}), _base(), SPEC)

        assert failure.startswith("structural: ") and len(failure) <= 350

    def test_the_quantised_layers_of_an_upload(self) -> None:
        assert mlx_quantised_layers(TensorSet(tensors=_honest()), _base()) == [Q_PROJ, DOWN_PROJ]
        assert mlx_quantised_layers(TensorSet(tensors=_honest(quantise_embeddings=True)), _base()) == [
            Q_PROJ,
            DOWN_PROJ,
            EMBED,
            LM_HEAD,
        ]


class TestConfig:
    def test_the_formats_own_config_passes(self) -> None:
        assert mlx_config_failure(_config(), SPEC) is None
        assert mlx_config_failure(_config(mode="affine"), SPEC) is None

    @pytest.mark.parametrize(
        "config",
        [
            None,
            [],
            {"model_type": "qwen2"},
            {"quantization": "4bit"},
            {"quantization": {"group_size": 64}},
            {"quantization": {"group_size": 64, "bits": 4}},
            {"quantization": {"group_size": 32, "bits": 3}},
            {"quantization": {"group_size": 64.5, "bits": 3}},
            {"quantization": {"group_size": 64, "bits": "3"}},
            {"quantization": {"group_size": 64, "bits": 3, "mode": "mxfp4"}},
            {"quantization": {"group_size": 64, "bits": 3, Q_PROJ: {"group_size": 32, "bits": 4}}},
            {"quantization": {"group_size": 64, "bits": 3, EMBED: False}},
            {"quantization": {"group_size": 64, "bits": 3}, "quantization_config": {"group_size": 64, "bits": 4}},
        ],
    )
    def test_any_other_config_fails(self, config) -> None:
        assert mlx_config_failure(config, SPEC) is not None

    def test_true_is_not_a_bit_width(self) -> None:
        assert mlx_config_failure({"quantization": {"group_size": 64, "bits": True}}, SPEC) is not None

    def test_a_config_failure_is_a_structural_fail(self) -> None:
        failure = mlx_layout_failure(TensorSet(tensors=_honest()), {"quantization": {"group_size": 64, "bits": 4}}, _base(), SPEC)

        assert failure.startswith("structural: quantization is")


# ---- The decode (torch) ----

torch = pytest.importorskip("torch", reason="the MLX decode runs on torch")
safetensors_torch = pytest.importorskip("safetensors.torch")

from validator.evaluation import quant_mlx_decode  # noqa: E402
from validator.evaluation.quant_mlx_decode import MlxSubmissionInvalid  # noqa: E402
from validator.evaluation.quant_mlx_decode import decode_mlx_checkpoint  # noqa: E402
from validator.evaluation.quant_mlx_decode import dequantise_mlx_weight  # noqa: E402
from validator.evaluation.quant_mlx_decode import local_tensor_files  # noqa: E402
from validator.evaluation.quant_mlx_decode import local_tensor_set  # noqa: E402
from validator.evaluation.quant_mlx_decode import unpack_mlx_weight  # noqa: E402


def _weight(shape: list[int], seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(shape).astype(np.float32) * 0.05


def _u32(array: np.ndarray):
    return torch.from_numpy(array.astype(np.int64)).to(torch.uint32)


class TestUnpack:
    @pytest.mark.parametrize("spec", ALL_SPECS, ids=lambda spec: spec.name)
    def test_round_trip_through_the_reference_packer(self, spec) -> None:
        weight = _weight([6, 256], seed=spec.bits * 1000 + spec.group_size)
        packed, scales, biases, values = mlx_quantize(weight, spec.group_size, spec.bits)

        unpacked = unpack_mlx_weight(_u32(packed), spec.bits, 256)

        assert packed.dtype == np.uint32 and list(packed.shape) == mlx_packed_layout(6, 256, spec)["weight"]
        assert unpacked.dtype == torch.int64
        assert np.array_equal(unpacked.numpy(), values)

    @pytest.mark.parametrize("bits", [2, 3, 4])
    def test_every_value_at_every_position(self, bits) -> None:
        # Row r holds value (r + j) % 2**bits at position j: each value passes through each bit offset.
        values = (np.arange(1 << bits)[:, None] + np.arange(64)[None, :]) % (1 << bits)

        unpacked = unpack_mlx_weight(_u32(pack_bitstream(values.astype(np.uint32), bits)), bits, 64)

        assert np.array_equal(unpacked.numpy(), values)

    def test_three_bit_values_straddle_words_little_endian(self) -> None:
        # Value 10 occupies bits 30-32: its low two bits are the top of word 0, its high bit the bottom of word 1.
        values = np.zeros((1, 32), dtype=np.uint32)
        values[0, 10] = 0b101
        values[0, 21] = 0b110  # bits 63-65: low bit in word 1, high two bits in word 2
        packed = pack_bitstream(values, 3)

        assert packed.tolist() == [[0b01 << 30, 0b1, 0b11]]
        assert unpack_mlx_weight(_u32(packed), 3, 32).tolist() == values.tolist()

    def test_two_and_four_bit_values_sit_at_j_times_bits(self) -> None:
        assert unpack_mlx_weight(_u32(np.array([[0b11_01_10]])), 2, 16).tolist()[0][:4] == [0b10, 0b01, 0b11, 0]
        assert unpack_mlx_weight(_u32(np.array([[0xF0000001]])), 4, 8).tolist() == [[1, 0, 0, 0, 0, 0, 0, 0xF]]

    def test_the_top_bit_of_a_word_is_not_a_sign(self) -> None:
        packed = _u32(np.array([[0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF]]))

        assert unpack_mlx_weight(packed, 3, 32).tolist() == [[7] * 32]

    def test_a_packed_weight_of_the_wrong_width_is_invalid(self) -> None:
        with pytest.raises(MlxSubmissionInvalid):
            unpack_mlx_weight(_u32(np.zeros((2, 5))), 3, 64)


class TestDequantise:
    @pytest.mark.parametrize("spec", ALL_SPECS, ids=lambda spec: spec.name)
    def test_the_decode_is_scales_times_q_plus_biases_per_group(self, spec) -> None:
        weight = _weight([8, 256], seed=7)
        packed, scales, biases, values = mlx_quantize(weight, spec.group_size, spec.bits)
        groups = values.reshape(8, -1, spec.group_size).astype(np.float32)
        expected = (scales[:, :, None] * groups + biases[:, :, None]).reshape(8, 256)

        decoded = dequantise_mlx_weight(_u32(packed), torch.from_numpy(scales), torch.from_numpy(biases), spec)

        assert decoded.dtype == torch.bfloat16 and list(decoded.shape) == [8, 256]
        assert torch.equal(decoded, torch.from_numpy(expected).to(torch.bfloat16))

    @pytest.mark.parametrize("spec", ALL_SPECS, ids=lambda spec: spec.name)
    def test_the_round_trip_is_within_a_step_of_the_original(self, spec) -> None:
        weight = _weight([8, 256], seed=11)
        packed, scales, biases, _ = mlx_quantize(weight, spec.group_size, spec.bits)

        decoded = dequantise_mlx_weight(_u32(packed), torch.from_numpy(scales), torch.from_numpy(biases), spec)

        step = np.repeat(np.abs(scales), spec.group_size, axis=1)
        error = np.abs(decoded.to(torch.float32).numpy() - weight)
        # One quantisation step (MLX snaps the scale so that zero is exact, which can clip the far edge of a group by up
        # to a step), plus bf16 rounding of the result (8 significant bits).
        assert np.all(error <= step + np.abs(weight) * 2**-8 + 1e-6)
        assert np.median(error / step) < 0.3

    @pytest.mark.parametrize("float_dtype", [torch.float16, torch.bfloat16])
    def test_stored_scale_dtypes_decode_in_float32(self, float_dtype) -> None:
        spec = QuantMlxFormat.MLX_4BIT_G32.spec()
        packed, scales, biases, values = mlx_quantize(_weight([4, 64]), 32, 4)
        stored_scales, stored_biases = torch.from_numpy(scales).to(float_dtype), torch.from_numpy(biases).to(float_dtype)
        expected = stored_scales.float().unsqueeze(-1) * torch.from_numpy(values.astype(np.float32)).view(4, 2, 32)
        expected = (expected + stored_biases.float().unsqueeze(-1)).view(4, 64).to(torch.bfloat16)

        assert torch.equal(dequantise_mlx_weight(_u32(packed), stored_scales, stored_biases, spec), expected)

    def test_rows_are_decoded_in_steps_without_changing_the_result(self, monkeypatch) -> None:
        packed, scales, biases, _ = mlx_quantize(_weight([9, 128]), 64, 3)
        args = (_u32(packed), torch.from_numpy(scales), torch.from_numpy(biases), SPEC)
        whole = dequantise_mlx_weight(*args)
        monkeypatch.setattr(quant_mlx_decode, "UNPACK_CHUNK_VALUES", 128 * 2)

        assert torch.equal(dequantise_mlx_weight(*args), whole)


class TestAgainstRealMlx:
    """The reference packer and the decode against mlx.core itself, where mlx installs (it does on Linux x86 CPU)."""

    @pytest.mark.parametrize("spec", ALL_SPECS, ids=lambda spec: spec.name)
    def test_mlx_quantize_and_dequantize_agree_with_ours(self, spec) -> None:
        mx = pytest.importorskip("mlx.core", reason="mlx is not installed")
        weight = _weight([6, 256], seed=spec.bits * 31 + spec.group_size)

        mlx_packed, mlx_scales, mlx_biases = (
            np.array(part) for part in mx.quantize(mx.array(weight), group_size=spec.group_size, bits=spec.bits)
        )
        mlx_decoded = np.array(
            mx.dequantize(
                mx.array(mlx_packed), mx.array(mlx_scales), mx.array(mlx_biases), group_size=spec.group_size, bits=spec.bits
            )
        )
        packed, scales, biases, _ = mlx_quantize(weight, spec.group_size, spec.bits)
        decoded = dequantise_mlx_weight(_u32(mlx_packed), torch.from_numpy(mlx_scales), torch.from_numpy(mlx_biases), spec)

        assert mlx_packed.dtype == np.uint32 and np.array_equal(mlx_packed, packed)
        assert np.array_equal(mlx_scales, scales) and np.array_equal(mlx_biases, biases)
        # MLX's float32 result, rounded to bf16, is ours (an ulp of float32 apart before rounding).
        assert np.allclose(decoded.to(torch.float32).numpy(), mlx_decoded, rtol=2**-7, atol=1e-6)
        assert np.abs(decoded.to(torch.float32).numpy() - mlx_decoded).max() <= np.abs(mlx_decoded).max() * 2**-8


def _write_checkpoint(directory: Path, spec: QuantMlxSpec, quantise_embeddings: bool, shards: int = 1) -> dict:
    """An MLX checkpoint of the tiny base on disk; returns the float32 weights it stands for, by base tensor name."""
    stored: dict = {}
    decoded: dict[str, np.ndarray] = {}
    quantised = [Q_PROJ, DOWN_PROJ] + ([EMBED, LM_HEAD] if quantise_embeddings else [])
    for index, (name, shape) in enumerate(BASE_SHAPES.items()):
        original = _weight(shape, seed=index)
        prefix = name.removesuffix(".weight")
        if name.endswith(".weight") and prefix in quantised:
            packed, scales, biases, values = mlx_quantize(original, spec.group_size, spec.bits)
            stored[f"{prefix}.weight"] = _u32(packed)
            stored[f"{prefix}.scales"] = torch.from_numpy(scales).to(torch.bfloat16)
            stored[f"{prefix}.biases"] = torch.from_numpy(biases).to(torch.bfloat16)
            groups = values.reshape(shape[0], -1, spec.group_size).astype(np.float32)
            rebuilt = stored[f"{prefix}.scales"].float().numpy()[:, :, None] * groups
            decoded[name] = (rebuilt + stored[f"{prefix}.biases"].float().numpy()[:, :, None]).reshape(shape)
        else:
            stored[name] = torch.from_numpy(original).to(torch.float16)
            decoded[name] = stored[name].float().numpy()
    names = sorted(stored)
    for shard in range(shards):
        part = {name: stored[name] for name in names[shard::shards]}
        safetensors_torch.save_file(part, str(directory / f"model-{shard:05d}.safetensors"), metadata={"format": "mlx"})
    (directory / "config.json").write_text(json.dumps(_config(spec)))
    return decoded


def _load_dir(directory: Path) -> dict:
    loaded: dict = {}
    for path in sorted(directory.glob("*.safetensors")):
        loaded.update(safetensors_torch.load_file(str(path)))
    return loaded


class TestDecodeCheckpoint:
    @pytest.mark.parametrize("spec", ALL_SPECS, ids=lambda spec: spec.name)
    @pytest.mark.parametrize("quantise_embeddings", [False, True])
    def test_the_decoded_model_is_the_base_tensor_set_in_bf16(self, tmp_path, spec, quantise_embeddings) -> None:
        upload, dest = tmp_path / "upload", tmp_path / "decoded"
        upload.mkdir()
        dest.mkdir()
        expected = _write_checkpoint(upload, spec, quantise_embeddings, shards=3)
        files = local_tensor_files(upload)
        base = _base(spec)

        assert mlx_layout_failure(local_tensor_set(files), json.loads((upload / "config.json").read_text()), base, spec) is None
        decode_mlx_checkpoint(files, dest, base, spec)
        decoded = _load_dir(dest)

        assert {name: list(tensor.shape) for name, tensor in decoded.items()} == BASE_SHAPES
        assert all(tensor.dtype == torch.bfloat16 for tensor in decoded.values())
        for name, tensor in decoded.items():
            assert torch.equal(tensor, torch.from_numpy(expected[name]).to(torch.bfloat16)), name

    def test_small_shards_split_the_output(self, tmp_path) -> None:
        upload, dest = tmp_path / "upload", tmp_path / "decoded"
        upload.mkdir()
        dest.mkdir()
        _write_checkpoint(upload, SPEC, False)

        decode_mlx_checkpoint(local_tensor_files(upload), dest, _base(), SPEC, max_shard_bytes=HIDDEN * HIDDEN * 2)

        assert len(list(dest.glob("*.safetensors"))) > 2
        assert {name: list(tensor.shape) for name, tensor in _load_dir(dest).items()} == BASE_SHAPES

    def test_a_tied_bases_stored_head_is_dropped(self, tmp_path) -> None:
        upload, dest = tmp_path / "upload", tmp_path / "decoded"
        upload.mkdir()
        dest.mkdir()
        _write_checkpoint(upload, SPEC, False)
        base = expected_mlx_base(_base_set(), {**BASE_CONFIG, "tie_word_embeddings": True}, SPEC)

        decode_mlx_checkpoint(local_tensor_files(upload), dest, base, SPEC)

        assert f"{LM_HEAD}.weight" not in _load_dir(dest)

    def test_a_tensor_stored_twice_is_invalid(self, tmp_path) -> None:
        _write_checkpoint(tmp_path, SPEC, False)
        safetensors_torch.save_file({"model.norm.weight": torch.zeros(HIDDEN)}, str(tmp_path / "zz.safetensors"))

        with pytest.raises(MlxSubmissionInvalid, match="stored in both"):
            local_tensor_files(tmp_path)

    def test_a_corrupt_shard_is_invalid(self, tmp_path) -> None:
        (tmp_path / "model.safetensors").write_bytes(b"not a safetensors file")

        with pytest.raises(MlxSubmissionInvalid, match="not a readable safetensors file"):
            local_tensor_files(tmp_path)

    def test_no_weights_is_invalid(self, tmp_path) -> None:
        with pytest.raises(MlxSubmissionInvalid, match="no safetensors weights"):
            local_tensor_files(tmp_path)


class _Hub:
    """Stands in for the hub: the base's metadata, the upload's file list and the two downloads."""

    def __init__(self, monkeypatch, upload: Path, upload_files: dict[str, int] | None = None) -> None:
        self.downloads: list[dict] = []
        sizes = upload_files or {path.name: path.stat().st_size for path in upload.glob("*.safetensors")}
        monkeypatch.setattr(quant_mlx_decode, "fetch_tensor_set", lambda repo, token: _base_set())
        monkeypatch.setattr(quant_mlx_decode, "fetch_model_config", lambda repo, token: BASE_CONFIG)
        monkeypatch.setattr(
            quant_mlx_decode, "_upload_files", lambda repo, token: quant_mlx_decode.UploadListing(sizes, "abc123")
        )

        def snapshot_download(repo, local_dir, token, allow_patterns=None, ignore_patterns=None, revision=None):
            self.downloads.append({"repo": repo, "allow": allow_patterns, "ignore": ignore_patterns, "revision": revision})
            if repo == "org/base":
                (Path(local_dir) / "config.json").write_text(json.dumps({"model_type": "qwen2", **BASE_CONFIG}))
                (Path(local_dir) / "tokenizer.json").write_text("{}")
                (Path(local_dir) / "model.safetensors.index.json").write_text("{}")
            else:
                for path in upload.iterdir():
                    (Path(local_dir) / path.name).write_bytes(path.read_bytes())

        monkeypatch.setattr(quant_mlx_decode, "snapshot_download", snapshot_download)


class TestMaterialise:
    def _dirs(self, tmp_path) -> tuple[Path, Path, Path]:
        dirs = tmp_path / "hub", tmp_path / "download", tmp_path / "dest"
        for directory in dirs:
            directory.mkdir()
        return dirs

    def test_the_model_dir_is_the_input_models_metadata_plus_the_decoded_weights(self, tmp_path, monkeypatch) -> None:
        upload, download, dest = self._dirs(tmp_path)
        expected = _write_checkpoint(upload, SPEC, True)
        hub = _Hub(monkeypatch, upload)

        result = quant_mlx_decode.materialise_mlx_model("org/base", "miner/repo", SPEC, download, dest, "token")

        assert result == dest
        assert json.loads((dest / "config.json").read_text()) == {"model_type": "qwen2", **BASE_CONFIG}
        assert (dest / "tokenizer.json").exists() and not list(dest.glob("*.index.json"))
        decoded = _load_dir(dest)
        assert set(decoded) == set(BASE_SHAPES)
        assert torch.equal(decoded[f"{Q_PROJ}.weight"], torch.from_numpy(expected[f"{Q_PROJ}.weight"]).to(torch.bfloat16))
        assert hub.downloads[0] == {
            "repo": "miner/repo",
            "allow": ["model-00000.safetensors", "config.json"],
            "ignore": None,
            "revision": "abc123",
        }
        assert hub.downloads[1]["repo"] == "org/base" and "*.safetensors" in hub.downloads[1]["ignore"]

    def test_an_upload_in_another_format_is_invalid_and_nothing_is_decoded(self, tmp_path, monkeypatch) -> None:
        upload, download, dest = self._dirs(tmp_path)
        _write_checkpoint(upload, QuantMlxFormat.MLX_4BIT_G64.spec(), False)
        hub = _Hub(monkeypatch, upload)

        with pytest.raises(MlxSubmissionInvalid, match="structural"):
            quant_mlx_decode.materialise_mlx_model("org/base", "miner/repo", SPEC, download, dest, None)

        assert len(hub.downloads) == 1 and not list(dest.iterdir())

    def test_an_oversized_upload_is_refused_before_the_download(self, tmp_path, monkeypatch) -> None:
        upload, download, dest = self._dirs(tmp_path)
        cap = quant_mlx_decode.mlx_max_upload_bytes(_base_set())
        hub = _Hub(monkeypatch, upload, upload_files={"model.safetensors": cap + 1})

        with pytest.raises(MlxSubmissionInvalid, match="over the"):
            quant_mlx_decode.materialise_mlx_model("org/base", "miner/repo", SPEC, download, dest, None)

        assert hub.downloads == []

    def test_the_upload_cap_is_the_base_in_bf16_with_headroom(self) -> None:
        values = sum(int(np.prod(shape)) for shape in BASE_SHAPES.values())

        cap = quant_mlx_decode.mlx_max_upload_bytes(_base_set())

        assert cap == int(values * 2 * vcst.QUANT_MLX_UPLOAD_BYTES_HEADROOM) + vcst.QUANT_MLX_UPLOAD_BYTES_SLACK

    def test_a_missing_or_broken_config_is_invalid(self, tmp_path, monkeypatch) -> None:
        upload, download, dest = self._dirs(tmp_path)
        _write_checkpoint(upload, SPEC, False)
        (upload / "config.json").write_text("{not json")
        _Hub(monkeypatch, upload)

        with pytest.raises(MlxSubmissionInvalid, match="not JSON"):
            quant_mlx_decode.materialise_mlx_model("org/base", "miner/repo", SPEC, download, dest, None)

    def test_a_hub_failure_is_not_the_miners(self, tmp_path, monkeypatch) -> None:
        upload, download, dest = self._dirs(tmp_path)
        _Hub(monkeypatch, upload, upload_files={"model.safetensors": 10})
        monkeypatch.setattr(quant_mlx_decode, "fetch_tensor_set", lambda repo, token: (_ for _ in ()).throw(OSError("hub down")))

        with pytest.raises(OSError):
            quant_mlx_decode.materialise_mlx_model("org/base", "miner/repo", SPEC, download, dest, None)


class _FakeSibling:
    def __init__(self, rfilename: str, size: int | None) -> None:
        self.rfilename, self.size = rfilename, size


class TestUploadFiles:
    def _hub(self, monkeypatch, siblings: list[_FakeSibling]) -> None:
        class FakeHfApi:
            def __init__(self, token=None) -> None:
                pass

            def model_info(self, repo, files_metadata):
                assert files_metadata
                return type("Info", (), {"siblings": siblings, "sha": "abc123"})()

        monkeypatch.setattr(quant_mlx_decode, "HfApi", FakeHfApi)

    def test_only_top_level_safetensors_files_count(self, monkeypatch) -> None:
        self._hub(
            monkeypatch,
            [
                _FakeSibling("model-00001-of-00002.safetensors", 10),
                _FakeSibling("model-00002-of-00002.safetensors", 5),
                _FakeSibling("config.json", 1),
                _FakeSibling("extra/huge.safetensors", 10**12),
                _FakeSibling("weights.npz", 10**12),
            ],
        )

        assert quant_mlx_decode._upload_files("miner/repo", None) == quant_mlx_decode.UploadListing(
            {"model-00001-of-00002.safetensors": 10, "model-00002-of-00002.safetensors": 5}, "abc123"
        )

    def test_an_oversized_config_is_invalid_before_download(self, monkeypatch) -> None:
        self._hub(
            monkeypatch,
            [_FakeSibling("model.safetensors", 10), _FakeSibling("config.json", vcst.QUANT_CONFIG_MAX_BYTES + 1)],
        )

        with pytest.raises(MlxSubmissionInvalid, match="config.json"):
            quant_mlx_decode._upload_files("miner/repo", None)

    @pytest.mark.parametrize("name", ["*.safetensors", "model[0].safetensors", "a b.safetensors", "mod?l.safetensors"])
    def test_a_shard_name_that_reads_as_a_pattern_is_invalid(self, monkeypatch, name) -> None:
        self._hub(monkeypatch, [_FakeSibling(name, 10)])

        with pytest.raises(MlxSubmissionInvalid):
            quant_mlx_decode._upload_files("miner/repo", None)

    def test_no_safetensors_is_invalid(self, monkeypatch) -> None:
        self._hub(monkeypatch, [_FakeSibling("config.json", 1)])

        with pytest.raises(MlxSubmissionInvalid, match="no safetensors"):
            quant_mlx_decode._upload_files("miner/repo", None)


# ---- The evaluator's dispatch ----


@pytest.fixture
def results_file(monkeypatch, tmp_path):
    monkeypatch.setattr(quant, "CONTAINER_EVAL_RESULTS_PATH", str(tmp_path / "evaluation_results.json"))


class TestEvaluatorDispatch:
    def test_mlx_is_the_decoded_kind_and_has_a_decoder(self) -> None:
        assert vcst.QUANT_DECODED_KINDS == {QuantKind.MLX}
        assert set(vcst.QUANT_DECODED_KINDS) <= set(quant.LOCAL_DECODERS)

    def test_a_decoded_upload_gives_its_model_dir(self, monkeypatch, results_file) -> None:
        seen = []

        def decoder(original_model, repo, spec, workdir):
            seen.append((original_model, repo, spec, workdir.is_dir()))
            return str(workdir / "decoded")

        monkeypatch.setitem(quant.LOCAL_DECODERS, QuantKind.MLX, decoder)

        path = quant._decode_for_repo("org/base", "miner/repo", SPEC, None)

        assert path.endswith("/decoded") and seen == [("org/base", "miner/repo", SPEC, True)]
        assert quant.load_results() == {}

    def test_an_upload_not_in_the_format_is_a_scored_fail(self, monkeypatch, results_file) -> None:
        def decoder(original_model, repo, spec, workdir):
            raise quant.SubmissionNotDecodable("structural: 1 problems with the mlx-3bit-g64 layout: x is missing")

        monkeypatch.setitem(quant.LOCAL_DECODERS, QuantKind.MLX, decoder)

        assert quant._decode_for_repo("org/base", "miner/repo", SPEC, None) is None
        result = quant.load_results()["miner/repo"]
        assert result["eval_loss"] is None and result["quant_failure"].startswith("structural: 1 problems")

    def test_any_other_failure_is_an_evaluation_error(self, monkeypatch, results_file) -> None:
        def decoder(original_model, repo, spec, workdir):
            raise OSError("hub down")

        monkeypatch.setitem(quant.LOCAL_DECODERS, QuantKind.MLX, decoder)

        assert quant._decode_for_repo("org/base", "miner/repo", SPEC, None) is None
        assert EVALUATION_ERROR_RESULT_KEY in quant.load_results()["miner/repo"]

    def test_the_mlx_decoder_turns_an_invalid_upload_into_not_decodable(self, monkeypatch, tmp_path) -> None:
        def materialise(original_model, repo, spec, download_dir, dest, token):
            assert download_dir.is_dir() and dest.is_dir()
            raise MlxSubmissionInvalid("structural: no")

        monkeypatch.setattr(quant_mlx_decode, "materialise_mlx_model", materialise)

        with pytest.raises(quant.SubmissionNotDecodable, match="structural: no"):
            quant._decode_mlx("org/base", "miner/repo", SPEC, tmp_path)
        assert not (tmp_path / "upload").exists()

    def test_main_decodes_each_mlx_repo_and_scores_the_decoded_dir(self, monkeypatch, results_file, tmp_path) -> None:
        runs = []

        def decoder(original_model, repo, spec, workdir):
            if repo == "miner/bad":
                raise quant.SubmissionNotDecodable("structural: bad")
            (workdir / "decoded").mkdir()
            return str(workdir / "decoded")

        monkeypatch.setitem(quant.LOCAL_DECODERS, QuantKind.MLX, decoder)
        monkeypatch.setattr(quant, "_run_single", lambda args: runs.append(args))
        monkeypatch.setattr(quant, "_checked_gpu", lambda allowed: None)
        monkeypatch.setenv("DATASET", str(tmp_path / "test.jsonl"))
        monkeypatch.setenv("ORIGINAL_MODEL", "org/base")
        monkeypatch.setenv("MODELS", "miner/good,miner/bad")
        monkeypatch.setenv("QUANT_SPEC", SPEC.model_dump_json())
        monkeypatch.setenv("QUANT_FORMAT", QuantMlxFormat.MLX_3BIT_G64.value)

        quant.main()

        assert [(args.repo, args.quant_spec, args.quant_format) for args in runs] == [
            ("miner/good", SPEC, QuantMlxFormat.MLX_3BIT_G64)
        ]
        assert runs[0].model_path.endswith("/decoded") and not Path(runs[0].model_path).exists()
        assert quant.load_results()["miner/bad"]["quant_failure"] == "structural: bad"

    @pytest.mark.parametrize("quant_format", [QuantFormat.W3A16_ASYM_G128, QuantMixedFormat.MIXED_3_0])
    def test_main_decodes_nothing_for_the_kinds_vllm_loads(self, monkeypatch, results_file, tmp_path, quant_format) -> None:
        runs = []
        monkeypatch.setitem(quant.LOCAL_DECODERS, QuantKind.MLX, lambda *args: pytest.fail("decoded"))
        monkeypatch.setattr(quant, "_run_single", lambda args: runs.append(args))
        monkeypatch.setattr(quant, "_checked_gpu", lambda allowed: None)
        monkeypatch.setenv("DATASET", str(tmp_path / "test.jsonl"))
        monkeypatch.setenv("ORIGINAL_MODEL", "org/base")
        monkeypatch.setenv("MODELS", "miner/repo")
        monkeypatch.setenv("QUANT_SPEC", quant_format.spec().model_dump_json())
        monkeypatch.setenv("QUANT_FORMAT", quant_format.value)

        quant.main()

        assert [(args.repo, args.model_path) for args in runs] == [("miner/repo", None)]


class _RecordingEngine:
    """Returns a fixed logprob per token id and records what it was asked to score."""

    def __init__(self) -> None:
        self.prompts: list[list[int]] = []

    def prompt_logprobs(self, token_ids: list[int]) -> list[float | None]:
        self.prompts.append(list(token_ids))
        return [None] + [-0.001 * token for token in token_ids[1:]]


class TestScoringOfTheDecodedModel:
    """An MLX repo is scored by evaluate_repo on its decoded dir, with no spec: the path every bf16 model takes."""

    BOS = 1
    # A 'general' row: one pre-tokenised window, BOS first, no EOS, every token its own label (position 0 never scored).
    GENERAL_ROW = QuantEvalExample(input_ids=[BOS, *range(100, 2147)], labels=[BOS, *range(100, 2147)])
    INSTRUCT_ROW = QuantEvalExample(input_ids=[BOS, 5, 6, 7, 2], labels=[-100, -100, 6, 7, 2])

    def _evaluate(self, **kwargs) -> tuple[dict, _RecordingEngine, list[str]]:
        engine, loaded = _RecordingEngine(), []

        def factory(path):
            loaded.append(path)
            return engine

        result = quant.evaluate_repo(
            repo="miner/repo",
            examples=[self.GENERAL_ROW, self.INSTRUCT_ROW],
            engine_factory=factory,
            layer_check=lambda _engine: {},
            **kwargs,
        )
        return result, engine, loaded

    def test_the_general_row_is_a_2048_token_window_with_bos_and_no_eos(self) -> None:
        assert len(self.GENERAL_ROW.input_ids) == 2048 and self.GENERAL_ROW.input_ids[0] == self.BOS

    def test_the_decoded_model_is_scored_on_the_same_rows_with_the_same_loss_as_any_bf16_model(self) -> None:
        decoded, decoded_engine, decoded_loaded = self._evaluate(model_path="/tmp/decoded")
        plain, plain_engine, plain_loaded = self._evaluate()

        assert decoded_loaded == ["/tmp/decoded"] and plain_loaded == ["miner/repo"]
        # Token for token what the engine is given: nothing added (no EOS), nothing dropped (BOS stays first).
        assert decoded_engine.prompts == plain_engine.prompts == [self.GENERAL_ROW.input_ids, self.INSTRUCT_ROW.input_ids]
        assert decoded == plain
        expected = score_examples(_RecordingEngine(), [self.GENERAL_ROW, self.INSTRUCT_ROW])
        assert decoded["eval_loss"] == expected.eval_loss
        assert decoded["per_example_losses"] == expected.per_example_losses
        assert decoded["eval_set_fingerprint"] == expected.eval_set_fingerprint

    def test_position_zero_of_a_general_row_is_never_scored(self) -> None:
        result, _, _ = self._evaluate(model_path="/tmp/decoded")
        tokens = self.GENERAL_ROW.input_ids[1:]

        assert result["per_example_losses"][0] == pytest.approx(sum(0.001 * token for token in tokens) / len(tokens))


class TestPrecheckDispatch:
    async def test_an_mlx_task_is_held_to_the_mlx_check_before_any_gpu(self, monkeypatch) -> None:
        from core.models.payload_models import DockerEvaluationResults
        from core.models.payload_models import EvaluationResultText
        from tests.validator.scoring.test_quant_structural_precheck import _evaluate
        from tests.validator.scoring.test_quant_structural_precheck import _fixed_task
        from validator.scoring import tasks as scoring_tasks

        base = _base()
        sent: list[dict] = []

        async def fake_run(**kwargs):
            sent.append(kwargs)
            results = {repo: EvaluationResultText(is_finetune=True, eval_loss=1.5) for repo in kwargs["models"]}
            return DockerEvaluationResults(results=results, base_model_params_count=1)

        async def fake_failure(repo, expected, spec):
            assert expected is base and spec == SPEC
            return "structural: 1 problems with the mlx-3bit-g64 layout" if repo == "org/wrong" else None

        monkeypatch.setattr(scoring_tasks, "run_evaluation_basilica_quant", fake_run)
        monkeypatch.setattr(scoring_tasks, "expected_mlx_base_for", AsyncMock(return_value=base))
        monkeypatch.setattr(scoring_tasks, "mlx_submission_failure", fake_failure)
        for other in ("expected_tensor_set_for", "fixed_submission_failure", "mixed_submission_failure"):
            monkeypatch.setattr(scoring_tasks, other, AsyncMock(side_effect=AssertionError(other)))

        results = await _evaluate(_fixed_task(quant_spec=SPEC), ["org/right", "org/wrong"])

        assert results["org/wrong"].quant_failure == "structural: 1 problems with the mlx-3bit-g64 layout"
        assert [call["models"] for call in sent] == [["org/right"]]
        assert sent[0]["quant_spec"] == SPEC and sent[0]["quant_format"] == QuantMlxFormat.MLX_3BIT_G64

    def test_every_fixed_track_kind_has_a_precheck(self) -> None:
        from validator.scoring import tasks as scoring_tasks

        assert set(scoring_tasks._STRUCTURAL_CHECKS) == set(QuantKind) - {QuantKind.FREE}


SCORER_MODULES = ("validator.evaluation.quant_vllm", "validator.evaluation.evaluators.single_quant")


@pytest.fixture
def single_quant(monkeypatch, tmp_path):
    """single_quant imported fresh against the fake vLLM (as tests/validator/evaluation/test_quant_vllm.py does)."""
    for name, module in fake_vllm.fake_modules(lambda *args, **kwargs: {}).items():
        monkeypatch.setitem(sys.modules, name, module)
    for name in SCORER_MODULES:
        monkeypatch.delitem(sys.modules, name, raising=False)
    for name in vcst.QUANT_VLLM_ENV:
        monkeypatch.setenv(name, "1")
    module = importlib.import_module("validator.evaluation.evaluators.single_quant")
    monkeypatch.setattr(quant, "CONTAINER_EVAL_RESULTS_PATH", str(tmp_path / "evaluation_results.json"))
    monkeypatch.setattr(module, "record_base_model_params", lambda _model: None)
    monkeypatch.setattr(module, "disable_humming_stream_k", lambda: None)
    dataset = tmp_path / "test.jsonl"
    dataset.write_text(json.dumps({"input_ids": [1, 2, 3], "labels": [-100, 2, 3]}) + "\n")
    yield module, str(dataset)
    for name in SCORER_MODULES:
        sys.modules.pop(name, None)


class TestSingleRepoRun:
    def test_an_mlx_repo_is_scored_from_its_decoded_dir_with_no_config_or_kernel_check(self, single_quant, monkeypatch) -> None:
        module, dataset = single_quant
        calls = []

        def fake_evaluate_repo(**kwargs):
            calls.append(kwargs)
            return {"is_finetune": True, "eval_loss": 1.25}

        monkeypatch.setattr(module, "evaluate_repo", fake_evaluate_repo)
        monkeypatch.setattr(module, "expected_kernels_for", lambda spec: pytest.fail("no kernels are expected of a bf16 model"))
        args = quant.QuantEvaluationArgs(
            dataset=dataset,
            original_model="org/base",
            repo="miner/repo",
            quant_spec=SPEC,
            quant_format=QuantMlxFormat.MLX_3BIT_G64,
            model_path="/tmp/decoded",
        )

        module.run(args)

        assert calls[0]["quant_spec"] is None and calls[0]["model_path"] == "/tmp/decoded"
        assert [example.input_ids for example in calls[0]["examples"]] == [[1, 2, 3]]
        assert quant.load_results() == {"miner/repo": {"is_finetune": True, "eval_loss": 1.25}}

    def test_an_mlx_repo_without_its_decoded_dir_is_an_evaluation_error(self, single_quant, monkeypatch) -> None:
        module, dataset = single_quant
        monkeypatch.setattr(module, "evaluate_repo", lambda **kwargs: pytest.fail("scored the packed upload"))
        args = quant.QuantEvaluationArgs(dataset=dataset, original_model="org/base", repo="miner/repo", quant_spec=SPEC)

        module.run(args)

        assert EVALUATION_ERROR_RESULT_KEY in quant.load_results()["miner/repo"]

    def test_a_format_that_does_not_match_the_spec_is_an_evaluation_error(self, single_quant, monkeypatch) -> None:
        module, dataset = single_quant
        monkeypatch.setattr(module, "evaluate_repo", lambda **kwargs: pytest.fail("scored"))
        args = quant.QuantEvaluationArgs(
            dataset=dataset,
            original_model="org/base",
            repo="miner/repo",
            quant_spec=SPEC,
            quant_format=QuantMlxFormat.MLX_4BIT_G64,
            model_path="/tmp/decoded",
        )

        module.run(args)

        assert EVALUATION_ERROR_RESULT_KEY in quant.load_results()["miner/repo"]


# ---- mlx_lm's own Qwen3.5 layout ----

CONV = "model.layers.0.linear_attn.conv1d.weight"
GATED_NORM = "model.layers.0.linear_attn.norm.weight"
Q_NORM = "model.layers.3.self_attn.q_norm.weight"
K_NORM = "model.layers.3.self_attn.k_norm.weight"
POST_NORM = "model.layers.0.post_attention_layernorm.weight"
QWEN35_EXTRA = {CONV: [2 * HIDDEN, 1, 4], GATED_NORM: [64], Q_NORM: [64], K_NORM: [64], POST_NORM: [HIDDEN]}
QWEN35_SHAPES = {**BASE_SHAPES, **QWEN35_EXTRA}
QWEN35_CONFIG = {**BASE_CONFIG, "model_type": "qwen3_5_text"}
SHIFTED_NORMS = ["model.layers.0.input_layernorm.weight", "model.norm.weight", Q_NORM, K_NORM, POST_NORM]


def _qwen35_base(spec: QuantMlxSpec = SPEC) -> MlxBase:
    return expected_mlx_base(_base_set(QWEN35_SHAPES), QWEN35_CONFIG, spec)


def _qwen35_upload(prefixed: bool, conv_kernel_last: bool) -> dict[str, TensorSpec]:
    tensors = _honest()
    tensors.update({name: TensorSpec(dtype="BF16", shape=shape) for name, shape in QWEN35_EXTRA.items()})
    tensors[CONV] = TensorSpec(dtype="BF16", shape=[2 * HIDDEN, 4, 1] if conv_kernel_last else [2 * HIDDEN, 1, 4])
    return {(f"language_model.{name}" if prefixed else name): tensor for name, tensor in tensors.items()}


class TestMlxLmQwen35Layout:
    def test_only_a_qwen35_base_takes_mlx_lms_layout(self) -> None:
        assert _qwen35_base().mlx_lm_layout
        assert not expected_mlx_base(_base_set(QWEN35_SHAPES), BASE_CONFIG, SPEC).mlx_lm_layout

    @pytest.mark.parametrize("prefixed", [False, True])
    @pytest.mark.parametrize("conv_kernel_last", [False, True])
    def test_both_layouts_pass_under_either_naming(self, prefixed, conv_kernel_last) -> None:
        upload = TensorSet(tensors=_qwen35_upload(prefixed, conv_kernel_last))

        assert check_mlx_submission(upload, _qwen35_base(), SPEC) is None
        actual, layout = stored_layout(upload, _qwen35_base())
        assert actual.tensors[CONV].shape == [2 * HIDDEN, 1, 4]
        assert layout.transposed == ([CONV] if conv_kernel_last else [])
        # mlx_lm's rule: a [C, K, 1] conv1d means its norms are stored + 1.0; the gated linear-attention norm never is.
        assert sorted(layout.shifted) == (sorted(SHIFTED_NORMS) if conv_kernel_last else [])
        assert mlx_quantised_layers(actual, _qwen35_base()) == [Q_PROJ, DOWN_PROJ]

    def test_another_base_does_not_take_the_prefix(self) -> None:
        base = expected_mlx_base(_base_set(QWEN35_SHAPES), BASE_CONFIG, SPEC)

        assert "q_proj is missing" in check_mlx_submission(TensorSet(tensors=_qwen35_upload(True, False)), base, SPEC)

    def test_a_name_stored_with_and_without_the_prefix_fails(self) -> None:
        tensors = _qwen35_upload(True, True)
        tensors["model.norm.weight"] = TensorSpec(dtype="BF16", shape=[HIDDEN])

        assert "both with and without" in check_mlx_submission(TensorSet(tensors=tensors), _qwen35_base(), SPEC)

    def test_a_doubled_prefix_is_an_extra_tensor(self) -> None:
        tensors = _qwen35_upload(True, True)
        tensors["language_model.language_model.model.norm.weight"] = tensors.pop("language_model.model.norm.weight")

        assert "model.norm.weight is missing" in check_mlx_submission(TensorSet(tensors=tensors), _qwen35_base(), SPEC)

    def test_a_conv_in_neither_layout_fails(self) -> None:
        tensors = _qwen35_upload(True, False)
        tensors["language_model." + CONV] = TensorSpec(dtype="BF16", shape=[2 * HIDDEN, 4])

        assert CONV in check_mlx_submission(TensorSet(tensors=tensors), _qwen35_base(), SPEC)

    def test_a_qwen35_base_with_mtp_tensors_is_not_held_to_mlx_lms_layout(self) -> None:
        with pytest.raises(ValueError, match="mtp"):
            expected_mlx_base(_base_set({**QWEN35_SHAPES, "mtp.fc.weight": [HIDDEN, 2 * HIDDEN]}), QWEN35_CONFIG, SPEC)

    def test_mixed_conv_layouts_fail(self) -> None:
        shapes = {**QWEN35_SHAPES, CONV.replace("layers.0", "layers.1"): [2 * HIDDEN, 1, 4]}
        base = expected_mlx_base(_base_set(shapes), QWEN35_CONFIG, SPEC)
        tensors = _qwen35_upload(True, True)
        tensors["language_model." + CONV.replace("layers.0", "layers.1")] = TensorSpec(dtype="BF16", shape=[2 * HIDDEN, 1, 4])

        assert "mix the" in check_mlx_submission(TensorSet(tensors=tensors), base, SPEC)

    @pytest.mark.parametrize("conv_kernel_last", [False, True])
    @pytest.mark.parametrize("norm_dtype", [torch.bfloat16, torch.float16])
    def test_the_decode_undoes_mlx_lms_layout(self, tmp_path, conv_kernel_last, norm_dtype) -> None:
        upload, dest = tmp_path / "upload", tmp_path / "decoded"
        upload.mkdir()
        dest.mkdir()
        expected = _write_checkpoint(upload, SPEC, False)
        stored = {f"language_model.{name}": tensor for name, tensor in _load_dir(upload).items()}
        for path in upload.glob("*.safetensors"):
            path.unlink()
        conv = torch.from_numpy(_weight([2 * HIDDEN, 1, 4], seed=7)).to(torch.bfloat16)
        stored["language_model." + CONV] = conv.transpose(1, 2).contiguous() if conv_kernel_last else conv
        originals = {
            name: torch.from_numpy(_weight(shape, seed=9 + index)) for index, (name, shape) in enumerate(QWEN35_EXTRA.items())
        }
        originals.update({name: torch.from_numpy(expected[name]) for name in SHIFTED_NORMS if name in expected})
        for name, original in originals.items():
            if name == CONV:
                continue
            shift = 1.0 if conv_kernel_last and name in SHIFTED_NORMS else 0.0
            stored["language_model." + name] = (original + shift).to(norm_dtype)
        safetensors_torch.save_file(stored, str(upload / "model.safetensors"), metadata={"format": "mlx"})
        files = local_tensor_files(upload)

        assert mlx_layout_failure(local_tensor_set(files), _config(), _qwen35_base(), SPEC) is None
        decode_mlx_checkpoint(files, dest, _qwen35_base(), SPEC)
        decoded = _load_dir(dest)

        assert {name: list(tensor.shape) for name, tensor in decoded.items()} == QWEN35_SHAPES
        assert torch.equal(decoded[CONV], conv)
        for name, original in originals.items():
            if name == CONV:
                continue
            shift = 1.0 if conv_kernel_last and name in SHIFTED_NORMS else 0.0
            want = ((original + shift).to(norm_dtype).float() - shift).to(torch.bfloat16)
            assert torch.equal(decoded[name], want), name
        assert torch.equal(decoded[f"{Q_PROJ}.weight"], torch.from_numpy(expected[f"{Q_PROJ}.weight"]).to(torch.bfloat16))

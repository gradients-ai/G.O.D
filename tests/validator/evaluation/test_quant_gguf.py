"""GGUF compression tasks: the header reader, llama.cpp's tensor type rule, the layout check, the llama.cpp engine and the
evaluator's dispatch by kind."""

import importlib
import io
import json
import math
import re
import signal
import struct
import subprocess
import sys
import time
import types
from pathlib import Path
from unittest.mock import AsyncMock

import numpy as np
import pytest

import validator.evaluation.constants as vcst
from core.models.quant_models import QUANT_GGUF_FILE_TYPE_BITS
from core.models.quant_models import QuantFormat
from core.models.quant_models import QuantGgufFormat
from core.models.quant_models import QuantGgufSpec
from core.models.quant_models import QuantKind
from core.models.quant_models import QuantMixedFormat
from tests.validator.evaluation import fake_vllm
from tests.validator.evaluation.gguf_files import as_gguf_tensors
from tests.validator.evaluation.gguf_files import converted_metadata
from tests.validator.evaluation.gguf_files import converted_tensors
from tests.validator.evaluation.gguf_files import decoder_tensors
from tests.validator.evaluation.gguf_files import gguf_file_bytes
from tests.validator.evaluation.gguf_files import gguf_header_bytes
from tests.validator.evaluation.gguf_files import qwen35_tensors
from tests.validator.evaluation.gguf_files import typed_tensors
from validator.evaluation import quant_gguf
from validator.evaluation import quant_llamacpp
from validator.evaluation.errors import EVALUATION_ERROR_RESULT_KEY
from validator.evaluation.errors import is_infra_error
from validator.evaluation.evaluators import quant
from validator.evaluation.quant_gguf import GGUF_DEFAULT_TENSOR_TYPES
from validator.evaluation.quant_gguf import GGUF_FILE_TYPE_IDS
from validator.evaluation.quant_gguf import GgufFormatError
from validator.evaluation.quant_gguf import GgufModelShape
from validator.evaluation.quant_gguf import GgufUpload
from validator.evaluation.quant_gguf import expected_gguf_base
from validator.evaluation.quant_gguf import expected_tensor_types
from validator.evaluation.quant_gguf import gguf_layout_failure
from validator.evaluation.quant_gguf import parse_gguf_header
from validator.evaluation.quant_llamacpp import GgufSubmissionInvalid
from validator.evaluation.quant_llamacpp import LlamaCppGpuFault
from validator.evaluation.quant_llamacpp import LlamaCppUnavailable
from validator.evaluation.quant_llamacpp import logprobs_of_next_tokens
from validator.evaluation.quant_loss import QuantEvalExample
from validator.evaluation.quant_loss import QuantScoringError
from validator.evaluation.quant_loss import score_examples
from validator.evaluation.quant_structure import StructuralCheckUnavailable
from validator.evaluation.quant_structure import StructuralMismatch


ALL_SPECS = [quant_format.spec() for quant_format in QuantGgufFormat]
SPEC = QuantGgufFormat.GGUF_Q4_K_M.spec()
SNAPSHOTS = Path(__file__).parent / "gguf_snapshots"
# A small decoder whose every row length is a whole number of 256-value blocks, so every file type applies as is.
N_LAYER, N_EMBD, N_FF, N_VOCAB, N_HEAD, N_HEAD_KV = 8, 256, 512, 512, 4, 2
ARCH = "llama"
MODEL = GgufModelShape(architecture=ARCH, n_layer=N_LAYER, n_head=N_HEAD, n_head_kv=N_HEAD_KV)
BASE_CONFIG = {
    "architectures": ["LlamaForCausalLM"],
    "num_hidden_layers": N_LAYER,
    "hidden_size": N_EMBD,
    "intermediate_size": N_FF,
    "num_attention_heads": N_HEAD,
    "num_key_value_heads": N_HEAD_KV,
    "vocab_size": N_VOCAB,
}
BASE_BF16_BYTES = 2 * sum(np.prod(shape) for _, shape in decoder_tensors(N_LAYER, N_EMBD, N_FF, N_VOCAB))
BASE = expected_gguf_base(BASE_CONFIG, int(BASE_BF16_BYTES))


def _metadata(spec: QuantGgufSpec = SPEC, **overrides) -> dict:
    metadata = {
        "general.architecture": ARCH,
        "general.name": "a model",
        "general.file_type": GGUF_FILE_TYPE_IDS[spec.file_type],
        f"{ARCH}.block_count": N_LAYER,
        f"{ARCH}.embedding_length": N_EMBD,
        f"{ARCH}.feed_forward_length": N_FF,
        f"{ARCH}.attention.head_count": N_HEAD,
        f"{ARCH}.attention.head_count_kv": N_HEAD_KV,
        f"{ARCH}.rope.freq_base": 10000.0,
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.tokens": [f"t{i}" for i in range(N_VOCAB)],
        "tokenizer.ggml.token_type": [1] * N_VOCAB,
        "tokenizer.ggml.add_bos_token": True,
    }
    metadata.update(overrides)
    return {key: value for key, value in metadata.items() if value is not None}


def _honest_tensors(spec: QuantGgufSpec = SPEC, tied: bool = False) -> list[tuple[str, list[int], str]]:
    return typed_tensors(spec.file_type, decoder_tensors(N_LAYER, N_EMBD, N_FF, N_VOCAB, tied), MODEL)


def _parse(data: bytes, **kwargs):
    return parse_gguf_header(io.BytesIO(data).read, **kwargs)


def _failure(metadata: dict, tensors: list, spec: QuantGgufSpec = SPEC, trailing: int = 0, base=BASE) -> str | None:
    data = gguf_file_bytes(metadata, tensors, trailing)
    return gguf_layout_failure(_parse(data), len(data), base, spec)


def _retyped(tensors: list, name: str, tensor_type: str | int) -> list:
    return [(n, shape, tensor_type if n == name else t) for n, shape, t in tensors]


# ---- The header reader ----


class TestHeader:
    def test_metadata_tensors_and_the_data_start_are_read(self) -> None:
        tensors = [("token_embd.weight", [256, 512], "Q4_K"), ("output_norm.weight", [256], "F32")]
        data, data_bytes = gguf_header_bytes(_metadata(), tensors)

        header = _parse(data)

        assert header.version == 3 and header.data_start == len(data)
        assert header.metadata["general.architecture"] == ARCH
        assert header.metadata[f"{ARCH}.block_count"] == N_LAYER
        assert header.metadata["tokenizer.ggml.add_bos_token"] is True
        assert header.metadata[f"{ARCH}.rope.freq_base"] == pytest.approx(10000.0)
        assert [(t.name, t.shape, t.type_id, t.offset) for t in header.tensors] == [
            ("token_embd.weight", [256, 512], 12, 0),
            ("output_norm.weight", [256], 0, 256 * 512 // 256 * 144),
        ]
        assert data_bytes == 256 * 512 // 256 * 144 + 256 * 4

    def test_arrays_are_skipped_and_only_their_lengths_kept(self) -> None:
        header = _parse(gguf_header_bytes(_metadata(), [])[0])

        assert header.array_lengths == {"tokenizer.ggml.tokens": N_VOCAB, "tokenizer.ggml.token_type": N_VOCAB}
        assert "tokenizer.ggml.tokens" not in header.metadata

    def test_a_custom_alignment_moves_the_data_start(self) -> None:
        data, _ = gguf_header_bytes({"general.alignment": 64, "general.name": "x"}, [], alignment=64)

        assert _parse(data).data_start == len(data) and len(data) % 64 == 0

    @pytest.mark.parametrize("alignment", [0, 12])
    def test_a_bad_alignment_is_refused(self, alignment) -> None:
        with pytest.raises(GgufFormatError, match="general.alignment"):
            _parse(gguf_header_bytes({"general.alignment": alignment}, [])[0])

    def test_trailing_ones_do_not_count_as_dimensions(self) -> None:
        header = _parse(gguf_header_bytes({}, [("a.weight", [256, 1, 1], "F32"), ("b.weight", [256, 4, 1], "F32")])[0])

        assert [tensor.n_dims for tensor in header.tensors] == [1, 2]

    def test_not_gguf_is_refused(self) -> None:
        with pytest.raises(GgufFormatError, match="bad magic"):
            _parse(b"PK\x03\x04" + b"\x00" * 64)

    @pytest.mark.parametrize("version", [1, 2, 4])
    def test_another_version_is_refused(self, version) -> None:
        with pytest.raises(GgufFormatError, match=f"version {version}"):
            _parse(gguf_header_bytes({}, [], version=version)[0])

    def test_a_big_endian_file_reads_as_another_version(self) -> None:
        with pytest.raises(GgufFormatError, match="version"):
            _parse(b"GGUF" + struct.pack(">IQQ", 3, 0, 0))

    def test_a_truncated_header_is_refused(self) -> None:
        data = gguf_header_bytes(_metadata(), _honest_tensors())[0]

        with pytest.raises(GgufFormatError, match="ends inside the header"):
            _parse(data[: len(data) // 2])

    def test_a_header_over_the_cap_is_refused_without_reading_past_it(self) -> None:
        data = gguf_header_bytes(_metadata(), _honest_tensors())[0]
        read = []

        def reader(n: int) -> bytes:
            read.append(n)
            return b"\x00" * n

        with pytest.raises(GgufFormatError, match="byte cap"):
            _parse(data, max_bytes=1000)
        with pytest.raises(GgufFormatError):
            parse_gguf_header(reader, max_bytes=3)
        assert read == []

    def test_a_key_or_tensor_stored_twice_is_refused(self) -> None:
        body = b"GGUF" + struct.pack("<IQQ", 3, 0, 2)
        entry = struct.pack("<Q", 1) + b"k" + struct.pack("<II", 4, 7)
        with pytest.raises(GgufFormatError, match="stored twice"):
            _parse(body + entry + entry)
        with pytest.raises(GgufFormatError, match="stored twice"):
            _parse(gguf_header_bytes({}, [("a.weight", [256], "F32"), ("a.weight", [256], "F32")])[0])

    def test_counts_strings_and_shapes_over_the_caps_are_refused(self, monkeypatch) -> None:
        with pytest.raises(GgufFormatError, match="over the caps"):
            _parse(b"GGUF" + struct.pack("<IQQ", 3, vcst.QUANT_GGUF_MAX_TENSORS + 1, 0))
        with pytest.raises(GgufFormatError, match="over the caps"):
            _parse(b"GGUF" + struct.pack("<IQQ", 3, 0, vcst.QUANT_GGUF_MAX_METADATA_KEYS + 1))
        with pytest.raises(GgufFormatError, match="string of"):
            _parse(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", vcst.QUANT_GGUF_MAX_STRING_BYTES + 1))
        with pytest.raises(GgufFormatError, match="dimensions"):
            _parse(gguf_header_bytes({}, [("a.weight", [2, 2, 2, 2, 2], "F32")])[0])
        with pytest.raises(GgufFormatError, match="has shape"):
            _parse(gguf_header_bytes({}, [("a.weight", [0, 4], 0)])[0])

    def test_an_unknown_value_type_is_refused(self) -> None:
        body = b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", 1) + b"k"
        with pytest.raises(GgufFormatError, match="unsupported value type 99"):
            _parse(body + struct.pack("<I", 99))
        with pytest.raises(GgufFormatError, match="array of unsupported type"):
            _parse(body + struct.pack("<IIQ", 9, 9, 1))


# ---- llama.cpp's tensor type rule ----


def _snapshot(name: str) -> tuple[dict[str, int], dict[str, tuple[str, dict[str, str]]]]:
    """A llama.cpp tests/snapshots file: the model line and, per file type, the default type and the tensors that differ."""
    lines = (SNAPSHOTS / f"{name}.schema").read_text().splitlines()
    model = {key: int(value) for key, value in (pair.split("=") for pair in lines[1].lstrip("# ").split(", "))}
    sections: dict[str, tuple[str, dict[str, str]]] = {}
    current = ""
    for line in lines[2:]:
        if not line.strip():
            continue
        header = re.fullmatch(r"\[(\w+)\] (\w+)", line)
        if header:
            current = header.group(1)
            sections[current] = (header.group(2).upper(), {})
        else:
            tensor, tensor_type = line.split()
            sections[current][1][tensor] = tensor_type.upper()
    return model, sections


SNAPSHOT_MODELS = [
    ("qwen3-0.6b", "qwen3", False),
    ("gemma-3-4b-it", "gemma3", True),
    ("meta-llama-3.1-70b-instruct", "llama", False),
    ("qwen3.6-27b", "qwen35", False),
]
# The Gated DeltaNet sizes of Qwen3.6-27B, which the snapshot's model line leaves out (its config.json and the header of
# ggml-org/Qwen3.6-27B-GGUF): 48 value heads and 16 key heads of 128, 256-wide attention heads, a full-attention layer every
# fourth. The snapshot was made from that repo's file before the converter joined qkv with gate and beta with alpha.
QWEN36_27B_LINEAR_ATTENTION = {
    "head_dim": 256,
    "linear_key_head_dim": 128,
    "linear_num_key_heads": 16,
    "linear_value_head_dim": 128,
    "linear_num_value_heads": 48,
    "linear_conv_kernel_dim": 4,
}


def _snapshot_tensors(model: dict[str, int], architecture: str, tied: bool) -> list[tuple[str, list[int]]]:
    if architecture != "qwen35":
        return decoder_tensors(model["n_layer"], model["n_embd"], model["n_ff"], model["n_vocab"], tied)
    config = {
        "hidden_size": model["n_embd"],
        "intermediate_size": model["n_ff"],
        "vocab_size": model["n_vocab"],
        "num_attention_heads": model["n_head"],
        "num_key_value_heads": model["n_head_kv"],
        "tie_word_embeddings": tied,
        "layer_types": ["full_attention" if (layer + 1) % 4 == 0 else "linear_attention" for layer in range(model["n_layer"])],
        **QWEN36_27B_LINEAR_ATTENTION,
    }
    return qwen35_tensors(config, merged=False)


QWEN35_LINEAR_KEYS = (
    "linear_conv_kernel_dim",
    "linear_key_head_dim",
    "linear_num_key_heads",
    "linear_value_head_dim",
    "linear_num_value_heads",
)


class TestTypeRule:
    @pytest.mark.parametrize("name,architecture,tied", SNAPSHOT_MODELS)
    @pytest.mark.parametrize("file_type", list(QUANT_GGUF_FILE_TYPE_BITS))
    def test_it_agrees_with_llama_cpps_own_snapshots(self, name, architecture, tied, file_type) -> None:
        # llama.cpp's tests/test-quant-type-selection.cpp runs its rule without an importance matrix against these files.
        model, sections = _snapshot(name)
        tensors = as_gguf_tensors(_snapshot_tensors(model, architecture, tied))
        shape = GgufModelShape(
            architecture=architecture, n_layer=model["n_layer"], n_head=model["n_head"], n_head_kv=model["n_head_kv"]
        )
        default, differing = sections[file_type]

        types = expected_tensor_types(file_type, tensors, shape, has_imatrix=False)

        assert default == GGUF_DEFAULT_TENSOR_TYPES[file_type].upper()
        assert {
            tensor: tensor_type.upper() for tensor, tensor_type in types.items() if tensor_type.upper() != default
        } == differing

    def test_every_file_type_has_an_id_a_default_type_and_a_width(self) -> None:
        assert set(GGUF_FILE_TYPE_IDS) == set(GGUF_DEFAULT_TENSOR_TYPES) == set(QUANT_GGUF_FILE_TYPE_BITS)
        assert {spec.file_type for spec in ALL_SPECS} == set(QUANT_GGUF_FILE_TYPE_BITS)

    def test_only_weights_of_two_or_more_dimensions_are_typed(self) -> None:
        types = expected_tensor_types("Q4_K_M", as_gguf_tensors(decoder_tensors(N_LAYER, N_EMBD, N_FF, N_VOCAB)), MODEL)

        assert "output_norm.weight" not in types and "blk.0.attn_norm.weight" not in types
        assert len(types) == 2 + 7 * N_LAYER

    def test_tensors_llama_quantize_never_touches_are_left_out(self) -> None:
        tensors = as_gguf_tensors(
            [
                ("blk.0.attn_q.weight", [256, 256]),
                ("blk.0.attn_q.bias", [256, 256]),
                ("blk.0.layer_output_norm.weight", [256, 256]),
                ("position_embd.weight", [256, 512]),
                ("blk.0.ffn_gate_inp.weight", [256, 8]),
                ("v.position_embd.weight", [256, 512]),
            ]
        )

        assert list(expected_tensor_types("Q4_K_M", tensors, MODEL)) == ["blk.0.attn_q.weight"]

    def test_layers_count_in_numeric_order_whatever_the_file_order(self) -> None:
        # Q4_K_M gives more bits to the first and last eighth of the layers and every third one between: with 28 layers,
        # 0-2, 5, 8, ... 23 and 24-27. Sorted as text (blk.10 before blk.2) the picks would differ.
        tensors = decoder_tensors(28, 256, 512, 512)
        shape = GgufModelShape(architecture=ARCH, n_layer=28, n_head=4, n_head_kv=4)

        forwards = expected_tensor_types("Q4_K_M", as_gguf_tensors(tensors), shape)
        backwards = expected_tensor_types("Q4_K_M", as_gguf_tensors(tensors[::-1]), shape)

        more_bits = sorted(int(name.split(".")[1]) for name, t in forwards.items() if "ffn_down" in name and t == "Q6_K")
        assert more_bits == [0, 1, 2, 5, 8, 11, 14, 17, 20, 23, 24, 25, 26, 27]
        assert forwards == backwards

    def test_an_importance_matrix_changes_only_iq3_xxs_and_iq4_xs(self) -> None:
        tensors = as_gguf_tensors(decoder_tensors(N_LAYER, N_EMBD, N_FF, N_VOCAB))
        changed = {
            file_type
            for file_type in QUANT_GGUF_FILE_TYPE_BITS
            if expected_tensor_types(file_type, tensors, MODEL, True) != expected_tensor_types(file_type, tensors, MODEL, False)
        }

        assert changed == {"IQ3_XXS", "IQ4_XS"}

    def test_a_task_is_held_to_the_layout_with_an_importance_matrix(self) -> None:
        tensors = as_gguf_tensors(decoder_tensors(N_LAYER, N_EMBD, N_FF, N_VOCAB))

        with_matrix = expected_tensor_types("IQ3_XXS", tensors, MODEL)

        # n_gqa is 2 here: with a matrix attn_v stays IQ3_XXS and ffn_down keeps the default; without, both take more bits.
        assert with_matrix["blk.0.attn_v.weight"] == "IQ3_XXS" and with_matrix["blk.0.ffn_down.weight"] == "IQ3_XXS"
        without = expected_tensor_types("IQ3_XXS", tensors, MODEL, has_imatrix=False)
        assert without["blk.0.attn_v.weight"] == "IQ3_S" and without["blk.0.ffn_down.weight"] == "Q4_K"

    def test_grouped_query_attention_of_four_or_more_bumps_attn_v(self) -> None:
        tensors = as_gguf_tensors(decoder_tensors(N_LAYER, N_EMBD, N_FF, N_VOCAB))
        gqa4 = GgufModelShape(architecture=ARCH, n_layer=N_LAYER, n_head=8, n_head_kv=2)

        assert expected_tensor_types("Q2_K", tensors, MODEL)["blk.3.attn_v.weight"] == "Q3_K"
        assert expected_tensor_types("Q2_K", tensors, gqa4)["blk.3.attn_v.weight"] == "Q4_K"
        assert expected_tensor_types("IQ2_XS", tensors, gqa4)["blk.3.attn_v.weight"] == "Q4_K"

    def test_a_tied_model_types_its_embedding_as_the_output(self) -> None:
        tied = expected_tensor_types("Q4_K_M", as_gguf_tensors(decoder_tensors(N_LAYER, N_EMBD, N_FF, N_VOCAB, tied=True)), MODEL)
        untied = expected_tensor_types("Q4_K_M", as_gguf_tensors(decoder_tensors(N_LAYER, N_EMBD, N_FF, N_VOCAB)), MODEL)

        assert tied["token_embd.weight"] == "Q6_K"
        assert untied["token_embd.weight"] == "Q4_K" and untied["output.weight"] == "Q6_K"

    @pytest.mark.parametrize(
        "file_type,row_length,expected",
        [
            ("Q4_K_M", 896, "Q5_0"),  # not a multiple of 256, a multiple of 32
            ("Q2_K", 896, "Q4_0"),
            ("IQ3_XS", 896, "IQ4_NL"),
            ("IQ4_XS", 896, "IQ4_NL"),
            ("Q4_K_M", 900, "F16"),  # not a multiple of 32 either
        ],
    )
    def test_a_row_length_that_is_not_whole_blocks_falls_back(self, file_type, row_length, expected) -> None:
        tensors = as_gguf_tensors([("blk.0.attn_q.weight", [row_length, 512])])

        assert expected_tensor_types(file_type, tensors, MODEL) == {"blk.0.attn_q.weight": expected}

    def test_an_output_whose_row_is_not_whole_blocks_is_q8_0(self) -> None:
        tensors = as_gguf_tensors([("token_embd.weight", [896, 512]), ("output.weight", [896, 512])])

        types = expected_tensor_types("Q4_K_M", tensors, MODEL)

        assert types == {"output.weight": "Q8_0", "token_embd.weight": "Q5_0"}


# ---- The layout check ----


class TestLayoutCheck:
    @pytest.mark.parametrize("spec", ALL_SPECS, ids=lambda spec: spec.name)
    @pytest.mark.parametrize("tied", [False, True])
    def test_what_llama_quantize_writes_passes(self, spec, tied) -> None:
        assert _failure(_metadata(spec), _honest_tensors(spec, tied), spec) is None

    def test_float_tensors_may_be_f32_f16_or_bf16(self) -> None:
        tensors = _retyped(_retyped(_honest_tensors(), "output_norm.weight", "F16"), "blk.0.attn_norm.weight", "BF16")

        assert _failure(_metadata(), tensors) is None

    def test_a_tensor_with_more_bits_than_the_file_type_gives_it_fails(self) -> None:
        failure = _failure(_metadata(), _retyped(_honest_tensors(), "blk.3.attn_q.weight", "Q6_K"))

        assert failure == (
            "structural: 1 tensors are not the gguf-Q4_K_M layout: blk.3.attn_q.weight is Q6_K, Q4_K_M stores it Q4_K"
        )

    def test_a_tensor_with_fewer_bits_fails_too(self) -> None:
        assert "blk.0.attn_v.weight is Q4_K, Q4_K_M stores it Q6_K" in _failure(
            _metadata(), _retyped(_honest_tensors(), "blk.0.attn_v.weight", "Q4_K")
        )

    def test_a_file_of_another_file_type_fails_on_its_tensors_even_if_it_claims_the_tasks(self) -> None:
        other = QuantGgufFormat.GGUF_Q3_K_M.spec()

        failure = _failure(_metadata(SPEC), _honest_tensors(other))

        assert failure.startswith("structural: ") and "tensors are not the gguf-Q4_K_M layout" in failure
        assert len(failure) <= quant_gguf.STRUCTURAL_FAILURE_MAX_CHARS

    def test_a_weight_left_float_fails(self) -> None:
        assert "blk.1.ffn_up.weight is F16, Q4_K_M stores it Q4_K" in _failure(
            _metadata(), _retyped(_honest_tensors(), "blk.1.ffn_up.weight", "F16")
        )

    def test_a_quantised_norm_fails(self) -> None:
        tensors = _retyped(_honest_tensors(), "output_norm.weight", "Q4_K")

        assert "output_norm.weight is Q4_K, llama-quantize leaves it float" in _failure(_metadata(), tensors)

    def test_a_tensor_type_no_upload_may_hold_fails(self) -> None:
        assert "blk.0.attn_q.weight is type 39" in _failure(_metadata(), _retyped(_honest_tensors(), "blk.0.attn_q.weight", 39))

    def test_the_stated_file_type_must_be_the_tasks(self) -> None:
        failure = _failure(_metadata(QuantGgufFormat.GGUF_Q3_K_M.spec()), _honest_tensors())

        assert failure == "structural: general.file_type is 12, Q4_K_M is 15"

    @pytest.mark.parametrize(
        "key,value",
        [
            (f"{ARCH}.block_count", N_LAYER + 1),
            (f"{ARCH}.embedding_length", N_EMBD * 2),
            (f"{ARCH}.feed_forward_length", N_FF * 2),
            (f"{ARCH}.attention.head_count", N_HEAD * 2),
            (f"{ARCH}.attention.head_count_kv", N_HEAD),
            (f"{ARCH}.block_count", None),
        ],
    )
    def test_the_models_sizes_must_be_the_input_models(self, key, value) -> None:
        failure = _failure(_metadata(**{key: value}), _honest_tensors())

        assert failure.startswith(f"structural: metadata {{'{key}': {value}}} differs from the input model's")

    def test_a_base_without_an_intermediate_size_is_not_held_to_one(self) -> None:
        config = {key: value for key, value in BASE_CONFIG.items() if key != "intermediate_size"}
        base = expected_gguf_base(config, int(BASE_BF16_BYTES))

        assert _failure(_metadata(**{f"{ARCH}.feed_forward_length": 7}), _honest_tensors(), base=base) is None

    def test_the_token_embedding_must_have_the_input_models_shape(self) -> None:
        tensors = [(n, [N_EMBD, N_VOCAB * 2] if n == "token_embd.weight" else s, t) for n, s, t in _honest_tensors()]

        assert _failure(_metadata(), tensors) == ("structural: token_embd.weight is [256, 1024], the input model's is [256, 512]")
        without = [tensor for tensor in _honest_tensors() if tensor[0] != "token_embd.weight"]
        assert "token_embd.weight is missing" in _failure(_metadata(), without)

    def test_the_token_list_must_be_the_input_models_vocabulary(self) -> None:
        failure = _failure(_metadata(**{"tokenizer.ggml.tokens": ["a", "b"]}), _honest_tensors())

        assert failure == "structural: tokenizer.ggml.tokens holds 2 tokens, the input model's vocabulary is 512"

    def test_a_token_listed_twice_fails_the_parse_as_llama_cpp_would_abort_on_it(self) -> None:
        tokens = [f"t{i}" for i in range(N_VOCAB)]
        tokens[300] = "t7"
        data = gguf_file_bytes(_metadata(**{"tokenizer.ggml.tokens": tokens}), _honest_tensors())

        with pytest.raises(GgufFormatError, match=r"tokenizer.ggml.tokens holds the token 't7' twice \(at 7 and 300\)"):
            _parse(data)

    def test_an_empty_token_is_keyed_as_llama_cpp_keys_it(self) -> None:
        tokens = [f"t{i}" for i in range(N_VOCAB)]
        tokens[3], tokens[4] = "", ""
        assert _failure(_metadata(**{"tokenizer.ggml.tokens": tokens}), _honest_tensors()) is None

        tokens[9] = "[EMPTY_3]"
        with pytest.raises(GgufFormatError, match="EMPTY_3"):
            _parse(gguf_file_bytes(_metadata(**{"tokenizer.ggml.tokens": tokens}), _honest_tensors()))

    def test_another_string_array_may_repeat_values(self) -> None:
        header = _parse(gguf_header_bytes(_metadata(**{"tokenizer.ggml.merges": ["a b", "a b"]}), [])[0])

        assert header.array_lengths["tokenizer.ggml.merges"] == 2

    @pytest.mark.parametrize("tokenizer_model", sorted(quant_gguf.GGUF_TOKENIZER_MODELS))
    def test_the_tokenizer_models_a_conversion_writes_pass(self, tokenizer_model) -> None:
        assert _failure(_metadata(**{"tokenizer.ggml.model": tokenizer_model}), _honest_tensors()) is None

    @pytest.mark.parametrize("tokenizer_model", ["rwkv", "none", "no_vocab", "bert", "t5", "LLAMA", 3])
    def test_any_other_tokenizer_model_fails(self, tokenizer_model) -> None:
        failure = _failure(_metadata(**{"tokenizer.ggml.model": tokenizer_model}), _honest_tensors())

        assert failure.startswith(f"structural: tokenizer.ggml.model is {str(tokenizer_model)!r}, a conversion")

    def test_no_tokenizer_model_fails(self) -> None:
        failure = _failure(_metadata(**{"tokenizer.ggml.model": None}), _honest_tensors())

        assert failure.startswith("structural: tokenizer.ggml.model is 'None'")

    def test_no_architecture_fails(self) -> None:
        assert _failure(_metadata(**{"general.architecture": None}), _honest_tensors()) == "structural: no general.architecture"

    def test_no_supported_architecture_is_one_llama_quantize_treats_specially(self) -> None:
        assert not set(quant_gguf.GGUF_ARCHITECTURES.values()) & quant_gguf.SPECIAL_ARCHITECTURES

    @pytest.mark.parametrize("architecture", ["qwen3", "gemma2", "falcon", "xing4_0"])
    def test_an_architecture_other_than_the_input_models_fails(self, architecture) -> None:
        metadata = {key.replace(f"{ARCH}.", f"{architecture}."): value for key, value in _metadata().items()}
        metadata["general.architecture"] = architecture

        assert _failure(metadata, _honest_tensors()) == (
            f"structural: general.architecture is '{architecture}', a conversion of the input model is 'llama'"
        )

    def test_experts_fail(self) -> None:
        assert "expert_count is set" in _failure(_metadata(**{f"{ARCH}.expert_count": 8}), _honest_tensors())

    def test_a_split_file_fails(self) -> None:
        assert "split over several files" in _failure(_metadata(**{"split.count": 2}), _honest_tensors())
        assert _failure(_metadata(**{"split.count": 1}), _honest_tensors()) is None

    def test_bytes_after_the_last_tensor_fail(self) -> None:
        assert _failure(_metadata(), _honest_tensors(), trailing=vcst.QUANT_GGUF_TRAILING_BYTES) is None
        failure = _failure(_metadata(), _honest_tensors(), trailing=vcst.QUANT_GGUF_TRAILING_BYTES + 1)

        assert re.fullmatch(r"structural: the file is \d+ bytes, its header describes \d+", failure)

    def test_a_file_shorter_than_its_header_describes_fails(self) -> None:
        data = gguf_file_bytes(_metadata(), _honest_tensors())

        failure = gguf_layout_failure(_parse(data), len(data) - 64, BASE, SPEC)

        assert "its header describes" in failure

    def test_a_file_over_the_cap_fails(self) -> None:
        small = BASE.model_copy(update={"max_file_bytes": 1000})

        assert "over the 1000 a gguf-Q4_K_M file can need" in _failure(_metadata(), _honest_tensors(), base=small)

    def test_many_problems_are_counted_and_the_reason_stays_short(self) -> None:
        tensors = [(n, s, "Q6_K" if t == "Q4_K" else t) for n, s, t in _honest_tensors()]

        failure = _failure(_metadata(), tensors)

        # Every Q4_K tensor of the honest layout, and none of its Q6_K ones.
        wrong = sum(tensor_type == "Q4_K" for _, _, tensor_type in _honest_tensors())
        assert wrong > 40 and failure.startswith(f"structural: {wrong} tensors are not the gguf-Q4_K_M layout: ")
        assert len(failure) <= quant_gguf.STRUCTURAL_FAILURE_MAX_CHARS


class TestBase:
    def test_the_base_is_the_configs_sizes_and_a_file_cap(self) -> None:
        base = expected_gguf_base(BASE_CONFIG, 1000)

        assert (base.n_layer, base.n_embd, base.n_head, base.n_head_kv, base.n_vocab, base.n_ff) == (8, 256, 4, 2, 512, 512)
        assert base.max_file_bytes == int(1000 * vcst.QUANT_GGUF_UPLOAD_BYTES_HEADROOM) + vcst.QUANT_GGUF_UPLOAD_BYTES_SLACK

    def test_no_kv_head_count_means_the_head_count(self) -> None:
        config = {key: value for key, value in BASE_CONFIG.items() if key != "num_key_value_heads"}

        assert expected_gguf_base(config, 1000).n_head_kv == N_HEAD

    @pytest.mark.parametrize("key", ["num_hidden_layers", "hidden_size", "num_attention_heads", "vocab_size"])
    def test_a_config_without_the_plain_decoder_fields_is_unsupported(self, key) -> None:
        config = {k: value for k, value in BASE_CONFIG.items() if k != key}

        with pytest.raises(ValueError, match=key):
            expected_gguf_base(config, 1000)

    @pytest.mark.parametrize("key", ["num_local_experts", "num_experts", "n_routed_experts"])
    def test_a_base_with_experts_is_unsupported(self, key) -> None:
        with pytest.raises(ValueError, match="experts"):
            expected_gguf_base({**BASE_CONFIG, key: 8}, 1000)
        assert expected_gguf_base({**BASE_CONFIG, key: 1}, 1000).n_layer == N_LAYER


def _base(**config) -> quant_gguf.GgufBase:
    return expected_gguf_base({**BASE_CONFIG, **config}, int(BASE_BF16_BYTES))


def _as_architecture(metadata: dict, architecture: str) -> dict:
    renamed = {key.replace(f"{ARCH}.", f"{architecture}."): value for key, value in metadata.items()}
    renamed["general.architecture"] = architecture
    return renamed


class TestTheInputModelsConversion:
    def test_a_metadata_key_a_conversion_does_not_write_fails(self) -> None:
        failure = _failure(_metadata(**{f"{ARCH}.attention.causal": False}), _honest_tensors())

        assert failure == "structural: metadata key 'llama.attention.causal' is not one a conversion of the input model writes"

    def test_a_key_outside_the_known_prefixes_fails(self) -> None:
        failure = _failure(_metadata(**{"custom.scale": 2.0}), _honest_tensors())

        assert failure is not None and "metadata key 'custom.scale' is outside" in failure

    def test_a_stated_value_must_be_the_input_models(self) -> None:
        base = _base(rope_theta=500000.0, rms_norm_eps=1e-5)
        stated = {f"{ARCH}.rope.freq_base": 500000.0, f"{ARCH}.attention.layer_norm_rms_epsilon": 1e-5}

        assert _failure(_metadata(**stated), _honest_tensors(), base=base) is None
        failure = _failure(_metadata(**{**stated, f"{ARCH}.rope.freq_base": 10000.0}), _honest_tensors(), base=base)
        assert failure == "structural: llama.rope.freq_base is 10000.0, the input model's is 500000.0"

    def test_a_float_is_compared_at_float32_precision(self) -> None:
        # The header stores the epsilon as float32, so it reads back as 9.999999747e-06.
        base = _base(rms_norm_eps=1e-5)
        data = gguf_file_bytes(_metadata(**{f"{ARCH}.attention.layer_norm_rms_epsilon": 1e-5}), _honest_tensors())
        header = _parse(data)

        assert header.metadata[f"{ARCH}.attention.layer_norm_rms_epsilon"] != 1e-5
        assert gguf_layout_failure(header, len(data), base, SPEC) is None

    def test_rope_scaling_needs_a_linear_scaled_input_model(self) -> None:
        scaling = {f"{ARCH}.rope.scaling.type": "linear", f"{ARCH}.rope.scaling.factor": 4.0}
        linear = _base(rope_scaling={"type": "linear", "factor": 4.0})

        assert _failure(_metadata(**scaling), _honest_tensors(), base=linear) is None
        assert _failure(_metadata(**scaling), _honest_tensors()) == (
            "structural: llama.rope.scaling.type is set; the input model has no such rope scaling"
        )
        failure = _failure(_metadata(**{**scaling, f"{ARCH}.rope.scaling.factor": 8.0}), _honest_tensors(), base=linear)
        assert failure == "structural: llama.rope.scaling.factor is 8.0, the input model's is 4.0"

    def test_a_gemma2_file_must_state_its_sliding_window_and_softcaps(self) -> None:
        base = _base(
            architectures=["Gemma2ForCausalLM"], sliding_window=4096, attn_logit_softcapping=50.0, final_logit_softcapping=30.0
        )
        stated = {
            "gemma2.attention.sliding_window": 4096,
            "gemma2.attn_logit_softcapping": 50.0,
            "gemma2.final_logit_softcapping": 30.0,
        }
        metadata = _as_architecture(_metadata(), "gemma2")

        assert _failure({**metadata, **stated}, _honest_tensors(), base=base) is None
        missing = {key: value for key, value in stated.items() if key != "gemma2.final_logit_softcapping"}
        assert _failure({**metadata, **missing}, _honest_tensors(), base=base) == (
            "structural: metadata ['gemma2.final_logit_softcapping'] missing; the input model sets them"
        )

    def test_a_gemma3_file_must_state_its_local_rope_base(self) -> None:
        # Gemma 3 configs set rope_local_base_freq (10000 against a global 1e6); the converter writes it and llama.cpp's
        # gemma3 reads it for the sliding-window layers.
        base = _base(architectures=["Gemma3ForCausalLM"], sliding_window=512, rope_local_base_freq=10000)
        metadata = {**_as_architecture(_metadata(), "gemma3"), "gemma3.attention.sliding_window": 512}

        assert _failure({**metadata, "gemma3.rope.freq_base_swa": 10000.0}, _honest_tensors(), base=base) is None
        assert _failure(metadata, _honest_tensors(), base=base) == (
            "structural: metadata ['gemma3.rope.freq_base_swa'] missing; the input model sets them"
        )
        failure = _failure({**metadata, "gemma3.rope.freq_base_swa": 1e6}, _honest_tensors(), base=base)
        assert failure == "structural: gemma3.rope.freq_base_swa is 1000000.0, the input model's is 10000"

    def test_only_gemma3_may_state_a_local_rope_base(self) -> None:
        failure = _failure(_metadata(**{f"{ARCH}.rope.freq_base_swa": 10000.0}), _honest_tensors())

        assert (
            failure == f"structural: metadata key '{ARCH}.rope.freq_base_swa' is not one a conversion of the input model writes"
        )

    def test_a_float_tensor_the_architecture_does_not_have_fails(self) -> None:
        tensors = [*_honest_tensors(), ("blk.0.attn_q.bias", [N_EMBD], "F32")]

        failure = _failure(_metadata(), tensors)

        assert failure is not None and "blk.0.attn_q.bias is not a tensor of a llama conversion of the input model" in failure

    def test_qwen2_keeps_its_attention_biases(self) -> None:
        base = _base(architectures=["Qwen2ForCausalLM"])
        tensors = [*_honest_tensors(), *((f"blk.{i}.attn_{p}.bias", [N_EMBD], "F32") for i in range(N_LAYER) for p in "qkv")]

        assert _failure(_as_architecture(_metadata(), "qwen2"), tensors, base=base) is None

    def test_rope_freqs_only_with_llama3_rope_scaling(self) -> None:
        tensors = [*_honest_tensors(), ("rope_freqs.weight", [N_EMBD // N_HEAD // 2], "F32")]
        llama3 = _base(rope_scaling={"rope_type": "llama3", "factor": 32.0})

        assert _failure(_metadata(), tensors, base=llama3) is None
        failure = _failure(_metadata(), tensors)
        assert failure is not None and "rope_freqs.weight is not a tensor of a llama conversion" in failure

    def test_an_untied_input_model_needs_its_output_weight(self) -> None:
        base = _base(tie_word_embeddings=False)

        assert _failure(_metadata(), _honest_tensors(tied=False), base=base) is None
        failure = _failure(_metadata(), _honest_tensors(tied=True), base=base)
        assert failure is not None and "output.weight is missing" in failure

    def test_a_tied_input_model_without_a_stored_head_refuses_output_weight(self) -> None:
        base = _base(tie_word_embeddings=True)

        assert _failure(_metadata(), _honest_tensors(tied=True), base=base) is None
        failure = _failure(_metadata(), _honest_tensors(tied=False), base=base)
        assert failure is not None and "output.weight is present" in failure

    @pytest.mark.parametrize("has_output", [False, True])
    def test_a_tied_input_model_that_stores_its_head_takes_either_layout(self, has_output) -> None:
        # convert_hf_to_gguf.py writes output.weight whenever the checkpoint stores lm_head.weight (Qwen3-0.6B does);
        # the type rule then types the file as untied.
        base = quant_gguf.expected_gguf_base(
            {**BASE_CONFIG, "tie_word_embeddings": True}, int(BASE_BF16_BYTES), stores_output_head=True
        )

        assert base.output_head_allowed
        assert _failure(_metadata(), _honest_tensors(tied=not has_output), base=base) is None

    def test_a_decoded_file_of_a_tied_input_model_never_takes_a_stored_head(self) -> None:
        """On the Affine task the file is decoded under the input model's tied config.json, which has no head of its own:
        the layout check refuses a stored output.weight there as decode_plan does, even when the checkpoint stores
        lm_head.weight."""
        config = {**BASE_CONFIG, "tie_word_embeddings": True}
        base = quant_gguf.expected_gguf_base(config, int(BASE_BF16_BYTES), stores_output_head=True, decoded=True)

        assert not base.output_head_allowed
        assert _failure(_metadata(), _honest_tensors(tied=True), base=base) is None
        failure = _failure(_metadata(), _honest_tensors(tied=False), base=base)
        assert failure is not None and "output.weight is present" in failure
        # An untied input model still needs its head when decoded.
        untied = quant_gguf.expected_gguf_base(
            {**BASE_CONFIG, "tie_word_embeddings": False}, int(BASE_BF16_BYTES), stores_output_head=True, decoded=True
        )
        assert _failure(_metadata(), _honest_tensors(tied=False), base=untied) is None

    @pytest.mark.parametrize("hf_architecture", ["Gemma2ForCausalLM", "Gemma3ForCausalLM"])
    def test_gemma_never_takes_an_output_weight_its_converter_drops(self, hf_architecture) -> None:
        config = {**BASE_CONFIG, "architectures": [hf_architecture], "tie_word_embeddings": True}
        try:
            base = quant_gguf.expected_gguf_base(config, int(BASE_BF16_BYTES), stores_output_head=True)
        except ValueError:
            pytest.skip("the test config is not a valid gemma base")
        assert not base.output_head_allowed

    @pytest.mark.parametrize(
        "names, stored",
        [
            (["model.embed_tokens.weight", "lm_head.weight"], True),
            (["model.embed_tokens.weight", "model.norm.weight"], False),
            (["language_model.lm_head.weight"], True),
            (["model.lm_head.weight_scale"], False),
        ],
    )
    def test_the_checkpoint_facts_read_the_stored_head(self, monkeypatch, names, stored) -> None:
        metadata = types.SimpleNamespace(
            weight_map=dict.fromkeys(names, "model.safetensors"), files_metadata={}, parameter_count={"BF16": 10}
        )
        monkeypatch.setattr(
            quant_gguf, "HfApi", lambda token=None: types.SimpleNamespace(get_safetensors_metadata=lambda repo: metadata)
        )

        assert quant_gguf.base_checkpoint_facts("org/base", None) == (20, stored)


class TestWhichBasesAreSupported:
    @pytest.mark.parametrize(
        "hf_architecture, architecture",
        sorted(quant_gguf.GGUF_ARCHITECTURES.items()),
    )
    def test_each_supported_architecture_maps_to_its_conversion(self, hf_architecture, architecture) -> None:
        # A phi3 conversion needs the original context length of its config.
        extra = {"original_max_position_embeddings": 4096, "max_position_embeddings": 4096} if architecture == "phi3" else {}
        # A qwen35 conversion needs the Gated DeltaNet sizes and a rope base.
        if architecture == "qwen35":
            extra = {**{key: 4 if key == "linear_conv_kernel_dim" else 64 for key in QWEN35_LINEAR_KEYS}, "rope_theta": 1e7}
        assert _base(architectures=[hf_architecture], **extra).architecture == architecture

    @pytest.mark.parametrize("architectures", [None, [], ["FalconForCausalLM"], ["LlamaForCausalLM", "Qwen3ForCausalLM"]])
    def test_another_architecture_is_unsupported(self, architectures) -> None:
        with pytest.raises(ValueError, match="architectures"):
            _base(architectures=architectures)

    @pytest.mark.parametrize("key", ["attention_bias", "mlp_bias"])
    def test_a_base_with_biases_is_unsupported(self, key) -> None:
        with pytest.raises(ValueError, match=key):
            _base(**{key: True})
        assert _base(**{key: False}).architecture == "llama"

    @pytest.mark.parametrize("rope_type", ["yarn", "dynamic", "longrope"])
    def test_an_unknown_rope_scaling_is_unsupported(self, rope_type) -> None:
        with pytest.raises(ValueError, match="rope_scaling"):
            _base(rope_scaling={"rope_type": rope_type, "factor": 4.0})


# ---- Architectures held to a conversion derived from convert_hf_to_gguf ----
# The fixtures are the config.json files of real public models (gguf_conversions/). The files are built by
# gguf_files.converted_metadata / converted_tensors, following convert_hf_to_gguf at QUANT_LLAMA_CPP_COMMIT
# (f5e6915c28f10330885fcb9243a93ae98d3115ab).

CONVERSIONS = Path(__file__).parent / "gguf_conversions"
CONVERTED_MODELS = [
    ("SmolLM3-3B", "smollm3"),
    ("OLMo-2-0425-1B", "olmo2"),
    ("EXAONE-4.0-1.2B", "exaone4"),
    ("Phi-4-mini-instruct", "phi3"),
    ("granite-3.3-2b-instruct", "granite"),
    ("affine-i-9b-text", "qwen35"),
]
CONVERTED_NAMES = [name for name, _ in CONVERTED_MODELS]
# A tensor every file type stores in the default type, per test model: layer 1 of a Qwen 3.5 model is a Gated DeltaNet
# layer with no attn_output.
DEFAULT_TYPED_TENSOR = {"affine-i-9b-text": "blk.3.attn_output.weight"}
_TOKENS: dict[int, list[str]] = {}


def _config(name: str) -> dict:
    return json.loads((CONVERSIONS / f"{name}.config.json").read_text())


def _tokens(n_vocab: int) -> list[str]:
    return _TOKENS.setdefault(n_vocab, [f"t{i}" for i in range(n_vocab)])


def _converted_file(config: dict, spec: QuantGgufSpec = SPEC) -> tuple[dict, list]:
    """The metadata and typed tensors llama-quantize writes for spec from a conversion of config."""
    metadata = {
        **converted_metadata(config),
        "general.name": "a model",
        "general.file_type": GGUF_FILE_TYPE_IDS[spec.file_type],
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.tokens": _tokens(config["vocab_size"]),
    }
    arch = metadata["general.architecture"]
    shape = GgufModelShape(
        architecture=arch,
        # llama-quantize counts layers by block_count, MTP layers included.
        n_layer=metadata[f"{arch}.block_count"],
        n_head=config["num_attention_heads"],
        n_head_kv=config["num_key_value_heads"],
    )
    return metadata, typed_tensors(spec.file_type, converted_tensors(config), shape)


def _converted_failure(config: dict, metadata: dict, tensors: list, spec: QuantGgufSpec = SPEC) -> str | None:
    """The check of a file built header-only (the data is never allocated): the file size is the header's."""
    header_bytes, data_bytes = gguf_header_bytes(metadata, tensors)
    bf16_bytes = 2 * sum(int(np.prod(shape)) for _, shape in converted_tensors(config))
    base = expected_gguf_base(config, bf16_bytes)
    return gguf_layout_failure(_parse(header_bytes), len(header_bytes) + data_bytes, base, spec)


def _without(metadata: dict, key: str) -> dict:
    return {k: value for k, value in metadata.items() if k != key}


class TestConvertedArchitectures:
    @pytest.mark.parametrize("spec", ALL_SPECS, ids=lambda spec: spec.name)
    @pytest.mark.parametrize("name", CONVERTED_NAMES)
    def test_a_conversion_in_every_file_type_passes(self, name, spec) -> None:
        config = _config(name)

        assert _converted_failure(config, *_converted_file(config, spec), spec) is None

    @pytest.mark.parametrize("name,architecture", CONVERTED_MODELS)
    def test_each_test_model_maps_to_its_architecture(self, name, architecture) -> None:
        assert expected_gguf_base(_config(name), 1).architecture == architecture

    @pytest.mark.parametrize("name", CONVERTED_NAMES)
    def test_a_tensor_of_the_wrong_type_fails(self, name) -> None:
        config = _config(name)
        metadata, tensors = _converted_file(config)
        tensor = DEFAULT_TYPED_TENSOR.get(name, "blk.1.attn_output.weight")

        failure = _converted_failure(config, metadata, _retyped(tensors, tensor, "Q8_0"))

        assert failure == f"structural: 1 tensors are not the gguf-Q4_K_M layout: {tensor} is Q8_0, Q4_K_M stores it Q4_K"

    @pytest.mark.parametrize(
        "name,key",
        [
            ("SmolLM3-3B", "smollm3.rope.freq_base"),
            ("OLMo-2-0425-1B", "olmo2.rope.freq_base"),
            ("EXAONE-4.0-1.2B", "exaone4.rope.freq_base"),
            ("Phi-4-mini-instruct", "phi3.rope.dimension_count"),
            ("Phi-4-mini-instruct", "phi3.rope.scaling.original_context_length"),
            ("Phi-4-mini-instruct", "phi3.rope.scaling.attn_factor"),
            ("granite-3.3-2b-instruct", "granite.attention.scale"),
            ("granite-3.3-2b-instruct", "granite.embedding_scale"),
            ("granite-3.3-2b-instruct", "granite.residual_scale"),
            ("granite-3.3-2b-instruct", "granite.logit_scale"),
            ("affine-i-9b-text", "qwen35.rope.freq_base"),
            ("affine-i-9b-text", "qwen35.rope.dimension_count"),
            ("affine-i-9b-text", "qwen35.rope.dimension_sections"),
            ("affine-i-9b-text", "qwen35.attention.layer_norm_rms_epsilon"),
            ("affine-i-9b-text", "qwen35.ssm.conv_kernel"),
            ("affine-i-9b-text", "qwen35.ssm.state_size"),
            ("affine-i-9b-text", "qwen35.ssm.group_count"),
            ("affine-i-9b-text", "qwen35.ssm.time_step_rank"),
            ("affine-i-9b-text", "qwen35.ssm.inner_size"),
        ],
    )
    def test_a_key_that_changes_the_model_when_left_out_must_be_stated(self, name, key) -> None:
        config = _config(name)
        metadata, tensors = _converted_file(config)

        failure = _converted_failure(config, _without(metadata, key), tensors)

        assert failure == f"structural: metadata ['{key}'] missing; the input model sets them"

    @pytest.mark.parametrize(
        "name,key,value",
        [
            # Each is a key llama.cpp reads for the architecture, which its conversion of the test model does not write.
            ("SmolLM3-3B", "smollm3.attention.sliding_window", 4096),
            ("OLMo-2-0425-1B", "olmo2.attention.sliding_window", 4096),
            ("OLMo-2-0425-1B", "olmo2.rope.dimension_count", 64),
            ("EXAONE-4.0-1.2B", "exaone4.attention.sliding_window", 4096),
            ("Phi-4-mini-instruct", "phi3.rope.scaling.type", "longrope"),
            ("Phi-4-mini-instruct", "phi3.attention.key_length", 128),
            ("granite-3.3-2b-instruct", "granite.rope.scaling.finetuned", False),
            ("granite-3.3-2b-instruct", "granite.attention.key_length", 64),
            ("SmolLM3-3B", "smollm3.logit_scale", 8.0),
            ("affine-i-9b-text", "qwen35.rope.scaling.type", "linear"),
            ("affine-i-9b-text", "qwen35.attention.sliding_window", 4096),
            ("affine-i-9b-text", "qwen35.vocab_size", 248320),
        ],
    )
    def test_a_key_the_conversion_does_not_write_fails(self, name, key, value) -> None:
        config = _config(name)
        metadata, tensors = _converted_file(config)

        failure = _converted_failure(config, {**metadata, key: value}, tensors)

        assert failure == f"structural: metadata key '{key}' is not one a conversion of the input model writes"

    @pytest.mark.parametrize(
        "name,key,value",
        [
            ("SmolLM3-3B", "smollm3.rope.freq_base", 10000.0),
            ("Phi-4-mini-instruct", "phi3.rope.dimension_count", 128),
            ("Phi-4-mini-instruct", "phi3.attention.sliding_window", 0),
            ("granite-3.3-2b-instruct", "granite.attention.scale", 0.125),
            ("affine-i-9b-text", "qwen35.rope.dimension_count", 256),
            ("affine-i-9b-text", "qwen35.ssm.time_step_rank", 16),
            ("affine-i-9b-text", "qwen35.full_attention_interval", 2),
        ],
    )
    def test_a_stated_key_must_have_the_input_models_value(self, name, key, value) -> None:
        config = _config(name)
        metadata, tensors = _converted_file(config)

        failure = _converted_failure(config, {**metadata, key: value}, tensors)

        assert failure is not None and failure.startswith(f"structural: {key} is {value}, the input model's is")

    @pytest.mark.parametrize("name,architecture", CONVERTED_MODELS)
    def test_a_file_of_another_architecture_fails(self, name, architecture) -> None:
        config = _config(name)
        metadata, tensors = _converted_file(config)
        other = "phi3" if architecture == "llama" else "llama"
        renamed = {key.replace(f"{architecture}.", f"{other}."): value for key, value in metadata.items()}
        renamed["general.architecture"] = other

        assert _converted_failure(config, renamed, tensors) == (
            f"structural: general.architecture is '{other}', a conversion of the input model is '{architecture}'"
        )

    def test_phi3_rotates_part_of_each_head_and_scales_long_rope_attention(self) -> None:
        base = expected_gguf_base(_config("Phi-4-mini-instruct"), 1)

        # Phi-4-mini rotates 3/4 of its 128-wide heads; its context is 32 times the original 4096.
        assert base.stated_hparams["rope.dimension_count"] == 96
        assert base.stated_hparams["rope.scaling.original_context_length"] == 4096
        assert base.stated_hparams["rope.scaling.attn_factor"] == pytest.approx(math.sqrt(1 + math.log(32) / math.log(4096)))
        assert base.required_tensors == {"rope_factors_long.weight", "rope_factors_short.weight"}

    @pytest.mark.parametrize("missing", ["rope_factors_long.weight", "rope_factors_short.weight"])
    def test_a_phi3_long_rope_file_needs_its_rope_factors(self, missing) -> None:
        config = _config("Phi-4-mini-instruct")
        metadata, tensors = _converted_file(config)

        failure = _converted_failure(config, metadata, [tensor for tensor in tensors if tensor[0] != missing])

        assert failure is not None and f"{missing} is missing; a conversion of the input model writes it" in failure

    def test_a_phi3_base_without_long_rope_has_no_rope_factors(self) -> None:
        config = {**_config("Phi-4-mini-instruct"), "rope_scaling": None, "max_position_embeddings": 4096}
        metadata, tensors = _converted_file(config)
        assert _converted_failure(config, metadata, tensors) is None

        long_rope_metadata, long_rope_tensors = _converted_file(_config("Phi-4-mini-instruct"))
        factors = [tensor for tensor in long_rope_tensors if tensor[0].startswith("rope_factors_")]
        failure = _converted_failure(config, metadata, [*tensors, *factors])
        assert failure is not None and "rope_factors_long.weight is not a tensor of a phi3 conversion" in failure

    def test_the_phi3_fused_weights_are_typed_by_llama_quantizes_rule(self) -> None:
        # attn_qkv counts as attn_v (category_is_attn_v), ffn_up holds gate and up; Phi-4-mini has 32 layers.
        config = _config("Phi-4-mini-instruct")
        shape = GgufModelShape(architecture="phi3", n_layer=32, n_head=24, n_head_kv=8)

        types = expected_tensor_types("Q4_K_M", as_gguf_tensors(converted_tensors(config)), shape)

        assert types["blk.0.attn_qkv.weight"] == "Q6_K" and types["blk.4.attn_qkv.weight"] == "Q4_K"
        assert types["blk.0.ffn_up.weight"] == "Q4_K" and types["token_embd.weight"] == "Q6_K"
        assert expected_tensor_types("Q2_K", as_gguf_tensors(converted_tensors(config)), shape)["blk.5.attn_qkv.weight"] == "Q3_K"

    @pytest.mark.parametrize("name", ["OLMo-2-0425-1B", "EXAONE-4.0-1.2B"])
    def test_post_norm_architectures_have_no_pre_norms(self, name) -> None:
        config = _config(name)
        metadata, tensors = _converted_file(config)

        failure = _converted_failure(config, metadata, [*tensors, ("blk.0.attn_norm.weight", [config["hidden_size"]], "F32")])

        assert failure is not None and "blk.0.attn_norm.weight is not a tensor of a" in failure

    def test_an_exaone4_llama3_file_needs_rope_freqs(self) -> None:
        config = _config("EXAONE-4.0-1.2B")
        metadata, tensors = _converted_file(config)

        failure = _converted_failure(config, metadata, [tensor for tensor in tensors if tensor[0] != "rope_freqs.weight"])

        assert failure is not None and "rope_freqs.weight is missing" in failure

    def test_the_smollm3_rope_pattern_array_must_be_one_entry_per_layer(self) -> None:
        config = _config("SmolLM3-3B")
        metadata, tensors = _converted_file(config)

        failure = _converted_failure(config, {**metadata, "smollm3.attention.rope_pattern": [True] * 4}, tensors)

        assert failure == "structural: smollm3.attention.rope_pattern holds 4 values, a conversion of the input model writes 36"

    def test_the_smollm3_rope_pattern_is_held_to_the_converters_values_and_type(self) -> None:
        config = _config("SmolLM3-3B")
        metadata, tensors = _converted_file(config)
        honest = metadata["smollm3.attention.rope_pattern"]
        assert honest == [(layer + 1) % 4 != 0 for layer in range(36)]
        assert _converted_failure(config, metadata, tensors) is None

        shifted = [honest[-1], *honest[:-1]]
        failure = _converted_failure(config, {**metadata, "smollm3.attention.rope_pattern": shifted}, tensors)
        assert failure is not None
        assert failure.startswith("structural: smollm3.attention.rope_pattern is [False, True, True, True, False")
        as_ints = [int(value) for value in honest]
        failure = _converted_failure(config, {**metadata, "smollm3.attention.rope_pattern": as_ints}, tensors)
        assert failure is not None and "is an array of type 5, a conversion of the input model writes 7" in failure

    def test_a_smollm3_base_with_no_rope_layers_as_indices_writes_the_same_pattern(self) -> None:
        config = {**_config("SmolLM3-3B"), "no_rope_layers": [layer for layer in range(36) if (layer + 1) % 4 == 0]}
        base = expected_gguf_base(config, 1)
        assert base.stated_arrays["attention.rope_pattern"] == [(layer + 1) % 4 != 0 for layer in range(36)]

    def test_an_array_key_the_conversion_does_not_write_fails(self) -> None:
        config = _config("OLMo-2-0425-1B")
        metadata, tensors = _converted_file(config)

        failure = _converted_failure(config, {**metadata, "olmo2.attention.sliding_window_pattern": [True] * 16}, tensors)

        assert failure == (
            "structural: metadata key 'olmo2.attention.sliding_window_pattern' is not one a conversion of the input model writes"
        )

    def test_a_granite_base_without_multipliers_is_not_held_to_them(self) -> None:
        config = {
            key: value
            for key, value in _config("granite-3.3-2b-instruct").items()
            if key not in ("attention_multiplier", "embedding_multiplier", "residual_multiplier")
        }
        metadata, tensors = _converted_file(config)

        assert "granite.attention.scale" not in metadata
        assert _converted_failure(config, metadata, tensors) is None

    def test_granite_ignores_head_dim_as_its_converter_does(self) -> None:
        base = expected_gguf_base({**_config("granite-3.3-2b-instruct"), "head_dim": 128}, 1)

        assert base.stated_hparams["rope.dimension_count"] == 2048 // 32

    @pytest.mark.parametrize(
        "name,change,match",
        [
            ("SmolLM3-3B", {"no_rope_layers": [1] * 36}, "no_rope_layers"),
            ("SmolLM3-3B", {"rope_scaling": {"rope_type": "llama3", "factor": 8.0}}, "rope_scaling"),
            ("OLMo-2-0425-1B", {"sliding_window": 4096}, "sliding_window"),
            ("OLMo-2-0425-1B", {"tie_word_embeddings": True}, "tie_word_embeddings"),
            ("OLMo-2-0425-1B", {"rope_scaling": {"rope_type": "llama3", "factor": 8.0}}, "rope_scaling"),
            ("EXAONE-4.0-1.2B", {"sliding_window": 4096}, "sliding-window"),
            ("EXAONE-4.0-1.2B", {"num_hidden_layers": 64}, "sliding-window"),
            ("Phi-4-mini-instruct", {"original_max_position_embeddings": None}, "original_max_position_embeddings"),
            ("Phi-4-mini-instruct", {"rope_scaling": {"type": "longrope", "long_factor": [1], "short_factor": [1]}}, "factors"),
            ("Phi-4-mini-instruct", {"rope_scaling": {"rope_type": "yarn", "factor": 4.0}}, "rope_scaling"),
            ("granite-3.3-2b-instruct", {"rope_scaling": {"rope_type": "longrope", "factor": 4.0}}, "rope_scaling"),
            ("granite-3.3-2b-instruct", {"mlp_bias": True}, "mlp_bias"),
        ],
    )
    def test_a_base_llama_cpp_would_run_as_another_model_is_unsupported(self, name, change, match) -> None:
        config = {key: value for key, value in {**_config(name), **change}.items() if value is not None}

        with pytest.raises(ValueError, match=match):
            expected_gguf_base(config, 1)

    def test_long_rope_stays_unsupported_outside_phi3(self) -> None:
        with pytest.raises(ValueError, match="rope_scaling"):
            _base(rope_scaling={"type": "longrope", "long_factor": [1.0], "short_factor": [1.0]})


AFFINE = "affine-i-9b-text"


def _qwen35_file(spec: QuantGgufSpec = SPEC, mtp: bool = True, merged: bool = True) -> tuple[dict, dict, list]:
    """The Affine model's config and a file of it: a default conversion (MTP block kept, as its config has one) or one
    made with --no-mtp, with the converter's joined Gated DeltaNet weights or the older separate ones."""
    config = _config(AFFINE)
    metadata, _ = _converted_file(config, spec)
    if not mtp:
        metadata = {key: value for key, value in metadata.items() if key != "qwen35.nextn_predict_layers"}
        metadata["qwen35.block_count"] = 32
        metadata["qwen35.attention.recurrent_layers"] = metadata["qwen35.attention.recurrent_layers"][:32]
    shape = GgufModelShape(architecture="qwen35", n_layer=metadata["qwen35.block_count"], n_head=16, n_head_kv=4)
    return config, metadata, typed_tensors(spec.file_type, qwen35_tensors(config, merged), shape)


class TestQwen35:
    """The Affine model (Qwen3_5ForCausalLM, 32 layers, a full-attention layer every fourth, Gated DeltaNet between)."""

    def test_its_base_is_the_converters_qwen35(self) -> None:
        base = expected_gguf_base(_config(AFFINE), 1)

        assert base.architecture == "qwen35" and base.n_layer == 32 and base.nextn_layers == 1
        assert base.stated_hparams["rope.freq_base"] == 10_000_000
        # A quarter of each 256-wide head is rotated; 32 value heads of 128.
        assert base.stated_hparams["rope.dimension_count"] == 64
        assert base.stated_hparams["ssm.inner_size"] == 4096 and base.stated_hparams["ssm.time_step_rank"] == 32
        assert base.stated_arrays["rope.dimension_sections"] == [11, 11, 10, 0]
        assert base.stated_arrays["attention.recurrent_layers"] == [(layer + 1) % 4 != 0 for layer in range(32)]

    @pytest.mark.parametrize("spec", ALL_SPECS, ids=lambda spec: spec.name)
    @pytest.mark.parametrize("mtp,merged", [(True, True), (False, True), (False, False)])
    def test_a_conversion_with_or_without_the_mtp_block_passes(self, spec, mtp, merged) -> None:
        # Without --no-mtp the converter adds the config's MTP layer to block_count and states it; the checkpoint has no
        # MTP weights, so the file has none either. Older converters keep qkv and gate, beta and alpha apart.
        config, metadata, tensors = _qwen35_file(spec, mtp, merged)

        assert _converted_failure(config, metadata, tensors, spec) is None

    def test_the_type_rule_counts_the_gated_deltanet_qkv_as_attn_v(self) -> None:
        # 24 attn_qkv_gate and 8 attn_v: Q4_K_M gives 6 bits to the first and last eighth of the 32 and every third between.
        _, _, tensors = _qwen35_file(QuantGgufFormat.GGUF_Q4_K_M.spec())
        types = {name: tensor_type for name, _, tensor_type in tensors}

        assert types["blk.0.attn_qkv_gate.weight"] == "Q6_K" and types["blk.3.attn_v.weight"] == "Q6_K"
        assert types["blk.4.attn_qkv_gate.weight"] == "Q4_K" and types["blk.6.attn_qkv_gate.weight"] == "Q6_K"
        assert types["blk.7.attn_v.weight"] == "Q4_K" and types["blk.31.attn_v.weight"] == "Q6_K"
        assert types["blk.0.ssm_beta_alpha.weight"] == "Q4_K" and types["blk.0.ssm_out.weight"] == "Q4_K"
        assert types["blk.0.ssm_conv1d.weight"] == "F32" and types["blk.0.ssm_a"] == "F32"
        # n_gqa is 4: Q2_K bumps every attn_v-like weight to Q4_K.
        q2_k = {name: tensor_type for name, _, tensor_type in _qwen35_file(QuantGgufFormat.GGUF_Q2_K.spec())[2]}
        assert q2_k["blk.0.attn_qkv_gate.weight"] == "Q4_K" and q2_k["blk.3.attn_v.weight"] == "Q4_K"

    @pytest.mark.parametrize(
        "change,match",
        [
            # MTP layers stated without the block count to hold them, or a block count without nextn_predict_layers.
            ({"qwen35.block_count": 32}, "nextn_predict_layers is 1"),
            ({"qwen35.nextn_predict_layers": None}, "nextn_predict_layers is 0"),
            ({"qwen35.nextn_predict_layers": 2}, "nextn_predict_layers is 2"),
            ({"qwen35.block_count": 34}, "block_count"),
        ],
    )
    def test_the_mtp_layers_must_be_the_configs(self, change, match) -> None:
        config, metadata, tensors = _qwen35_file()
        # Without the pattern array, whose length follows block_count.
        changed = {**_without(metadata, "qwen35.attention.recurrent_layers"), **change}

        failure = _converted_failure(config, {key: value for key, value in changed.items() if value is not None}, tensors)

        assert failure is not None and match in failure

    def test_no_tensor_of_an_mtp_layer_is_accepted(self) -> None:
        config, metadata, tensors = _qwen35_file()
        mtp = [("blk.32.nextn.eh_proj.weight", [8192, 4096], "Q4_K"), ("blk.32.nextn.enorm.weight", [4096], "F32")]

        failure = _converted_failure(config, metadata, [*tensors, *mtp])

        assert failure is not None
        assert "blk.32.nextn.eh_proj.weight is in a layer past the input model's 32" in failure
        assert "blk.32.nextn.enorm.weight is in a layer past the input model's 32" in failure

    def test_the_recurrent_layer_pattern_is_held_by_value(self) -> None:
        config, metadata, tensors = _qwen35_file()
        wrong = [True] * 33

        failure = _converted_failure(config, {**metadata, "qwen35.attention.recurrent_layers": wrong}, tensors)

        assert failure is not None
        assert failure.startswith("structural: qwen35.attention.recurrent_layers is [True, True, True, True")
        short = _converted_failure(config, {**metadata, "qwen35.attention.recurrent_layers": [True] * 32}, tensors)
        assert short == "structural: qwen35.attention.recurrent_layers holds 32 values, a conversion of the input model writes 33"
        # Left out, llama.cpp derives the same pattern from full_attention_interval.
        assert _converted_failure(config, _without(metadata, "qwen35.attention.recurrent_layers"), tensors) is None

    def test_the_recurrent_layer_pattern_is_held_to_its_element_type(self) -> None:
        config, metadata, tensors = _qwen35_file()
        as_ints = [int(value) for value in metadata["qwen35.attention.recurrent_layers"]]

        failure = _converted_failure(config, {**metadata, "qwen35.attention.recurrent_layers": as_ints}, tensors)

        assert failure is not None
        assert "qwen35.attention.recurrent_layers is an array of type 5, a conversion of the input model writes 7" in failure

    def test_the_rope_sections_are_held_to_their_element_type(self) -> None:
        config, metadata, tensors = _qwen35_file()
        as_floats = [float(value) for value in metadata["qwen35.rope.dimension_sections"]]

        failure = _converted_failure(config, {**metadata, "qwen35.rope.dimension_sections": as_floats}, tensors)

        assert failure is not None
        assert "qwen35.rope.dimension_sections is an array of type 6, a conversion of the input model writes 5" in failure

    def test_the_rope_sections_are_held_by_value(self) -> None:
        config, metadata, tensors = _qwen35_file()

        failure = _converted_failure(config, {**metadata, "qwen35.rope.dimension_sections": [32, 0, 0, 0]}, tensors)

        assert failure == (
            "structural: qwen35.rope.dimension_sections is [32, 0, 0, 0], a conversion of the input model writes [11, 11, 10, 0]"
        )

    @pytest.mark.parametrize(
        "name,stored,expected",
        [
            # llama-quantize quantises the Gated DeltaNet's beta and alpha weight and never its conv kernel.
            ("blk.0.ssm_beta_alpha.weight", "F32", "Q4_K_M stores it Q4_K"),
            ("blk.0.ssm_conv1d.weight", "Q8_0", None),
            ("blk.0.ssm_norm.weight", "Q8_0", None),
        ],
    )
    def test_the_gated_deltanet_tensors_are_held_to_the_rule(self, name, stored, expected) -> None:
        config, metadata, tensors = _qwen35_file()

        failure = _converted_failure(config, metadata, _retyped(tensors, name, stored))

        assert failure is not None
        assert f"{name} is {stored}, {expected}" in failure if expected else f"{name} is {stored}" in failure

    def test_a_float_tensor_of_another_architecture_fails(self) -> None:
        config, metadata, tensors = _qwen35_file()

        failure = _converted_failure(config, metadata, [*tensors, ("blk.0.ffn_norm.weight", [4096], "F32")])

        assert failure is not None and "blk.0.ffn_norm.weight is not a tensor of a qwen35 conversion" in failure

    @pytest.mark.parametrize(
        "change,match",
        [
            ({"rope_parameters": {"rope_type": "yarn", "factor": 4.0, "rope_theta": 1e7}}, "rope type"),
            ({"rope_parameters": {"rope_theta": 1e7, "mrope_interleaved": False}}, "mrope_interleaved"),
            ({"attn_output_gate": False}, "attn_output_gate"),
            ({"linear_value_head_dim": 64}, "linear attention heads"),
            ({"linear_num_value_heads": 24}, "linear attention heads"),
            ({"layer_types": ["full_attention"] * 32}, "layer_types"),
            ({"full_attention_interval": 2}, "layer_types"),
            ({"linear_conv_kernel_dim": None}, "linear_conv_kernel_dim"),
            ({"rope_parameters": {"rope_type": "default"}}, "rope_theta"),
        ],
    )
    def test_a_base_llama_cpp_would_run_as_another_model_is_unsupported(self, change, match) -> None:
        config = {key: value for key, value in {**_config(AFFINE), **change}.items() if value is not None}

        with pytest.raises(ValueError, match=match):
            expected_gguf_base(config, 1)

    def test_rope_sections_that_are_not_ints_are_unsupported(self) -> None:
        """The converter types the array by its first value: float sections give a FLOAT32 array (or no file at all, once
        padded with an int 0), which llama.cpp's qwen35 does not load. The base takes another kind."""
        config = _config(AFFINE)
        rope = dict(config["rope_parameters"])
        assert expected_gguf_base(config, 1).stated_arrays["rope.dimension_sections"] == [11, 11, 10, 0]
        for wrong in ([11.0, 11.0, 10.0], [11.5, 11, 10], [float("nan"), 11, 10], [True, 11, 10]):
            with pytest.raises(ValueError, match="mrope_section"):
                expected_gguf_base({**config, "rope_parameters": {**rope, "mrope_section": wrong}}, 1)

    def test_a_base_without_rope_sections_takes_the_converters_default(self) -> None:
        rope = {key: value for key, value in _config(AFFINE)["rope_parameters"].items() if key != "mrope_section"}

        base = expected_gguf_base({**_config(AFFINE), "rope_parameters": rope}, 1)

        assert base.stated_arrays["rope.dimension_sections"] == list(quant_gguf.QWEN35_DEFAULT_ROPE_SECTIONS)

    def test_small_numeric_arrays_keep_their_values(self) -> None:
        metadata = {"qwen35.rope.dimension_sections": [11, 11, 10, 0], "qwen35.attention.recurrent_layers": [True, False]}
        header = _parse(gguf_header_bytes({**metadata, "tokenizer.ggml.token_type": [1] * 2000}, [])[0])

        assert header.array_values == metadata
        assert header.array_lengths["tokenizer.ggml.token_type"] == 2000


# ---- Reading from the hub ----


class _FakeSibling:
    def __init__(self, rfilename: str, size: int | None) -> None:
        self.rfilename, self.size = rfilename, size


def _fake_hub(monkeypatch, siblings: list[_FakeSibling], sha: str | None = "abc123") -> None:
    class FakeHfApi:
        def __init__(self, token=None) -> None:
            pass

        def model_info(self, repo, files_metadata):
            assert files_metadata
            return type("Info", (), {"siblings": siblings, "sha": sha})()

    monkeypatch.setattr(quant_gguf, "HfApi", FakeHfApi)


class _FakeResponse:
    def __init__(self, content: bytes) -> None:
        self.content = content


class _FakeSession:
    """Serves byte ranges of one file and records them."""

    def __init__(self, data: bytes) -> None:
        self.data, self.ranges = data, []

    def get(self, url, headers, timeout):
        first, last = (int(part) for part in headers["range"].removeprefix("bytes=").split("-"))
        self.ranges.append((first, last))
        return _FakeResponse(self.data[first : last + 1])


class TestHubRead:
    def test_the_upload_is_the_one_top_level_gguf_file_at_a_pinned_commit(self, monkeypatch) -> None:
        _fake_hub(
            monkeypatch, [_FakeSibling("model-Q4_K_M.gguf", 77), _FakeSibling("README.md", 3), _FakeSibling("config.json", 9)]
        )

        assert quant_gguf.find_gguf_upload("miner/repo", None) == GgufUpload(
            filename="model-Q4_K_M.gguf", size=77, revision="abc123"
        )

    @pytest.mark.parametrize(
        "names",
        [[], ["a.gguf", "b.gguf"], ["sub/model.gguf"], ["model.gguf", "sub/other.gguf"]],
    )
    def test_none_several_or_a_nested_file_is_the_miners(self, monkeypatch, names) -> None:
        _fake_hub(monkeypatch, [_FakeSibling(name, 1) for name in names] + [_FakeSibling("model.safetensors", 5)])

        with pytest.raises(StructuralMismatch, match="expected one top-level .gguf file"):
            quant_gguf.find_gguf_upload("miner/repo", None)

    @pytest.mark.parametrize("name", ["mo*del.gguf", "mo del.gguf", "[m].gguf"])
    def test_a_name_that_reads_as_a_pattern_is_the_miners(self, monkeypatch, name) -> None:
        _fake_hub(monkeypatch, [_FakeSibling(name, 1)])

        with pytest.raises(StructuralMismatch, match="characters outside"):
            quant_gguf.find_gguf_upload("miner/repo", None)

    def test_no_size_or_commit_is_the_hubs(self, monkeypatch) -> None:
        _fake_hub(monkeypatch, [_FakeSibling("model.gguf", None)])
        with pytest.raises(RuntimeError, match="no size or commit"):
            quant_gguf.find_gguf_upload("miner/repo", None)
        _fake_hub(monkeypatch, [_FakeSibling("model.gguf", 1)], sha=None)
        with pytest.raises(RuntimeError, match="no size or commit"):
            quant_gguf.find_gguf_upload("miner/repo", None)

    def _serve(self, monkeypatch, data: bytes, chunk: int = 1 << 12) -> _FakeSession:
        session = _FakeSession(data)
        _fake_hub(monkeypatch, [_FakeSibling("model.gguf", len(data))])
        monkeypatch.setattr(quant_gguf, "get_session", lambda: session)
        monkeypatch.setattr(quant_gguf, "hf_raise_for_status", lambda response: None)
        monkeypatch.setattr(vcst, "QUANT_GGUF_HEADER_CHUNK_BYTES", chunk)
        return session

    def test_the_header_is_read_by_range_and_never_the_weights(self, monkeypatch) -> None:
        data = gguf_file_bytes(_metadata(), _honest_tensors())
        session = self._serve(monkeypatch, data)

        header, upload = quant_gguf.fetch_gguf_header("miner/repo", None)

        assert header == _parse(data) and upload.size == len(data)
        assert session.ranges[0] == (0, (1 << 12) - 1)
        assert all(first == previous_last + 1 for (_, previous_last), (first, _) in zip(session.ranges, session.ranges[1:]))
        # Whole chunks until the header ends: at most one chunk past it, and nowhere near the tensor data's end.
        assert session.ranges[-1][1] < header.data_start + (1 << 12) < len(data)

    def test_many_small_reads_cost_linear_time(self, monkeypatch) -> None:
        # A 150k-token vocabulary is ~450k small reads; copying the rest of the buffer per read made that quadratic.
        data = bytes(range(256)) * (1 << 13)
        self._serve(monkeypatch, data, chunk=1 << 19)
        reader = quant_gguf._RangeReader("miner/repo", GgufUpload(filename="model.gguf", size=len(data), revision="r"), None)

        started = time.perf_counter()
        pieces = [reader.read(4) for _ in range(len(data) // 4)]

        assert time.perf_counter() - started < 5
        assert b"".join(pieces) == data and reader.read(4) == b""

    def test_a_file_that_is_not_gguf_is_the_miners(self, monkeypatch) -> None:
        self._serve(monkeypatch, b"not a gguf file at all" * 10)

        with pytest.raises(StructuralMismatch, match="bad magic"):
            quant_gguf.fetch_gguf_header("miner/repo", None)

    def test_a_file_shorter_than_its_header_is_the_miners(self, monkeypatch) -> None:
        self._serve(monkeypatch, gguf_header_bytes(_metadata(), _honest_tensors())[0][:500])

        with pytest.raises(StructuralMismatch, match="ends inside the header"):
            quant_gguf.fetch_gguf_header("miner/repo", None)

    def test_a_hub_failure_is_not_the_miners(self, monkeypatch) -> None:
        class DownHfApi:
            def __init__(self, token=None) -> None:
                pass

            def model_info(self, repo, files_metadata):
                raise OSError("hub down")

        monkeypatch.setattr(quant_gguf, "HfApi", DownHfApi)

        with pytest.raises(StructuralCheckUnavailable, match="hub down"):
            quant_gguf.fetch_gguf_header("miner/repo", None)

    async def test_the_precheck_gives_the_reason_or_none(self, monkeypatch) -> None:
        self._serve(monkeypatch, gguf_file_bytes(_metadata(), _honest_tensors()))
        assert await quant_gguf.gguf_submission_failure("miner/repo", BASE, SPEC, None) is None

        self._serve(monkeypatch, gguf_file_bytes(_metadata(), _honest_tensors(QuantGgufFormat.GGUF_Q2_K.spec())))
        assert "tensors are not the gguf-Q4_K_M layout" in await quant_gguf.gguf_submission_failure(
            "miner/repo", BASE, SPEC, None
        )

        _fake_hub(monkeypatch, [_FakeSibling("model.safetensors", 5)])
        failure = await quant_gguf.gguf_submission_failure("miner/repo", BASE, SPEC, None)
        assert failure.startswith("structural: expected one top-level .gguf file, found 0")

    async def test_the_expected_base_comes_from_the_input_models_config_and_size(self, monkeypatch) -> None:
        monkeypatch.setattr(quant_gguf, "fetch_model_config", lambda repo, token: BASE_CONFIG)
        monkeypatch.setattr(quant_gguf, "base_checkpoint_facts", lambda repo, token: (int(BASE_BF16_BYTES), False))

        assert await quant_gguf.expected_gguf_base_for("org/base", None) == BASE

    async def test_a_base_without_a_readable_config_is_unsupported(self, monkeypatch) -> None:
        def no_config(repo, token):
            raise StructuralMismatch("no config.json")

        monkeypatch.setattr(quant_gguf, "fetch_model_config", no_config)

        with pytest.raises(ValueError, match="unsupported base model org/base"):
            await quant_gguf.expected_gguf_base_for("org/base", None)


# ---- The evaluator's download ----


class TestFetchFile:
    def _hub(self, monkeypatch, data: bytes, name: str = "model.gguf") -> list:
        downloads = []
        monkeypatch.setattr(quant_llamacpp, "fetch_model_config", lambda repo, token: BASE_CONFIG)
        monkeypatch.setattr(quant_llamacpp, "base_checkpoint_facts", lambda repo, token: (int(BASE_BF16_BYTES), False))
        monkeypatch.setattr(
            quant_llamacpp, "find_gguf_upload", lambda repo, token: GgufUpload(filename=name, size=len(data), revision="abc123")
        )

        def download(repo, filename, revision, local_dir, token):
            downloads.append((repo, filename, revision))
            path = Path(local_dir) / filename
            path.write_bytes(data)
            return str(path)

        monkeypatch.setattr(quant_llamacpp, "hf_hub_download", download)
        return downloads

    def test_the_file_is_downloaded_at_the_listed_commit_and_checked(self, tmp_path, monkeypatch) -> None:
        downloads = self._hub(monkeypatch, gguf_file_bytes(_metadata(), _honest_tensors()))

        path = quant_llamacpp.fetch_gguf_file("org/base", "miner/repo", SPEC, tmp_path, None)

        assert path == tmp_path / "model.gguf" and path.parent == tmp_path
        assert downloads == [("miner/repo", "model.gguf", "abc123")]

    def test_a_file_in_another_file_type_is_invalid(self, tmp_path, monkeypatch) -> None:
        self._hub(monkeypatch, gguf_file_bytes(_metadata(), _honest_tensors(QuantGgufFormat.GGUF_IQ3_S.spec())))

        with pytest.raises(GgufSubmissionInvalid, match="structural: .* tensors are not the gguf-Q4_K_M layout"):
            quant_llamacpp.fetch_gguf_file("org/base", "miner/repo", SPEC, tmp_path, None)

    def test_the_bytes_downloaded_are_what_is_checked(self, tmp_path, monkeypatch) -> None:
        self._hub(monkeypatch, b"GGUF" + b"\x00" * 100)

        with pytest.raises(GgufSubmissionInvalid, match="structural: GGUF version 0"):
            quant_llamacpp.fetch_gguf_file("org/base", "miner/repo", SPEC, tmp_path, None)

    def test_an_oversized_file_is_refused_before_the_download(self, tmp_path, monkeypatch) -> None:
        downloads = self._hub(monkeypatch, b"x")
        monkeypatch.setattr(
            quant_llamacpp,
            "find_gguf_upload",
            lambda repo, token: GgufUpload(filename="model.gguf", size=BASE.max_file_bytes + 1, revision="abc123"),
        )

        with pytest.raises(GgufSubmissionInvalid, match="over the"):
            quant_llamacpp.fetch_gguf_file("org/base", "miner/repo", SPEC, tmp_path, None)
        assert downloads == []

    def test_no_gguf_file_is_invalid(self, tmp_path, monkeypatch) -> None:
        self._hub(monkeypatch, b"x")

        def none(repo, token):
            raise StructuralMismatch("expected one top-level .gguf file, found 0: []")

        monkeypatch.setattr(quant_llamacpp, "find_gguf_upload", none)

        with pytest.raises(GgufSubmissionInvalid, match="structural: expected one top-level"):
            quant_llamacpp.fetch_gguf_file("org/base", "miner/repo", SPEC, tmp_path, None)

    def test_a_hub_failure_or_an_unsupported_base_is_not_the_miners(self, tmp_path, monkeypatch) -> None:
        self._hub(monkeypatch, gguf_file_bytes(_metadata(), _honest_tensors()))

        def hub_down(repo, filename, revision, local_dir, token):
            raise OSError("hub down")

        monkeypatch.setattr(quant_llamacpp, "hf_hub_download", hub_down)
        with pytest.raises(OSError, match="hub down"):
            quant_llamacpp.fetch_gguf_file("org/base", "miner/repo", SPEC, tmp_path, None)

        monkeypatch.setattr(quant_llamacpp, "fetch_model_config", lambda repo, token: {**BASE_CONFIG, "num_local_experts": 8})
        with pytest.raises(ValueError, match="experts"):
            quant_llamacpp.fetch_gguf_file("org/base", "miner/repo", SPEC, tmp_path, None)

    def test_the_result_records_the_stored_type_of_every_quantised_tensor(self, tmp_path) -> None:
        path = tmp_path / "model.gguf"
        path.write_bytes(gguf_file_bytes(_metadata(), _honest_tensors()))

        stored = quant_llamacpp.quantised_tensor_types(path)

        assert stored == expected_tensor_types("Q4_K_M", as_gguf_tensors(decoder_tensors(N_LAYER, N_EMBD, N_FF, N_VOCAB)), MODEL)
        assert "output_norm.weight" not in stored


# ---- The llama.cpp engine ----


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits.astype(np.float64) - logits.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


class _FakeLlama:
    """Stands in for llama_cpp.Llama: eval fills scores with a fixed pattern per position."""

    instances: list["_FakeLlama"] = []
    N_VOCAB = 11

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.scores = np.zeros((kwargs["n_ctx"], self.N_VOCAB), dtype=np.float32)
        self.evaluated: list[list[int]] = []
        self.resets = 0
        _FakeLlama.instances.append(self)

    def n_vocab(self) -> int:
        return self.N_VOCAB

    def reset(self) -> None:
        self.resets += 1
        self.scores[:] = 0

    def eval(self, tokens) -> None:
        self.evaluated.append(list(tokens))
        rng = np.random.default_rng(sum(tokens))
        self.scores[: len(tokens)] = rng.normal(size=(len(tokens), self.N_VOCAB)).astype(np.float32)


@pytest.fixture
def fake_llama_cpp(monkeypatch):
    module = types.ModuleType("llama_cpp")
    module.Llama = _FakeLlama
    module.llama_supports_gpu_offload = lambda: True
    module.llama_print_system_info = lambda: b"CUDA : ARCHS = 900 | "
    module.llama_log_callback = lambda function: function
    module.llama_log_set = lambda callback, user_data: setattr(module, "log", callback)
    monkeypatch.setattr(quant_llamacpp, "_LLAMA_LOG_CALLBACK", None)
    monkeypatch.setattr(quant_llamacpp, "_GPU_FAULT_MIRROR", None)
    _FakeLlama.instances = []
    monkeypatch.setitem(sys.modules, "llama_cpp", module)
    # No GPU here: the engine's GPU logprobs are the CPU reference, which TestLogprobsOnGpu holds them to.
    monkeypatch.setattr(
        quant_llamacpp,
        "logprobs_of_next_tokens_on_gpu",
        lambda logits, tokens, rows_per_step: logprobs_of_next_tokens(logits, tokens, rows_per_step),
    )
    return module


class TestLogprobs:
    def test_each_row_gives_the_logprob_of_the_next_token(self) -> None:
        rng = np.random.default_rng(0)
        logits = rng.normal(size=(6, 9)).astype(np.float32) * 5
        tokens = [3, 1, 4, 1, 5, 8]

        logprobs = logprobs_of_next_tokens(logits, tokens, rows_per_step=64)

        reference = _log_softmax(logits)
        assert logprobs == pytest.approx([reference[t, tokens[t + 1]] for t in range(5)], abs=1e-12)

    @pytest.mark.parametrize("rows_per_step", [1, 2, 5, 100])
    def test_the_step_size_does_not_change_the_result(self, rows_per_step) -> None:
        rng = np.random.default_rng(1)
        logits = rng.normal(size=(7, 13)).astype(np.float32)
        tokens = [int(token) for token in rng.integers(0, 13, size=7)]

        assert logprobs_of_next_tokens(logits, tokens, rows_per_step) == logprobs_of_next_tokens(logits, tokens, 64)

    def test_huge_logits_do_not_overflow(self) -> None:
        logits = np.array([[1e4, 0.0, -1e4], [0.0, 0.0, 0.0]], dtype=np.float32)

        logprobs = logprobs_of_next_tokens(logits, [0, 0], rows_per_step=64)

        assert logprobs == pytest.approx([0.0])

    def test_a_single_token_row_has_nothing_to_score(self) -> None:
        assert logprobs_of_next_tokens(np.zeros((1, 4), dtype=np.float32), [2], 64) == []


class TestLogprobsOnGpu:
    """The torch version against the numpy reference, on CUDA when there is one, else on the CPU."""

    @pytest.fixture
    def device(self) -> str:
        torch = pytest.importorskip("torch", reason="the GPU logprobs need torch")
        return "cuda" if torch.cuda.is_available() else "cpu"

    @pytest.mark.parametrize("rows_per_step", [1, 3, 256])
    def test_it_matches_the_cpu_reference(self, device, rows_per_step) -> None:
        rng = np.random.default_rng(2)
        logits = rng.normal(size=(9, 31)).astype(np.float32) * 8
        tokens = [int(token) for token in rng.integers(0, 31, size=9)]

        on_gpu = quant_llamacpp.logprobs_of_next_tokens_on_gpu(logits, tokens, rows_per_step, device=device)

        assert on_gpu == pytest.approx(logprobs_of_next_tokens(logits, tokens, 64), abs=1e-12)

    def test_huge_logits_do_not_overflow(self, device) -> None:
        logits = np.array([[1e4, 0.0, -1e4], [0.0, 0.0, 0.0]], dtype=np.float32)

        assert quant_llamacpp.logprobs_of_next_tokens_on_gpu(logits, [0, 0], 64, device=device) == pytest.approx([0.0])

    def test_a_single_token_row_has_nothing_to_score(self, device) -> None:
        logits = np.zeros((1, 4), dtype=np.float32)

        assert quant_llamacpp.logprobs_of_next_tokens_on_gpu(logits, [2], 64, device=device) == []


class TestEngine:
    def test_the_file_is_loaded_fully_on_the_gpu_with_the_pinned_batch(self, fake_llama_cpp) -> None:
        quant_llamacpp.LlamaCppPromptLogprobEngine("/tmp/model.gguf", max_prompt_len=2048)

        assert _FakeLlama.instances[0].kwargs == {
            "model_path": "/tmp/model.gguf",
            "n_gpu_layers": -1,
            "n_ctx": 2048,
            "n_batch": vcst.QUANT_LLAMACPP_N_BATCH,
            "n_ubatch": vcst.QUANT_LLAMACPP_N_BATCH,
            "seed": vcst.QUANT_LLAMACPP_SEED,
            "logits_all": True,
            "verbose": False,
        }

    def _failing_load(self, fake_llama_cpp, *log_lines: bytes) -> None:
        def failing(**kwargs):
            for line in log_lines:
                fake_llama_cpp.log(2, line, None)
            raise ValueError(f"Failed to load model from file: {kwargs['model_path']}")

        fake_llama_cpp.Llama = failing

    def test_a_gpu_fault_while_loading_is_not_the_miners(self, fake_llama_cpp) -> None:
        self._failing_load(
            fake_llama_cpp,
            b"llama_model_load: loading model\n",
            b"ggml_backend_cuda_buffer_type_alloc_buffer: allocating 9000.00 MiB on device 0: cudaMalloc failed: out of memory\n",
        )

        with pytest.raises(LlamaCppGpuFault, match="cudaMalloc failed: out of memory") as raised:
            quant_llamacpp.LlamaCppPromptLogprobEngine("/tmp/model.gguf", max_prompt_len=8)
        assert is_infra_error(raised.value)

    def test_any_other_failed_load_is_the_files_with_llama_cpps_log_in_the_reason(self, fake_llama_cpp) -> None:
        self._failing_load(fake_llama_cpp, b"llama_model_load: error loading model: missing tensor 'output_norm'\n")

        with pytest.raises(ValueError, match="missing tensor 'output_norm'") as raised:
            quant_llamacpp.LlamaCppPromptLogprobEngine("/tmp/model.gguf", max_prompt_len=8)
        assert not is_infra_error(raised.value)

    @pytest.mark.parametrize(
        "line",
        [
            b"llama_model_loader: - kv   1:                               general.name str              = out of memory\n",
            b"llama_model_load: error loading model: unknown pre-tokenizer type: 'cublas'\n",
            b"llama_model_load: error loading model: unable to allocate CUDA0 buffer for 'cuda error'\n",
            b"load: ggml_cuda out of memory\n",
        ],
    )
    def test_text_from_the_file_never_makes_a_failed_load_a_gpu_fault(self, fake_llama_cpp, line) -> None:
        self._failing_load(fake_llama_cpp, b"llama_model_loader: loaded meta data\n", line)

        with pytest.raises(ValueError) as raised:
            quant_llamacpp.LlamaCppPromptLogprobEngine("/tmp/model.gguf", max_prompt_len=8)
        assert not isinstance(raised.value, LlamaCppGpuFault) and not is_infra_error(raised.value)

    @pytest.mark.parametrize(
        "line",
        [
            b"llama_model_load: error loading model: unable to allocate CUDA0 buffer\n",
            b"ggml_gallocr_reserve_n: failed to allocate CUDA0 buffer of size 2147483648\n",
            b"llama_kv_cache: failed to allocate buffer for kv cache\n",
            b"CUDA error: out of memory\n",
        ],
    )
    def test_a_gpu_fault_message_from_llama_cpp_itself_is_ours(self, fake_llama_cpp, line) -> None:
        self._failing_load(fake_llama_cpp, line)

        with pytest.raises(LlamaCppGpuFault):
            quant_llamacpp.LlamaCppPromptLogprobEngine("/tmp/model.gguf", max_prompt_len=8)

    def test_the_log_of_an_earlier_load_never_blames_the_next(self, fake_llama_cpp) -> None:
        self._failing_load(fake_llama_cpp, b"llama_model_load: error loading model: unable to allocate CUDA0 buffer\n")
        with pytest.raises(LlamaCppGpuFault):
            quant_llamacpp.LlamaCppPromptLogprobEngine("/tmp/a.gguf", max_prompt_len=8)
        self._failing_load(fake_llama_cpp, b"error loading model: bad tensor data\n")

        with pytest.raises(ValueError) as raised:
            quant_llamacpp.LlamaCppPromptLogprobEngine("/tmp/b.gguf", max_prompt_len=8)
        assert not isinstance(raised.value, LlamaCppGpuFault) and "out of memory" not in str(raised.value)

    def test_a_build_that_cannot_offload_is_not_the_miners(self, fake_llama_cpp) -> None:
        quant_llamacpp.require_gpu_offload()
        fake_llama_cpp.llama_supports_gpu_offload = lambda: False

        with pytest.raises(LlamaCppUnavailable):
            quant_llamacpp.require_gpu_offload()

    def test_a_row_is_evaluated_alone_as_its_token_ids(self, fake_llama_cpp) -> None:
        engine = quant_llamacpp.LlamaCppPromptLogprobEngine("/tmp/model.gguf", max_prompt_len=8)
        llama = _FakeLlama.instances[0]

        first = engine.prompt_logprobs([1, 5, 6, 7])
        second = engine.prompt_logprobs([1, 9])

        assert llama.evaluated == [[1, 5, 6, 7], [1, 9]] and llama.resets == 2
        assert first[0] is None and len(first) == 4 and second[0] is None and len(second) == 2
        rng = np.random.default_rng(19)
        reference = _log_softmax(rng.normal(size=(4, 11)).astype(np.float32))
        assert first[1:] == pytest.approx([reference[0, 5], reference[1, 6], reference[2, 7]], abs=1e-12)

    def _failing_eval(self, fake_llama_cpp, engine, *log_lines: bytes) -> None:
        def failing(tokens) -> None:
            for line in log_lines:
                fake_llama_cpp.log(2, line, None)
            raise RuntimeError("llama_decode returned -3")

        _FakeLlama.instances[0].eval = failing

    def test_a_gpu_fault_while_evaluating_a_row_is_not_the_miners(self, fake_llama_cpp) -> None:
        engine = quant_llamacpp.LlamaCppPromptLogprobEngine("/tmp/model.gguf", max_prompt_len=8)
        self._failing_eval(fake_llama_cpp, engine, b"CUDA error: an illegal memory access was encountered\n")

        with pytest.raises(LlamaCppGpuFault, match="illegal memory access") as raised:
            engine.prompt_logprobs([1, 5, 6])
        assert is_infra_error(raised.value)

    def test_any_other_failed_row_is_a_scoring_error_not_a_retry(self, fake_llama_cpp) -> None:
        engine = quant_llamacpp.LlamaCppPromptLogprobEngine("/tmp/model.gguf", max_prompt_len=8)
        self._failing_eval(fake_llama_cpp, engine, b"llama_decode: failed to decode, ret = -3\n")

        with pytest.raises(QuantScoringError, match="llama_decode returned -3") as raised:
            engine.prompt_logprobs([1, 5, 6])
        assert not is_infra_error(raised.value) and not isinstance(raised.value, LlamaCppGpuFault)

    def test_it_scores_like_any_engine(self, fake_llama_cpp) -> None:
        engine = quant_llamacpp.LlamaCppPromptLogprobEngine("/tmp/model.gguf", max_prompt_len=8)
        examples = [
            QuantEvalExample(input_ids=[1, 5, 6, 7], labels=[-100, -100, 6, 7]),
            QuantEvalExample(input_ids=[1, 9, 2], labels=[1, 9, 2]),
        ]

        score = score_examples(engine, examples)

        assert score.n_examples == 2 and np.isfinite(score.eval_loss)
        assert score.eval_loss == pytest.approx(sum(score.per_example_losses) / 2)

    def test_a_token_outside_the_files_vocabulary_is_a_scored_fail(self, fake_llama_cpp) -> None:
        engine = quant_llamacpp.LlamaCppPromptLogprobEngine("/tmp/model.gguf", max_prompt_len=8)

        with pytest.raises(QuantScoringError, match="outside the file's vocabulary of 11"):
            engine.prompt_logprobs([1, 11])
        assert _FakeLlama.instances[0].evaluated == []


# ---- The evaluator's dispatch ----


@pytest.fixture
def results_file(monkeypatch, tmp_path):
    monkeypatch.setattr(quant, "CONTAINER_EVAL_RESULTS_PATH", str(tmp_path / "evaluation_results.json"))


class TestEvaluatorDispatch:
    def test_gguf_is_scored_in_llama_cpp_and_prepared_by_the_evaluator(self) -> None:
        assert vcst.QUANT_LLAMACPP_KINDS == {QuantKind.GGUF}
        assert not vcst.QUANT_LLAMACPP_KINDS & vcst.QUANT_DECODED_KINDS
        assert set(quant.LOCAL_DECODERS) == vcst.QUANT_DECODED_KINDS | vcst.QUANT_LLAMACPP_KINDS

    def test_the_fetch_turns_an_invalid_upload_into_not_decodable(self, monkeypatch, tmp_path) -> None:
        def fetch(original_model, repo, spec, dest, token):
            assert (original_model, repo, spec, dest) == ("org/base", "miner/repo", SPEC, tmp_path)
            raise GgufSubmissionInvalid("structural: no")

        monkeypatch.setattr(quant_llamacpp, "fetch_gguf_file", fetch)

        with pytest.raises(quant.SubmissionNotDecodable, match="structural: no"):
            quant._fetch_gguf("org/base", "miner/repo", SPEC, tmp_path)

    def test_any_other_failure_is_an_evaluation_error(self, monkeypatch, results_file) -> None:
        def fetch(original_model, repo, spec, workdir):
            raise StructuralCheckUnavailable("hub down")

        monkeypatch.setitem(quant.LOCAL_DECODERS, QuantKind.GGUF, fetch)

        assert quant._decode_for_repo("org/base", "miner/repo", SPEC, None) is None
        assert EVALUATION_ERROR_RESULT_KEY in quant.load_results()["miner/repo"]

    def test_main_fetches_each_gguf_repo_scores_the_file_and_frees_it(self, monkeypatch, results_file, tmp_path) -> None:
        runs = []

        def fetch(original_model, repo, spec, workdir):
            if repo == "miner/bad":
                raise quant.SubmissionNotDecodable("structural: bad")
            (workdir / "model.gguf").write_bytes(b"GGUF")
            return str(workdir / "model.gguf")

        monkeypatch.setitem(quant.LOCAL_DECODERS, QuantKind.GGUF, fetch)
        monkeypatch.setattr(quant, "_run_single", lambda args: runs.append((args, Path(args.model_path).exists())))
        monkeypatch.setattr(quant, "_checked_gpu", lambda allowed: None)
        monkeypatch.setenv("DATASET", str(tmp_path / "test.jsonl"))
        monkeypatch.setenv("ORIGINAL_MODEL", "org/base")
        monkeypatch.setenv("MODELS", "miner/good,miner/bad")
        monkeypatch.setenv("QUANT_SPEC", SPEC.model_dump_json())
        monkeypatch.setenv("QUANT_FORMAT", QuantGgufFormat.GGUF_Q4_K_M.value)

        quant.main()

        assert [(args.repo, args.quant_spec, args.quant_format, existed) for args, existed in runs] == [
            ("miner/good", SPEC, QuantGgufFormat.GGUF_Q4_K_M, True)
        ]
        assert runs[0][0].model_path.endswith("/model.gguf") and not Path(runs[0][0].model_path).parent.exists()
        assert quant.load_results()["miner/bad"]["quant_failure"] == "structural: bad"

    def test_the_bf16_reference_of_a_gguf_task_is_scored_as_on_every_task(self, monkeypatch, results_file, tmp_path) -> None:
        runs = []

        def fetch(original_model, repo, spec, workdir):
            return str(workdir / "model.gguf")

        monkeypatch.setitem(quant.LOCAL_DECODERS, QuantKind.GGUF, fetch)
        monkeypatch.setattr(quant, "_run_single", lambda args: runs.append(args))
        monkeypatch.setattr(quant, "_checked_gpu", lambda allowed: type("Gpu", (), {"reference_key": "h100-sxm"})())
        monkeypatch.setattr(quant, "QuantEvaluationArgs", lambda **kwargs: types.SimpleNamespace(**kwargs))
        monkeypatch.setenv("DATASET", str(tmp_path / "test.jsonl"))
        monkeypatch.setenv("ORIGINAL_MODEL", "org/base")
        monkeypatch.setenv("MODELS", "miner/repo")
        monkeypatch.setenv("QUANT_SPEC", SPEC.model_dump_json())
        monkeypatch.setenv("QUANT_REFERENCE_MODEL", "org/base")

        quant.main()

        reference, submission = runs
        assert reference.repo == "org/base" and reference.result_key == vcst.QUANT_REFERENCE_RESULT_KEY
        # No spec and no path: the reference loads from the hub in vLLM.
        assert not hasattr(reference, "quant_spec") and not hasattr(reference, "model_path")
        assert submission.repo == "miner/repo" and submission.quant_spec == SPEC

    @pytest.mark.parametrize("quant_format", [QuantFormat.W3A16_ASYM_G128, QuantMixedFormat.MIXED_3_0])
    def test_main_fetches_nothing_for_the_kinds_vllm_loads(self, monkeypatch, results_file, tmp_path, quant_format) -> None:
        runs = []
        monkeypatch.setitem(quant.LOCAL_DECODERS, QuantKind.GGUF, lambda *args: pytest.fail("fetched"))
        monkeypatch.setattr(quant, "_run_single", lambda args: runs.append(args))
        monkeypatch.setattr(quant, "_checked_gpu", lambda allowed: None)
        monkeypatch.setenv("DATASET", str(tmp_path / "test.jsonl"))
        monkeypatch.setenv("ORIGINAL_MODEL", "org/base")
        monkeypatch.setenv("MODELS", "miner/repo")
        monkeypatch.setenv("QUANT_SPEC", quant_format.spec().model_dump_json())

        quant.main()

        assert [(args.repo, args.model_path) for args in runs] == [("miner/repo", None)]


class _RecordingEngine:
    def __init__(self) -> None:
        self.prompts: list[list[int]] = []

    def prompt_logprobs(self, token_ids: list[int]) -> list[float | None]:
        self.prompts.append(list(token_ids))
        return [None] + [-0.001 * token for token in token_ids[1:]]


class TestScoringOfTheFile:
    """A GGUF repo is scored by evaluate_repo on its file, with no spec: the rows and the loss of every other task."""

    BOS = 1
    GENERAL_ROW = QuantEvalExample(input_ids=[BOS, *range(100, 2147)], labels=[BOS, *range(100, 2147)])
    INSTRUCT_ROW = QuantEvalExample(input_ids=[BOS, 5, 6, 7, 2], labels=[-100, -100, 6, 7, 2])

    def _evaluate(self, engine_factory, **kwargs) -> dict:
        return quant.evaluate_repo(
            repo="miner/repo",
            examples=[self.GENERAL_ROW, self.INSTRUCT_ROW],
            engine_factory=engine_factory,
            layer_check=lambda _engine: {"blk.0.attn_q.weight": "Q4_K"},
            **kwargs,
        )

    def test_the_file_is_scored_on_the_same_rows_with_the_same_loss_as_any_model(self) -> None:
        engine, loaded = _RecordingEngine(), []

        def factory(path):
            loaded.append(path)
            return engine

        result = self._evaluate(factory, model_path="/tmp/w/model.gguf", engine_name="llama.cpp")

        assert loaded == ["/tmp/w/model.gguf"]
        assert engine.prompts == [self.GENERAL_ROW.input_ids, self.INSTRUCT_ROW.input_ids]
        expected = score_examples(_RecordingEngine(), [self.GENERAL_ROW, self.INSTRUCT_ROW])
        assert result["eval_loss"] == expected.eval_loss and result["per_example_losses"] == expected.per_example_losses
        assert result["eval_set_fingerprint"] == expected.eval_set_fingerprint
        assert result["kernel_classes"] == {"blk.0.attn_q.weight": "Q4_K"}

    def test_a_file_llama_cpp_refuses_is_a_scored_fail_naming_the_engine(self) -> None:
        def factory(path):
            raise ValueError("Failed to load model from file: /tmp/w/model.gguf")

        result = self._evaluate(factory, model_path="/tmp/w/model.gguf", engine_name="llama.cpp")

        assert result["eval_loss"] is None
        assert result["quant_failure"].startswith("model failed to load in llama.cpp: Failed to load model")

    def test_a_gpu_fault_while_loading_the_file_is_an_evaluation_error(self) -> None:
        def factory(path):
            raise LlamaCppGpuFault("llama.cpp hit a GPU fault loading /tmp/w/model.gguf: cudaMalloc failed: out of memory")

        result = self._evaluate(factory, model_path="/tmp/w/model.gguf", engine_name="llama.cpp")

        assert EVALUATION_ERROR_RESULT_KEY in result and "quant_failure" not in result

    def test_the_default_engine_name_is_unchanged(self) -> None:
        def factory(path):
            raise ValueError("no")

        assert self._evaluate(factory)["quant_failure"] == "model failed to load in vLLM: no"


class TestPrecheckDispatch:
    async def test_a_gguf_task_is_held_to_the_gguf_check_before_any_gpu(self, monkeypatch) -> None:
        from core.models.payload_models import DockerEvaluationResults
        from core.models.payload_models import EvaluationResultText
        from tests.validator.scoring.test_quant_structural_precheck import _evaluate
        from tests.validator.scoring.test_quant_structural_precheck import _fixed_task
        from validator.scoring import tasks as scoring_tasks

        sent: list[dict] = []
        bases: list[str] = []

        async def fake_run(**kwargs):
            sent.append(kwargs)
            results = {repo: EvaluationResultText(is_finetune=True, eval_loss=1.5) for repo in kwargs["models"]}
            return DockerEvaluationResults(results=results, base_model_params_count=1)

        async def fake_base(model, *, decoded=False):
            assert decoded is False  # a plain GGUF task runs the file in llama.cpp
            bases.append(model)
            return BASE

        async def fake_failure(repo, expected, spec):
            assert expected is BASE and spec == SPEC
            return "structural: 3 tensors are not the gguf-Q4_K_M layout" if repo == "org/wrong" else None

        monkeypatch.setattr(scoring_tasks, "run_evaluation_basilica_quant", fake_run)
        monkeypatch.setattr(scoring_tasks, "expected_gguf_base_for", fake_base)
        monkeypatch.setattr(scoring_tasks, "gguf_submission_failure", fake_failure)
        for other in (
            "expected_tensor_set_for",
            "fixed_submission_failure",
            "mixed_submission_failure",
            "mlx_submission_failure",
        ):
            monkeypatch.setattr(scoring_tasks, other, AsyncMock(side_effect=AssertionError(other)))

        results = await _evaluate(_fixed_task(quant_spec=SPEC), ["org/right", "org/wrong"])

        assert results["org/wrong"].quant_failure == "structural: 3 tensors are not the gguf-Q4_K_M layout"
        assert len(bases) == 1
        assert [call["models"] for call in sent] == [["org/right"]]
        assert sent[0]["quant_spec"] == SPEC and sent[0]["quant_format"] == QuantGgufFormat.GGUF_Q4_K_M

    def test_every_fixed_track_kind_has_a_precheck(self) -> None:
        from validator.scoring import tasks as scoring_tasks

        assert set(scoring_tasks._STRUCTURAL_CHECKS) == set(QuantKind) - {QuantKind.FREE}

    @pytest.mark.parametrize("affine", [False, True])
    async def test_the_affine_task_holds_the_file_to_the_decoded_layout(self, monkeypatch, affine) -> None:
        from tests.validator.scoring.test_affine_quant_scoring import _fixed_task as affine_task
        from tests.validator.scoring.test_quant_structural_precheck import _fixed_task
        from validator.scoring import tasks as scoring_tasks

        seen = []

        async def fake_base(model, *, decoded=False):
            seen.append((model, decoded))
            return BASE

        monkeypatch.setattr(scoring_tasks, "expected_gguf_base_for", fake_base)
        task = (affine_task() if affine else _fixed_task()).model_copy(update={"quant_spec": SPEC})

        assert await scoring_tasks._STRUCTURAL_CHECKS[QuantKind.GGUF].expected("org/base", task) is BASE
        assert seen == [("org/base", affine)]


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
    dataset = tmp_path / "test.jsonl"
    dataset.write_text(json.dumps({"input_ids": [1, 2, 3], "labels": [-100, 2, 3]}) + "\n")
    yield module, str(dataset)
    for name in SCORER_MODULES:
        sys.modules.pop(name, None)


class TestSingleRepoRun:
    def _args(self, dataset: str, **overrides) -> quant.QuantEvaluationArgs:
        fields = {
            "dataset": dataset,
            "original_model": "org/base",
            "repo": "miner/repo",
            "quant_spec": SPEC,
            "quant_format": QuantGgufFormat.GGUF_Q4_K_M,
            "model_path": "/tmp/w/model.gguf",
        }
        return quant.QuantEvaluationArgs(**{**fields, **overrides})

    def test_a_gguf_repo_is_scored_from_its_file_in_llama_cpp(self, single_quant, monkeypatch, fake_llama_cpp, tmp_path) -> None:
        module, dataset = single_quant
        gguf = tmp_path / "model.gguf"
        gguf.write_bytes(gguf_file_bytes(_metadata(), _honest_tensors()))
        monkeypatch.setattr(module, "disable_humming_stream_k", lambda: pytest.fail("vLLM was prepared for a GGUF repo"))
        monkeypatch.setattr(module, "expected_kernels_for", lambda spec: pytest.fail("no vLLM kernels are expected of a GGUF"))
        monkeypatch.setattr(module, "VllmPromptLogprobEngine", lambda *args: pytest.fail("loaded in vLLM"))

        module.run(self._args(dataset, model_path=str(gguf)))

        result = quant.load_results()["miner/repo"]
        llama = _FakeLlama.instances[0]
        assert llama.kwargs["model_path"] == str(gguf) and llama.kwargs["n_ctx"] == 3
        assert llama.evaluated == [[1, 2, 3]]
        assert np.isfinite(result["eval_loss"]) and result["kernel_classes"]["blk.0.attn_v.weight"] == "Q6_K"

    def test_no_config_or_kernel_check_is_made_and_the_engine_is_named(self, single_quant, monkeypatch, fake_llama_cpp) -> None:
        module, dataset = single_quant
        calls = []
        monkeypatch.setattr(
            module, "evaluate_repo", lambda **kwargs: calls.append(kwargs) or {"is_finetune": True, "eval_loss": 1.0}
        )

        module.run(self._args(dataset))

        assert calls[0]["quant_spec"] is None and calls[0]["model_path"] == "/tmp/w/model.gguf"
        assert calls[0]["engine_name"] == "llama.cpp"

    def test_a_container_that_cannot_offload_is_an_evaluation_error(self, single_quant, monkeypatch, fake_llama_cpp) -> None:
        module, dataset = single_quant
        fake_llama_cpp.llama_supports_gpu_offload = lambda: False

        module.run(self._args(dataset))

        result = quant.load_results()["miner/repo"]
        assert "quant_failure" not in result and EVALUATION_ERROR_RESULT_KEY in result

    def test_a_gguf_repo_without_its_file_is_an_evaluation_error(self, single_quant, monkeypatch, fake_llama_cpp) -> None:
        module, dataset = single_quant
        monkeypatch.setattr(module, "evaluate_repo", lambda **kwargs: pytest.fail("scored without the checked file"))

        module.run(self._args(dataset, model_path=None))

        assert EVALUATION_ERROR_RESULT_KEY in quant.load_results()["miner/repo"]

    def test_the_bf16_reference_of_a_gguf_task_is_scored_in_vllm(self, single_quant, monkeypatch) -> None:
        module, dataset = single_quant
        calls = []
        monkeypatch.setattr(module, "disable_humming_stream_k", lambda: calls.append("vllm prepared"))
        monkeypatch.setattr(module, "evaluate_repo", lambda **kwargs: calls.append(kwargs["engine_name"]) or {"eval_loss": 1.0})

        module.run(quant.QuantEvaluationArgs(dataset=dataset, original_model="org/base", repo="org/base"))

        assert calls == ["vllm prepared", "vLLM"]


class TestCrashedSubprocess:
    """A llama.cpp subprocess that dies without writing a result: the file's scored fail when llama.cpp gave up on it
    (SIGABRT, SIGSEGV) with no GPU fault logged; otherwise an evaluation error."""

    GPU_FAULT = b"CUDA error: an illegal memory access was encountered\n"
    # What the child writes just before it hands the file to llama.cpp (mark_file_load_started).
    LOAD_STARTED = f"open(args['gpu_fault_log'], 'a').write({vcst.QUANT_LLAMACPP_FILE_LOAD_STARTED + chr(10)!r})\n"

    def _args(self, quant_format=QuantGgufFormat.GGUF_Q4_K_M) -> quant.QuantEvaluationArgs:
        return quant.QuantEvaluationArgs(
            dataset="/tmp/test.jsonl",
            original_model="org/base",
            repo="miner/repo",
            quant_spec=quant_format.spec(),
            quant_format=quant_format,
            model_path="/tmp/w/model.gguf",
        )

    def _child(self, monkeypatch, code: str) -> list[quant.QuantEvaluationArgs]:
        """Run code in a real python subprocess in place of single_quant; it sees the args as `args`."""
        seen = []
        real_run = subprocess.run

        def run(command, check):
            args = quant.QuantEvaluationArgs.model_validate_json(command[-1])
            seen.append(args)
            script = f"import json, os, signal\nargs = json.loads({command[-1]!r})\n{code}"
            return real_run([sys.executable, "-I", "-c", script], check=check)

        monkeypatch.setattr(quant.subprocess, "run", run)
        return seen

    @pytest.mark.parametrize("signum", [signal.SIGABRT, signal.SIGSEGV])
    def test_llama_cpp_giving_up_on_the_file_is_its_scored_fail(self, monkeypatch, results_file, signum) -> None:
        seen = self._child(monkeypatch, f"{self.LOAD_STARTED}os.kill(os.getpid(), {int(signum)})")

        quant._run_single(self._args())

        result = quant.load_results()["miner/repo"]
        assert result["eval_loss"] is None
        assert result["quant_failure"] == f"llama.cpp aborted while loading or scoring the file ({signum.name})"
        assert seen[0].gpu_fault_log and not Path(seen[0].gpu_fault_log).exists()

    def test_an_abort_after_a_gpu_fault_is_an_evaluation_error(self, monkeypatch, results_file, fake_llama_cpp) -> None:
        # The child mirrors through quant_llamacpp as single_quant does, then aborts as ggml_cuda_error does.
        def run(command, check):
            args = quant.QuantEvaluationArgs.model_validate_json(command[-1])
            quant_llamacpp.mirror_gpu_faults_to(Path(args.gpu_fault_log))
            quant_llamacpp._capture_llama_log()
            fake_llama_cpp.log(4, b"llama_model_loader: loaded meta data\n", None)
            fake_llama_cpp.log(4, self.GPU_FAULT, None)
            raise subprocess.CalledProcessError(-signal.SIGABRT, command)

        monkeypatch.setattr(quant.subprocess, "run", run)

        quant._run_single(self._args())

        result = quant.load_results()["miner/repo"]
        assert "quant_failure" not in result
        assert "illegal memory access" in result[EVALUATION_ERROR_RESULT_KEY]
        assert "loaded meta data" not in result[EVALUATION_ERROR_RESULT_KEY]

    def test_a_gpu_fault_written_before_a_real_abort_is_read(self, monkeypatch, results_file) -> None:
        self._child(
            monkeypatch,
            f"open(args['gpu_fault_log'], 'a').write({self.GPU_FAULT.decode()!r})\nos.abort()",
        )

        quant._run_single(self._args())

        assert EVALUATION_ERROR_RESULT_KEY in quant.load_results()["miner/repo"]

    @pytest.mark.parametrize("signum", [signal.SIGABRT, signal.SIGSEGV])
    def test_a_crash_before_the_file_load_started_records_nothing(self, monkeypatch, results_file, signum) -> None:
        # CUDA start-up (require_gpu_offload) aborts before any file is opened: never the miner's fail.
        self._child(monkeypatch, f"os.kill(os.getpid(), {int(signum)})")

        quant._run_single(self._args())

        assert "miner/repo" not in quant.load_results()

    def test_a_gpu_fault_at_cuda_start_up_is_mirrored(self, fake_llama_cpp, tmp_path) -> None:
        # mirror_gpu_faults_to installs the log capture itself, before require_gpu_offload starts the CUDA backend.
        quant_llamacpp._LLAMA_LOG_CALLBACK = None
        mirror = tmp_path / "faults.log"
        quant_llamacpp.mirror_gpu_faults_to(mirror)

        fake_llama_cpp.log(2, self.GPU_FAULT, None)

        assert mirror.read_text() == self.GPU_FAULT.decode()

    def test_the_engine_marks_the_load_start_before_llama_cpp_opens_the_file(self, fake_llama_cpp, tmp_path) -> None:
        mirror = tmp_path / "faults.log"
        quant_llamacpp.mirror_gpu_faults_to(mirror)
        try:
            quant_llamacpp.LlamaCppPromptLogprobEngine(str(tmp_path / "model.gguf"), 64)
        except Exception:
            pass

        assert mirror.read_text().splitlines()[0] == vcst.QUANT_LLAMACPP_FILE_LOAD_STARTED

    def test_the_oom_killer_records_nothing_so_it_stays_an_evaluation_error(self, monkeypatch, results_file) -> None:
        self._child(monkeypatch, "os.kill(os.getpid(), signal.SIGKILL)")

        quant._run_single(self._args())

        assert "miner/repo" not in quant.load_results()

    def test_a_non_zero_exit_records_nothing(self, monkeypatch, results_file) -> None:
        self._child(monkeypatch, "raise SystemExit(1)")

        quant._run_single(self._args())

        assert "miner/repo" not in quant.load_results()

    def test_a_result_written_before_the_crash_is_kept(self, monkeypatch, results_file) -> None:
        quant.save_results({"miner/repo": {"is_finetune": True, "eval_loss": 1.5}})
        self._child(monkeypatch, f"{self.LOAD_STARTED}os.abort()")

        quant._run_single(self._args())

        assert quant.load_results()["miner/repo"] == {"is_finetune": True, "eval_loss": 1.5}

    @pytest.mark.parametrize("quant_format", [QuantFormat.W3A16_ASYM_G128, QuantMixedFormat.MIXED_3_0])
    def test_a_kind_vllm_scores_is_unchanged(self, monkeypatch, results_file, quant_format) -> None:
        seen = self._child(monkeypatch, "os.abort()")

        quant._run_single(self._args(quant_format))

        assert "miner/repo" not in quant.load_results()
        assert seen[0].gpu_fault_log is None

    def test_only_gpu_fault_messages_are_mirrored_as_they_are_logged(self, fake_llama_cpp, tmp_path) -> None:
        mirror = tmp_path / "faults.log"
        quant_llamacpp.mirror_gpu_faults_to(mirror)
        quant_llamacpp._capture_llama_log()

        fake_llama_cpp.log(2, b"llama_model_loader: - kv   1: general.name str = out of memory\n", None)
        assert not mirror.exists()
        fake_llama_cpp.log(2, self.GPU_FAULT, None)

        assert mirror.read_text() == self.GPU_FAULT.decode()

    def test_single_quant_mirrors_to_the_file_the_parent_names(self, single_quant, monkeypatch, fake_llama_cpp, tmp_path) -> None:
        module, dataset = single_quant
        monkeypatch.setattr(module, "evaluate_repo", lambda **kwargs: {"is_finetune": True, "eval_loss": 1.0})
        mirror = tmp_path / "faults.log"

        module.run(self._args().model_copy(update={"dataset": dataset, "gpu_fault_log": str(mirror)}))

        assert quant_llamacpp._GPU_FAULT_MIRROR == mirror


class TestPins:
    REQUIREMENTS = Path(__file__).resolve().parents[3] / "ops" / "docker" / "requirements" / "quant-evaluator-llama-cpp.txt"

    def test_the_image_builds_the_llama_cpp_release_the_type_rule_was_ported_from(self) -> None:
        pin = r"^llama-cpp-python==(\S+) --hash=sha256:[0-9a-f]{64}$"
        pins = re.findall(pin, self.REQUIREMENTS.read_text(), flags=re.MULTILINE)

        assert pins == [vcst.QUANT_LLAMA_CPP_PYTHON_VERSION]
        assert re.fullmatch(r"[0-9a-f]{40}", vcst.QUANT_LLAMA_CPP_COMMIT)

    def test_the_snapshots_are_that_commits(self) -> None:
        assert vcst.QUANT_LLAMA_CPP_COMMIT in (SNAPSHOTS / "README.md").read_text()

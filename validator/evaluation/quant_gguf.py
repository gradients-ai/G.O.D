"""GGUF layout check: a GGUF upload must be the input model in exactly one named llama.cpp file type.

A GGUF task (QuantGgufSpec: a file type such as Q4_K_M) takes one .gguf file. A file type is a fixed mixture of tensor
types: llama.cpp's llama-quantize gives every tensor a type from the file type, the tensor's name and position, and the
model's head counts (Q4_K_M stores most weights Q4_K and some Q6_K). This module holds an upload to that mixture:

- expected_tensor_types is llama.cpp's own rule (llama_tensor_get_type in src/llama-quant.cpp), ported for the build the
  evaluator scores with (QUANT_LLAMA_CPP_COMMIT) and run as llama-quantize runs it with an importance matrix and no type
  overrides. Every weight llama-quantize would quantise must have exactly the type the rule gives it; the tensors it
  leaves alone (1-D norms and biases) stay float. How the quantised values are chosen is the miner's business.
- The file's own metadata must describe the input model: the file type, the layer count, widths and head counts of the
  input model's config.json, a token embedding and a token list of the input model's vocabulary with no token twice, a
  tokenizer model a conversion writes (GGUF_TOKENIZER_MODELS), and no experts.
- The file is one unsplit GGUF v3 file with no bytes past its last tensor.

Which tensors the model has is not listed here: llama.cpp refuses a file whose tensors do not match its hyperparameters
when the evaluator loads it, and the hyperparameters are held to the input model.

Everything is read from the file's header (never weights): parse_gguf_header takes any reader, so the pre-check reads it
from the hub by HTTP range before a GPU is spent, and the evaluator repeats it on the file it downloaded. Stdlib +
huggingface_hub + pydantic only; no torch, no gguf package.
"""

import asyncio
import math
import re
import struct
from collections.abc import Callable
from enum import Enum

from huggingface_hub import HfApi
from huggingface_hub import hf_hub_url
from huggingface_hub.utils import build_hf_headers
from huggingface_hub.utils import get_session
from huggingface_hub.utils import hf_raise_for_status
from pydantic import BaseModel

import validator.evaluation.constants as vcst
from core.constants.credentials import HUGGINGFACE_TOKEN
from core.models.quant_models import QuantGgufSpec
from validator.evaluation.quant_structure import MAX_REPORTED_NAMES
from validator.evaluation.quant_structure import STRUCTURAL_FAILURE_MAX_CHARS
from validator.evaluation.quant_structure import StructuralCheckUnavailable
from validator.evaluation.quant_structure import StructuralMismatch
from validator.evaluation.quant_structure import fetch_model_config


GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_SUFFIX = ".gguf"
GGUF_DEFAULT_ALIGNMENT = 32
GGUF_MAX_DIMS = 4
# File names are passed to the hub download as patterns: nothing a glob could read as a wildcard.
GGUF_FILE_NAME = re.compile(r"[A-Za-z0-9._-]+")

KEY_ARCHITECTURE = "general.architecture"
KEY_FILE_TYPE = "general.file_type"
KEY_ALIGNMENT = "general.alignment"
KEY_SPLIT_COUNT = "split.count"
KEY_TOKENS = "tokenizer.ggml.tokens"
KEY_TOKENIZER_MODEL = "tokenizer.ggml.model"
# The tokenizer.ggml.model values convert_hf_to_gguf writes for a supported base (GGUF_ARCHITECTURES): "llama" for a
# SentencePiece tokenizer (Gemma 2 and 3, Llama 2, Mistral with tokenizer.model), "gpt2" for a byte-level BPE one (Qwen 2
# and 3, Llama 3, Mistral with tokenizer.json only). Any other value is a scored fail: some make llama.cpp abort the load
# ("rwkv" without a newline token, "none") instead of refusing it.
GGUF_TOKENIZER_MODELS = frozenset({"llama", "gpt2"})
TOKEN_EMBD = "token_embd.weight"
OUTPUT_WEIGHT = "output.weight"
LM_HEAD_WEIGHT = "lm_head.weight"
# Architectures whose convert_hf_to_gguf.py never writes output.weight for a tied model (conversion/gemma.py).
CONVERTER_DROPS_OUTPUT_HEAD = frozenset({"gemma2", "gemma3"})

# GGUF metadata value types (gguf.h): the fixed-width ones by struct format, then string and array.
_SCALAR_FORMATS: dict[int, str] = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}
_STRING_TYPE = 8
_INT32_TYPE = 5
_BOOL_TYPE = 7
_ARRAY_TYPE = 9

# ggml tensor types (ggml.h): id -> (name, values per block, bytes per block). Only these may appear in an upload.
GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    30: ("BF16", 1, 2),
}
_BLOCK_VALUES: dict[str, int] = {name: values for name, values, _ in GGML_TYPES.values()}
FLOAT_TYPES = frozenset({"F32", "F16", "BF16"})

# general.file_type of each file type a task can be set with (llama.h LLAMA_FTYPE_*), and the tensor type most weights
# take (llama_ftype_get_default_type).
GGUF_FILE_TYPE_IDS: dict[str, int] = {
    "Q2_K": 10,
    "Q3_K_M": 12,
    "Q4_K_M": 15,
    "IQ2_XXS": 19,
    "IQ2_XS": 20,
    "IQ3_XS": 22,
    "IQ3_XXS": 23,
    "IQ3_S": 26,
    "IQ3_M": 27,
    "IQ2_S": 28,
    "IQ2_M": 29,
    "IQ4_XS": 30,
}
GGUF_DEFAULT_TENSOR_TYPES: dict[str, str] = {
    "Q2_K": "Q2_K",
    "Q3_K_M": "Q3_K",
    "Q4_K_M": "Q4_K",
    "IQ2_XXS": "IQ2_XXS",
    "IQ2_XS": "IQ2_XS",
    "IQ2_S": "IQ2_XS",
    "IQ2_M": "IQ2_S",
    "IQ3_XXS": "IQ3_XXS",
    "IQ3_XS": "IQ3_S",
    "IQ3_S": "IQ3_S",
    "IQ3_M": "IQ3_S",
    "IQ4_XS": "IQ4_XS",
}
_IQ2_FAMILY = frozenset({"IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M"})

# Architectures llama-quantize treats specially at QUANT_LLAMA_CPP_COMMIT (their own exclusions or type bumps). The rule
# below is the generic one, so a file of one of these is not held to it: such a base is unsupported.
SPECIAL_ARCHITECTURES = frozenset(
    {
        "falcon",
        "glm5-next",
        "inkling2",
        "inkling2-loop",
        "kimi-k31",
        "limite",
        "metis16",
        "muse-spark",
        "vllm-decision2",
        "xing4_0",
        "zaya1",
    }
)
# Name fragments of 2-D tensors llama-quantize never quantises, whatever the architecture (tensor_allows_quantization).
_NEVER_QUANTISED_FRAGMENTS = (
    "_norm.weight",
    "ffn_gate_inp.weight",
    "ffn_gate_tid2eid.weight",
    "engram_gate.weight",
    "altup",
    "laurel",
    "per_layer_model_proj",
    "ssm_conv1d",
    "shortconv.conv.weight",
    "conv2d_spatial.weight",
    "conv_dw",
    "indexer.k_proj.weight",
    "indexer.q_proj.weight",
    "time_mix_first.weight",
    "time_mix_w0.weight",
    "time_mix_w1.weight",
    "time_mix_w2.weight",
    "time_mix_v0.weight",
    "time_mix_v1.weight",
    "time_mix_v2.weight",
    "time_mix_a0.weight",
    "time_mix_a1.weight",
    "time_mix_a2.weight",
    "time_mix_g1.weight",
    "time_mix_g2.weight",
    "time_mix_decay_w1.weight",
    "time_mix_decay_w2.weight",
    "time_mix_lerp_fused.weight",
    "attn_rel_b.weight",
    ".position_embd",
    "sam.pos_embd",
    "sam.neck.",
    "sam.net_",
    ".rel_pos",
    ".patch_embd",
    ".patch_merger",
    "a.rvq.codebook",
    "mm.a.code_embd",
)
_NEVER_QUANTISED_NAMES = frozenset({"position_embd.weight", "token_types.weight"})
_NEVER_QUANTISED_PREFIXES = ("a.conv1d.", "a.gen.wav.quant.")
_LAYER_NAME = re.compile(r"blk\.(\d+)\.")


# The architectures a GGUF task's base may have (config.json architectures) and the llama.cpp architecture its
# conversion (convert_hf_to_gguf at QUANT_LLAMA_CPP_COMMIT) is: a file of any other architecture is a scored fail.
GGUF_ARCHITECTURES: dict[str, str] = {
    "LlamaForCausalLM": "llama",
    "MistralForCausalLM": "llama",
    "Qwen2ForCausalLM": "qwen2",
    "Qwen3ForCausalLM": "qwen3",
    "Gemma2ForCausalLM": "gemma2",
    "Gemma3ForCausalLM": "gemma3",
    "SmolLM3ForCausalLM": "smollm3",
    "Olmo2ForCausalLM": "olmo2",
    "Exaone4ForCausalLM": "exaone4",
    "Phi3ForCausalLM": "phi3",
    "GraniteForCausalLM": "granite",
    # Qwen 3.5 text decoders (conversion/qwen.py Qwen3_5TextModel): Gated DeltaNet layers between full-attention ones.
    "Qwen3_5ForCausalLM": "qwen35",
}
# The keys under "<architecture>." a conversion of a supported base writes, per architecture. Any other (attention.causal,
# rope.scaling.finetuned, a scale another architecture has, ...) changes how llama.cpp runs the model and is a scored fail.
# _TEXT_MODEL_HPARAMS are what the converter's TextModel writes for a dense decoder; LlamaModel adds vocab_size and
# rope.dimension_count.
_TEXT_MODEL_HPARAMS = frozenset(
    {
        "context_length",
        "embedding_length",
        "block_count",
        "feed_forward_length",
        "attention.head_count",
        "attention.head_count_kv",
        "attention.key_length",
        "attention.value_length",
        "attention.layer_norm_rms_epsilon",
        "rope.freq_base",
        "rope.scaling.type",
        "rope.scaling.factor",
    }
)
_LLAMA_MODEL_HPARAMS = _TEXT_MODEL_HPARAMS | {"vocab_size", "rope.dimension_count"}
_PLAIN_DECODER_HPARAMS = _LLAMA_MODEL_HPARAMS | {
    "expert_count",
    "attention.sliding_window",
    "attn_logit_softcapping",
    "final_logit_softcapping",
}
GGUF_ALLOWED_HPARAMS: dict[str, frozenset[str]] = {
    "llama": _PLAIN_DECODER_HPARAMS,
    "qwen2": _PLAIN_DECODER_HPARAMS,
    "qwen3": _PLAIN_DECODER_HPARAMS,
    "gemma2": _PLAIN_DECODER_HPARAMS,
    # TextModel writes the local layers' rope base (Gemma 3's rope_local_base_freq) as rope.freq_base_swa.
    "gemma3": _PLAIN_DECODER_HPARAMS | {"rope.freq_base_swa"},
    "smollm3": _LLAMA_MODEL_HPARAMS,
    "olmo2": _TEXT_MODEL_HPARAMS,
    "exaone4": _TEXT_MODEL_HPARAMS | {"vocab_size"},
    # Phi3MiniModel writes its own set (not TextModel's): partial rotary dimensions, the long-rope original context and
    # attention factor, and a sliding window llama.cpp reads and then turns off for phi3.
    "phi3": frozenset(
        {
            "context_length",
            "embedding_length",
            "block_count",
            "feed_forward_length",
            "attention.head_count",
            "attention.head_count_kv",
            "attention.layer_norm_rms_epsilon",
            "attention.sliding_window",
            "rope.dimension_count",
            "rope.freq_base",
            "rope.scaling.original_context_length",
            "rope.scaling.attn_factor",
        }
    ),
    # GraniteModel drops head_dim, so no key or value length; it adds the four multipliers of a Granite config.
    "granite": (_LLAMA_MODEL_HPARAMS - {"attention.key_length", "attention.value_length"})
    | {"attention.scale", "embedding_scale", "residual_scale", "logit_scale"},
    # Qwen3_5TextModel: TextModel's keys (no rope scaling: only a default rope is supported), then Qwen3NextModel's Gated
    # DeltaNet sizes, the full-attention interval and the partial rotary dimensions, and _QwenMtpMixin's
    # nextn_predict_layers when the MTP block is kept. Its arrays (rope.dimension_sections, attention.recurrent_layers)
    # are held by value (GgufBase.stated_arrays).
    "qwen35": (_TEXT_MODEL_HPARAMS - {"rope.scaling.type", "rope.scaling.factor"})
    | {
        "rope.dimension_count",
        "ssm.conv_kernel",
        "ssm.state_size",
        "ssm.group_count",
        "ssm.time_step_rank",
        "ssm.inner_size",
        "full_attention_interval",
        "nextn_predict_layers",
    },
}
# config.json key -> "<architecture>." key, as the converter maps them.
_CONFIG_HPARAMS: tuple[tuple[str, str], ...] = (
    ("max_position_embeddings", "context_length"),
    ("vocab_size", "vocab_size"),
    ("rms_norm_eps", "attention.layer_norm_rms_epsilon"),
    ("rope_theta", "rope.freq_base"),
    ("sliding_window", "attention.sliding_window"),
    ("attn_logit_softcapping", "attn_logit_softcapping"),
    ("final_logit_softcapping", "final_logit_softcapping"),
)
_ARCHITECTURE_CONFIG_HPARAMS: dict[str, tuple[tuple[str, str], ...]] = {
    "gemma3": (("rope_local_base_freq", "rope.freq_base_swa"),),
    "granite": (
        ("attention_multiplier", "attention.scale"),
        ("embedding_multiplier", "embedding_scale"),
        ("residual_multiplier", "residual_scale"),
        ("logits_scaling", "logit_scale"),
    ),
}
# Keys that change the model when left out (llama.cpp would fall back to its own default): a file must state them when
# the input model has them.
_ROPE_HPARAMS = frozenset({"rope.freq_base", "rope.scaling.type", "rope.scaling.factor"})
GGUF_REQUIRED_HPARAMS: dict[str, frozenset[str]] = {
    "gemma2": frozenset({"attention.sliding_window", "attn_logit_softcapping", "final_logit_softcapping"}),
    "gemma3": frozenset({"attention.sliding_window", "rope.freq_base_swa"}),
    "smollm3": _ROPE_HPARAMS,
    "olmo2": _ROPE_HPARAMS,
    "exaone4": _ROPE_HPARAMS,
    "phi3": frozenset(
        {"rope.freq_base", "rope.dimension_count", "rope.scaling.original_context_length", "rope.scaling.attn_factor"}
    ),
    "granite": _ROPE_HPARAMS | {"attention.scale", "embedding_scale", "residual_scale", "logit_scale"},
    # llama_model_qwen35::load_arch_hparams needs the rms epsilon, the rope sections and the five ssm sizes (a file
    # without one does not load); llama.cpp's own rope base (10000) and rotary width (the whole head) are not Qwen 3.5's.
    "qwen35": frozenset(
        {
            "attention.layer_norm_rms_epsilon",
            "rope.freq_base",
            "rope.dimension_count",
            "rope.dimension_sections",
            "ssm.conv_kernel",
            "ssm.state_size",
            "ssm.group_count",
            "ssm.time_step_rank",
            "ssm.inner_size",
        }
    ),
}
# The rope scalings a base of each architecture may have: the ones its conversion and llama.cpp both carry over.
_DEFAULT_ROPE_TYPES = frozenset({None, "default", "linear", "llama3"})
GGUF_ROPE_TYPES: dict[str, frozenset[str | None]] = {
    # Neither llama.cpp's smollm3 nor its olmo2 loads rope_freqs.weight, so a llama3 rope cannot be carried over.
    "smollm3": frozenset({None, "default", "linear"}),
    "olmo2": frozenset({None, "default", "linear"}),
    # Phi3MiniModel writes long-rope factors as tensors and no rope.scaling.type.
    "phi3": frozenset({None, "default", "longrope", "su"}),
    # Qwen 3.5 states its rope in rope_parameters (_qwen35_rope_parameters); only the default rope is supported.
    "qwen35": frozenset({None, "default"}),
}
GGUF_OTHER_KEY_PREFIXES = ("general.", "tokenizer.", "quantize.", "split.")
ROPE_FREQS = "rope_freqs.weight"
ROPE_FACTORS = frozenset({"rope_factors_long.weight", "rope_factors_short.weight"})
# The tensors a conversion of each architecture keeps float (blk.N. = every layer). rope_freqs.weight is added for a
# base with llama3 rope scaling, the rope factors for a phi3 base with long rope.
_BLOCK_NORMS = frozenset({"output_norm.weight", "blk.N.attn_norm.weight", "blk.N.ffn_norm.weight"})
_QK_NORMS = frozenset({"blk.N.attn_q_norm.weight", "blk.N.attn_k_norm.weight"})
_POST_NORMS = frozenset({"blk.N.post_attention_norm.weight", "blk.N.post_ffw_norm.weight"})
# OLMo-2 and EXAONE 4 norm after attention and after the feed-forward only: no attn_norm or ffn_norm.
_POST_NORM_DECODER = frozenset({"output_norm.weight"}) | _QK_NORMS | _POST_NORMS
GGUF_FLOAT_TENSORS: dict[str, frozenset[str]] = {
    "llama": _BLOCK_NORMS,
    "qwen2": _BLOCK_NORMS | {"blk.N.attn_q.bias", "blk.N.attn_k.bias", "blk.N.attn_v.bias"},
    "qwen3": _BLOCK_NORMS | _QK_NORMS,
    "gemma2": _BLOCK_NORMS | _POST_NORMS,
    "gemma3": _BLOCK_NORMS | _QK_NORMS | _POST_NORMS,
    "smollm3": _BLOCK_NORMS,
    "olmo2": _POST_NORM_DECODER,
    "exaone4": _POST_NORM_DECODER,
    "phi3": _BLOCK_NORMS,
    "granite": _BLOCK_NORMS,
    # Qwen 3.5 norms before attention (attn_norm) and before the feed-forward (post_attention_norm, its
    # post_attention_layernorm); full-attention layers norm q and k per head; Gated DeltaNet layers keep their conv kernel
    # (llama-quantize never quantises ssm_conv1d), A (ssm_a, no suffix), dt bias and output norm float.
    "qwen35": frozenset({"output_norm.weight", "blk.N.attn_norm.weight", "blk.N.post_attention_norm.weight"})
    | _QK_NORMS
    | {"blk.N.ssm_a", "blk.N.ssm_conv1d.weight", "blk.N.ssm_dt.bias", "blk.N.ssm_norm.weight"},
}
# Array keys under "<architecture>." held by value. A file need not state the recurrent layer pattern: llama.cpp then
# derives it from full_attention_interval, and a base is only supported when the two agree (_qwen35_layout).
QWEN35_ROPE_SECTIONS = "rope.dimension_sections"
# smollm3's per-layer rope flags (TextModel.set_gguf_parameters from no_rope_layers), a BOOL array.
SMOLLM3_ROPE_PATTERN = "attention.rope_pattern"
QWEN35_RECURRENT_LAYERS = "attention.recurrent_layers"
QWEN35_NEXTN_LAYERS = "nextn_predict_layers"
# convert_hf_to_gguf's sections for a Qwen 3.5 config without mrope_section (_Qwen35MRopeMixin).
QWEN35_DEFAULT_ROPE_SECTIONS = (11, 11, 10, 0)


class GgufFormatError(ValueError):
    """The bytes are not a GGUF header this check reads: the upload's fault."""


class GgufTensor(BaseModel):
    """One tensor of a GGUF file as its header declares it. shape is ggml's order: shape[0] is the row length (the
    input dimension of a weight), so an [out, in] weight is stored as [in, out]."""

    name: str
    shape: list[int]
    type_id: int
    offset: int

    @property
    def n_dims(self) -> int:
        """ggml_n_dims: trailing dimensions of 1 do not count."""
        dims = len(self.shape)
        while dims > 1 and self.shape[dims - 1] == 1:
            dims -= 1
        return dims

    @property
    def n_values(self) -> int:
        count = 1
        for dim in self.shape:
            count *= dim
        return count


class GgufHeader(BaseModel):
    """A GGUF file's header: metadata, tensor list and where the tensor data starts. Arrays are kept as their lengths
    (array_lengths): the tokenizer's are megabytes. Numeric arrays of at most QUANT_GGUF_MAX_KEPT_ARRAY_VALUES values
    also keep their values (array_values); every array keeps its element type (array_types). The token list is read
    once while parsing, for duplicates."""

    version: int
    metadata: dict[str, int | float | bool | str]
    array_lengths: dict[str, int]
    array_values: dict[str, list[int | float | bool]] = {}
    array_types: dict[str, int] = {}
    tensors: list[GgufTensor]
    data_start: int


class _Reader:
    """Sequential reads from a read(n) callable, counting bytes so the header's end is known."""

    def __init__(self, read: Callable[[int], bytes], max_bytes: int) -> None:
        self._read, self._max_bytes = read, max_bytes
        self.position = 0

    def take(self, n: int) -> bytes:
        if n < 0 or self.position + n > self._max_bytes:
            raise GgufFormatError(f"header is over the {self._max_bytes} byte cap")
        data = self._read(n)
        if len(data) != n:
            raise GgufFormatError("file ends inside the header")
        self.position += n
        return data

    def unpack(self, fmt: str):
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def string(self) -> str:
        length = self.unpack("<Q")
        if length > vcst.QUANT_GGUF_MAX_STRING_BYTES:
            raise GgufFormatError(f"a string of {length} bytes is over the {vcst.QUANT_GGUF_MAX_STRING_BYTES} byte cap")
        try:
            return self.take(length).decode("utf-8")
        except UnicodeDecodeError as e:
            raise GgufFormatError("a string is not UTF-8") from e

    def raw_string(self) -> bytes:
        length = self.unpack("<Q")
        if length > vcst.QUANT_GGUF_MAX_STRING_BYTES:
            raise GgufFormatError(f"a string of {length} bytes is over the {vcst.QUANT_GGUF_MAX_STRING_BYTES} byte cap")
        return self.take(length)


def _read_tokens(reader: _Reader, length: int) -> None:
    """Read the token list and raise GgufFormatError when two tokens are the same string as llama.cpp keys them (an empty
    token at index i becomes "[EMPTY_i]"): llama.cpp asserts its token map has one entry per token and aborts the load."""
    seen: dict[bytes, int] = {}
    for index in range(length):
        token = reader.raw_string() or f"[EMPTY_{index}]".encode()
        first = seen.setdefault(token, index)
        if first != index:
            shown = token[:40].decode("utf-8", errors="replace")
            raise GgufFormatError(f"{KEY_TOKENS} holds the token {shown!r} twice (at {first} and {index})")


def _read_value(reader: _Reader, value_type: int, key: str, header: GgufHeader) -> None:
    if value_type in _SCALAR_FORMATS:
        header.metadata[key] = reader.unpack(_SCALAR_FORMATS[value_type])
    elif value_type == _STRING_TYPE:
        header.metadata[key] = reader.string()
    elif value_type == _ARRAY_TYPE:
        element_type, length = reader.unpack("<I"), reader.unpack("<Q")
        if element_type in _SCALAR_FORMATS and length <= vcst.QUANT_GGUF_MAX_KEPT_ARRAY_VALUES:
            header.array_values[key] = [reader.unpack(_SCALAR_FORMATS[element_type]) for _ in range(length)]
        elif element_type in _SCALAR_FORMATS:
            reader.take(length * struct.calcsize(_SCALAR_FORMATS[element_type]))
        elif element_type == _STRING_TYPE and key == KEY_TOKENS:
            _read_tokens(reader, length)
        elif element_type == _STRING_TYPE:
            for _ in range(length):
                reader.raw_string()
        else:
            raise GgufFormatError(f"{key} is an array of unsupported type {element_type}")
        header.array_lengths[key] = length
        header.array_types[key] = element_type
    else:
        raise GgufFormatError(f"{key} has unsupported value type {value_type}")


def parse_gguf_header(read: Callable[[int], bytes], max_bytes: int = vcst.QUANT_GGUF_MAX_HEADER_BYTES) -> GgufHeader:
    """The header of a GGUF file, read front to back through read(n). Raises GgufFormatError for anything that is not a
    little-endian GGUF v3 header within the caps (header bytes, counts, string lengths)."""
    reader = _Reader(read, max_bytes)
    if reader.take(4) != GGUF_MAGIC:
        raise GgufFormatError("not a GGUF file (bad magic)")
    version = reader.unpack("<I")
    if version != GGUF_VERSION:
        raise GgufFormatError(f"GGUF version {version}, only version {GGUF_VERSION} is read")
    n_tensors, n_kv = reader.unpack("<Q"), reader.unpack("<Q")
    if n_tensors > vcst.QUANT_GGUF_MAX_TENSORS or n_kv > vcst.QUANT_GGUF_MAX_METADATA_KEYS:
        raise GgufFormatError(f"{n_tensors} tensors and {n_kv} metadata keys are over the caps")
    header = GgufHeader(version=version, metadata={}, array_lengths={}, array_values={}, array_types={}, tensors=[], data_start=0)
    for _ in range(n_kv):
        key = reader.string()
        if key in header.metadata or key in header.array_lengths:
            raise GgufFormatError(f"metadata key {key[:80]!r} is stored twice")
        _read_value(reader, reader.unpack("<I"), key, header)
    names: set[str] = set()
    for _ in range(n_tensors):
        name = reader.string()
        if name in names:
            raise GgufFormatError(f"tensor {name[:80]!r} is stored twice")
        names.add(name)
        n_dims = reader.unpack("<I")
        if not 1 <= n_dims <= GGUF_MAX_DIMS:
            raise GgufFormatError(f"tensor {name[:80]!r} has {n_dims} dimensions")
        shape = [reader.unpack("<Q") for _ in range(n_dims)]
        if any(dim < 1 or dim > vcst.QUANT_GGUF_MAX_DIM for dim in shape):
            raise GgufFormatError(f"tensor {name[:80]!r} has shape {shape}")
        header.tensors.append(GgufTensor(name=name, shape=shape, type_id=reader.unpack("<I"), offset=reader.unpack("<Q")))
    alignment = header.metadata.get(KEY_ALIGNMENT, GGUF_DEFAULT_ALIGNMENT)
    if isinstance(alignment, bool) or not isinstance(alignment, int) or alignment < 1 or alignment % 8:
        raise GgufFormatError(f"{KEY_ALIGNMENT} is {alignment!r}")
    header.data_start = -(-reader.position // alignment) * alignment
    return header


# ---- llama.cpp's tensor type rule ----


class _Category(str, Enum):
    """tensor_get_category: the broad kinds the rule tells apart, by name."""

    OUTPUT = "output"
    TOKEN_EMBD = "token_embd"
    ATTENTION_QKV = "attention_qkv"
    ATTENTION_KV_B = "attention_kv_b"
    ATTENTION_V = "attention_v"
    ATTENTION_K = "attention_k"
    ATTENTION_Q = "attention_q"
    ATTENTION_OUTPUT = "attention_output"
    FFN_UP = "ffn_up"
    FFN_GATE = "ffn_gate"
    FFN_DOWN = "ffn_down"
    OTHER = "other"


_ATTENTION_V_LIKE = frozenset({_Category.ATTENTION_V, _Category.ATTENTION_QKV, _Category.ATTENTION_KV_B})
# In llama.cpp's order: the first fragment found in the name decides.
_CATEGORY_FRAGMENTS: tuple[tuple[str, _Category], ...] = (
    ("attn_qkv.weight", _Category.ATTENTION_QKV),
    ("attn_qkv_gate.weight", _Category.ATTENTION_QKV),
    ("attn_kv_b.weight", _Category.ATTENTION_KV_B),
    ("attn_v.weight", _Category.ATTENTION_V),
    ("attn_k.weight", _Category.ATTENTION_K),
    ("attn_q.weight", _Category.ATTENTION_Q),
    ("attn_output.weight", _Category.ATTENTION_OUTPUT),
    ("ffn_up", _Category.FFN_UP),
    ("ffn_gate", _Category.FFN_GATE),
    ("ffn_latent", _Category.OTHER),
    ("attn_gate.weight", _Category.OTHER),
    ("ffn_down", _Category.FFN_DOWN),
)


def _category(name: str) -> _Category:
    if name == OUTPUT_WEIGHT:
        return _Category.OUTPUT
    if name in (TOKEN_EMBD, "per_layer_token_embd.weight"):
        return _Category.TOKEN_EMBD
    return next((category for fragment, category in _CATEGORY_FRAGMENTS if fragment in name), _Category.OTHER)


def allows_quantisation(tensor: GgufTensor) -> bool:
    """tensor_allows_quantization for a generic architecture: a 2-D+ tensor whose name ends in "weight" and is none of
    the kinds llama-quantize leaves alone."""
    name = tensor.name
    if tensor.n_dims < 2 or not name.endswith("weight"):
        return False
    if name in _NEVER_QUANTISED_NAMES or name.startswith(_NEVER_QUANTISED_PREFIXES):
        return False
    return not any(fragment in name for fragment in _NEVER_QUANTISED_FRAGMENTS)


def _layer_order(tensor: GgufTensor) -> tuple[int, str]:
    """llama_model_loader's weight_name_comparer: by layer number (none first), then by name. llama-quantize visits the
    tensors in this order, and the rule counts as it goes."""
    match = _LAYER_NAME.match(tensor.name)
    return (int(match.group(1)) if match else -1, tensor.name)


def _use_more_bits(i_layer: int, n_layers: int) -> bool:
    return i_layer < n_layers // 8 or i_layer >= 7 * n_layers // 8 or (i_layer - n_layers // 8) % 3 == 2


def _fallback(target: str, row_length: int) -> str:
    """tensor_type_fallback: a row length that is not a whole number of the type's blocks takes a 32-block type instead,
    and F16 when that does not fit either."""
    if row_length % _BLOCK_VALUES[target] == 0:
        return target
    if target in ("IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_XS"):
        fallback = "IQ4_NL"
    elif target in ("Q2_K", "Q3_K"):
        fallback = "Q4_0"
    else:
        fallback = {"Q4_K": "Q5_0", "Q5_K": "Q5_1", "Q6_K": "Q8_0"}.get(target, target)
    return fallback if row_length % _BLOCK_VALUES[fallback] == 0 else "F16"


class GgufModelShape(BaseModel):
    """What the type rule reads of a model besides its tensor names: the layer count and head counts of its metadata."""

    architecture: str
    n_layer: int
    n_head: int
    n_head_kv: int

    @property
    def n_gqa(self) -> int:
        return self.n_head // self.n_head_kv if self.n_head_kv else 0

    @property
    def is_70b(self) -> bool:
        """llama.cpp's LLM_TYPE_70B as the rule needs it: its attn_v weights are 8x smaller and take more bits."""
        return self.architecture == "llama" and self.n_layer == 80 and self.n_head != self.n_head_kv


def expected_tensor_types(
    file_type: str, tensors: list[GgufTensor], model: GgufModelShape, has_imatrix: bool = True
) -> dict[str, str]:
    """The tensor type llama-quantize gives every tensor it quantises, by name (llama_tensor_get_type, generic
    architecture, no experts, no overrides). Tensors it leaves alone are absent. has_imatrix is whether an importance
    matrix was given: it changes IQ3_XXS and IQ4_XS, and a task is always held to the layout with one."""
    default = GGUF_DEFAULT_TENSOR_TYPES[file_type]
    quantised = sorted((tensor for tensor in tensors if allows_quantisation(tensor)), key=_layer_order)
    categories = {tensor.name: _category(tensor.name) for tensor in quantised}
    n_attention_wv = sum(1 for category in categories.values() if category in _ATTENTION_V_LIKE)
    tied = _Category.OUTPUT not in categories.values()
    n_layer, n_gqa = model.n_layer, model.n_gqa
    i_attention_wv = i_ffn_down = i_ffn_gate = i_ffn_up = 0
    low_iq = file_type in _IQ2_FAMILY
    types: dict[str, str] = {}
    for tensor in quantised:
        category, new_type = categories[tensor.name], default
        if category == _Category.OUTPUT or (tied and category == _Category.TOKEN_EMBD):
            if tensor.shape[0] % _BLOCK_VALUES[new_type]:
                new_type = "Q8_0"
            elif low_iq or file_type == "IQ3_XXS":
                new_type = "Q5_K"
            else:
                new_type = "Q6_K"
        elif category == _Category.TOKEN_EMBD:
            if file_type in ("IQ2_XXS", "IQ2_XS"):
                new_type = "Q2_K"
            elif file_type in ("IQ2_S", "IQ2_M", "IQ3_XXS"):
                new_type = "IQ3_S"
        elif low_iq:
            bumped = "IQ3_S" if file_type in ("IQ2_S", "IQ2_M") else "Q2_K"
            if category in _ATTENTION_V_LIKE:
                new_type = "Q4_K" if n_gqa >= 4 else bumped
                i_attention_wv += 1
            elif category == _Category.FFN_DOWN:
                if i_ffn_down < n_layer // 8:
                    new_type = bumped
                i_ffn_down += 1
            elif category == _Category.ATTENTION_OUTPUT and file_type in ("IQ2_S", "IQ2_M"):
                new_type = "IQ3_S"
        elif category in _ATTENTION_V_LIKE:
            if file_type == "Q2_K":
                new_type = "Q4_K" if n_gqa >= 4 else "Q3_K"
            elif file_type == "IQ3_XXS":
                new_type = "Q4_K" if n_gqa >= 4 else "IQ3_XXS" if has_imatrix else "IQ3_S"
            elif file_type in ("IQ3_XS", "IQ3_S") and n_gqa >= 4:
                new_type = "Q4_K"
            elif file_type == "IQ3_M":
                new_type = "Q4_K"
            elif file_type == "Q3_K_M":
                new_type = "Q5_K" if i_attention_wv < 2 else "Q4_K"
            elif file_type == "IQ4_XS" and n_gqa >= 4:
                new_type = "Q5_K"
            elif file_type == "Q4_K_M" and _use_more_bits(i_attention_wv, n_attention_wv):
                new_type = "Q6_K"
            if model.is_70b and new_type in ("Q3_K", "Q4_K"):
                new_type = "Q5_K"
            i_attention_wv += 1
        elif category in (_Category.ATTENTION_K, _Category.ATTENTION_Q):
            if file_type == "IQ3_XS":
                new_type = "IQ3_XXS"
            elif file_type == "IQ3_XXS":
                new_type = "IQ2_S"
        elif category == _Category.FFN_DOWN:
            if file_type == "Q2_K":
                new_type = "Q3_K"
            elif file_type == "IQ3_XXS" and not has_imatrix:
                new_type = "Q4_K" if i_ffn_down < n_layer // 8 else "Q3_K"
            elif file_type == "Q3_K_M":
                new_type = "Q5_K" if i_ffn_down < n_layer // 16 else "Q4_K"
            elif file_type == "IQ3_M" and i_ffn_down < n_layer // 8:
                new_type = "Q4_K"
            elif file_type == "Q4_K_M":
                if _use_more_bits(i_ffn_down, n_layer):
                    new_type = "Q6_K"
            elif file_type == "IQ4_XS" and i_ffn_down < n_layer // 8 and not has_imatrix:
                new_type = "Q5_K"
            i_ffn_down += 1
        elif category == _Category.ATTENTION_OUTPUT:
            new_type = {"Q2_K": "Q3_K", "IQ3_XXS": "IQ3_S", "Q3_K_M": "Q4_K", "IQ3_M": "Q4_K"}.get(file_type, new_type)
        elif category == _Category.FFN_GATE:
            if file_type == "IQ3_XS" and n_layer // 8 <= i_ffn_gate < 7 * n_layer // 8:
                new_type = "IQ3_XXS"
            i_ffn_gate += 1
        elif category == _Category.FFN_UP:
            if file_type == "IQ3_XS" and n_layer // 8 <= i_ffn_up < 7 * n_layer // 8:
                new_type = "IQ3_XXS"
            i_ffn_up += 1
        types[tensor.name] = _fallback(new_type, tensor.shape[0])
    return types


# ---- the check ----


class GgufBase(BaseModel):
    """What a GGUF submission is held to, from its base model's config.json."""

    n_layer: int
    n_embd: int
    n_head: int
    n_head_kv: int
    n_vocab: int
    n_ff: int | None = None
    max_file_bytes: int
    architecture: str = "llama"
    # Metadata values under "<architecture>." that the base's config.json fixes: a file may leave a key out, but one it
    # states must be the base's (stated_hparams); required_hparams must be stated.
    stated_hparams: dict[str, float | int | str] = {}
    required_hparams: frozenset[str] = frozenset()
    float_tensors: frozenset[str] = frozenset()
    # Float tensors outside the layers a conversion always writes and llama.cpp loads only when present (rope factors):
    # a file without them runs another model.
    required_tensors: frozenset[str] = frozenset()
    # Array keys under "<architecture>." held to their values and element type (qwen35: rope sections, recurrent layer
    # pattern; smollm3: TextModel writes no_rope_layers as attention.rope_pattern, which llama.cpp ignores); a stated
    # one must be the base's, a required one (required_hparams) must be stated. The recurrent layer pattern covers the
    # trunk; any MTP layers a file adds follow as non-recurrent.
    stated_arrays: dict[str, list[int | bool]] = {}
    # The MTP layers a conversion may add after the trunk (qwen35: the config's mtp_num_hidden_layers, unless converted
    # with --no-mtp). A file's block_count is n_layer or n_layer plus these, and nextn_predict_layers states the
    # difference. No tensor of those layers is accepted: the supported bases' checkpoints have none.
    nextn_layers: int = 0
    tied_embeddings: bool | None = None
    # A tied base whose checkpoint still stores lm_head.weight: convert_hf_to_gguf.py writes it as output.weight
    # (Qwen3-0.6B), so a file of it may have output.weight. Never for gemma, whose converter skips it.
    output_head_allowed: bool = False


def _config_int(config: dict, key: str) -> int:
    value = config.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"config.json {key} is {value!r}")
    return value


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_integral(value: object) -> bool:
    """An int, or a float with an integer value (11.0); never a bool, nan or inf."""
    return _is_number(value) and math.isfinite(value) and int(value) == value


def _rope_parameters(base_config: dict) -> dict:
    """The converter's rope_parameters (TextModel.__init__): rope_scaling with the top-level rope keys mirrored in."""
    rope_scaling = base_config.get("rope_scaling")
    parameters = dict(rope_scaling) if isinstance(rope_scaling, dict) else {}
    for key in ("partial_rotary_factor", "original_max_position_embeddings"):
        if key not in parameters and key in base_config:
            parameters[key] = base_config[key]
    return parameters


def _phi3_rope_dims(base_config: dict, n_embd: int, n_head: int) -> int:
    """Phi3MiniModel's rope.dimension_count: the rotated share of each head (Phi-4-mini rotates 3/4 of it)."""
    factor = _rope_parameters(base_config).get("partial_rotary_factor", 1.0)
    if not _is_number(factor) or not 0 < factor <= 1:
        raise ValueError(f"config.json partial_rotary_factor is {factor!r}")
    return int(factor * n_embd) // n_head


def _phi3_hparams(base_config: dict, n_embd: int, n_head: int, rope_type: str | None) -> dict[str, float | int | str]:
    """What Phi3MiniModel writes besides the common keys (set_gguf_parameters, generate_extra_tensors)."""
    parameters = _rope_parameters(base_config)
    original = parameters.get("original_max_position_embeddings")
    context = base_config.get("max_position_embeddings")
    if not _is_number(original) or original < 2:
        raise ValueError(f"config.json original_max_position_embeddings is {original!r}: a phi3 conversion needs it")
    if not _is_number(context):
        raise ValueError(f"config.json max_position_embeddings is {context!r}: a phi3 conversion needs it")
    sliding_window = base_config.get("sliding_window")
    hparams: dict[str, float | int | str] = {
        "rope.dimension_count": _phi3_rope_dims(base_config, n_embd, n_head),
        "rope.scaling.original_context_length": original,
        # The converter writes 0 for a config without a sliding window.
        "attention.sliding_window": sliding_window if _is_number(sliding_window) else 0,
    }
    if rope_type in ("longrope", "su"):
        long_factors, short_factors = parameters.get("long_factor"), parameters.get("short_factor")
        half = hparams["rope.dimension_count"] / 2
        if not isinstance(long_factors, list) or not isinstance(short_factors, list):
            raise ValueError("config.json rope_scaling has no long_factor or short_factor: a phi3 conversion needs both")
        if len(long_factors) != half or len(short_factors) != half:
            raise ValueError(f"config.json rope_scaling factors are not {half:g} long: a phi3 conversion refuses them")
        scale = context / original
        hparams["rope.scaling.attn_factor"] = math.sqrt(1 + math.log(scale) / math.log(original)) if scale > 1.0 else 1.0
    return hparams


def _base_hparams(base_config: dict, architecture: str, n_embd: int, n_head: int) -> dict[str, float | int | str]:
    """The "<architecture>." metadata values the base's config.json fixes (the converter's own mapping), where it has
    them."""
    head_dim = base_config.get("head_dim")
    # GraniteModel drops head_dim from the config before it writes anything.
    head_dim = head_dim if _is_number(head_dim) and architecture != "granite" else n_embd // n_head
    hparams: dict[str, float | int | str] = {
        "attention.key_length": head_dim,
        "attention.value_length": head_dim,
        "rope.dimension_count": head_dim,
    }
    for config_key, gguf_key in _CONFIG_HPARAMS + _ARCHITECTURE_CONFIG_HPARAMS.get(architecture, ()):
        value = base_config.get(config_key)
        if _is_number(value):
            hparams[gguf_key] = value
    rope_type = _rope_type(base_config)
    if rope_type == "linear":
        hparams["rope.scaling.type"] = "linear"
        hparams["rope.scaling.factor"] = base_config["rope_scaling"].get("factor")
    if architecture == "phi3":
        hparams.update(_phi3_hparams(base_config, n_embd, n_head, rope_type))
    return hparams


def _rope_type(base_config: dict) -> str | None:
    rope_scaling = base_config.get("rope_scaling")
    if rope_scaling is None:
        return None
    if not isinstance(rope_scaling, dict):
        raise ValueError(f"config.json rope_scaling is {rope_scaling!r}")
    return rope_scaling.get("rope_type", rope_scaling.get("type"))


def _smollm3_rope_pattern(base_config: dict, n_layer: int) -> list[bool] | None:
    """The attention.rope_pattern TextModel.set_gguf_parameters writes for the base (one bool per layer, from
    no_rope_layers), None when it writes none. llama.cpp's smollm3 ignores the pattern and skips rope on every fourth
    layer: a base with another pattern would run as another model (ValueError)."""
    no_rope_layers = base_config.get("no_rope_layers")
    if not no_rope_layers:
        return None
    if not isinstance(no_rope_layers, list):
        raise ValueError(f"config.json no_rope_layers is {no_rope_layers!r}")
    if len(no_rope_layers) == n_layer:
        pattern = [bool(value) for value in no_rope_layers]
    else:
        pattern = [layer not in no_rope_layers for layer in range(n_layer)]
    if pattern != [(layer + 1) % 4 != 0 for layer in range(n_layer)]:
        raise ValueError("config.json no_rope_layers is not every fourth layer, the only pattern llama.cpp's smollm3 runs")
    return pattern


def _qwen35_rope_parameters(base_config: dict) -> dict:
    """TextModel.__init__'s rope_parameters for a Qwen 3.5 config: rope_parameters (transformers 5) or rope_scaling, with
    the top-level rope_theta and partial_rotary_factor mirrored in."""
    rope = base_config.get("rope_parameters", base_config.get("rope_scaling")) or {}
    if not isinstance(rope, dict):
        raise ValueError(f"config.json rope_parameters is {rope!r}")
    rope = dict(rope)
    for key in ("rope_theta", "partial_rotary_factor"):
        if key not in rope and key in base_config:
            rope[key] = base_config[key]
    return rope


class _Qwen35Layout(BaseModel):
    hparams: dict[str, float | int | str]
    arrays: dict[str, list[int | bool]]
    nextn_layers: int


def _qwen35_layout(base_config: dict, n_embd: int, n_head: int, n_layer: int) -> _Qwen35Layout:
    """What Qwen3_5TextModel writes for config.json under "qwen35." besides the common keys (Qwen3NextModel and
    _Qwen35MRopeMixin set_gguf_parameters). Raises ValueError for a base llama.cpp's qwen35 would run as another model:
    only the default interleaved rope, a gated attention output, Gated DeltaNet key and value heads of one width (llama.cpp
    sizes both by ssm.state_size) and a layer pattern its full_attention_interval gives."""
    rope = _qwen35_rope_parameters(base_config)
    if rope.get("rope_type", rope.get("type")) not in (None, "default"):
        raise ValueError(f"config.json rope type {rope.get('rope_type')!r} is not supported for qwen35 GGUF tasks")
    if rope.get("mrope_interleaved") is False:
        raise ValueError("config.json mrope_interleaved is false: llama.cpp's qwen35 always interleaves")
    if base_config.get("attn_output_gate") is False:
        raise ValueError("config.json attn_output_gate is false: llama.cpp's qwen35 always gates the attention output")
    conv_kernel = _config_int(base_config, "linear_conv_kernel_dim")
    key_head_dim = _config_int(base_config, "linear_key_head_dim")
    value_head_dim = _config_int(base_config, "linear_value_head_dim")
    key_heads = _config_int(base_config, "linear_num_key_heads")
    value_heads = _config_int(base_config, "linear_num_value_heads")
    if key_head_dim != value_head_dim or value_heads % key_heads:
        raise ValueError("config.json linear attention heads are not a layout llama.cpp's qwen35 runs")
    interval = base_config.get("full_attention_interval", 4)
    if not _is_number(interval) or int(interval) != interval or interval < 1:
        raise ValueError(f"config.json full_attention_interval is {interval!r}")
    recurrent = [(layer + 1) % interval != 0 for layer in range(n_layer)]
    layer_types = base_config.get("layer_types")
    if layer_types is not None and [kind == "linear_attention" for kind in layer_types] != recurrent:
        raise ValueError("config.json layer_types is not the pattern of its full_attention_interval")
    head_dim = base_config.get("head_dim")
    head_dim = head_dim if _is_number(head_dim) else n_embd // n_head
    rotary = rope.get("partial_rotary_factor", 0.25)
    theta = rope.get("rope_theta")
    if not _is_number(rotary) or not 0 < rotary <= 1 or not _is_number(theta):
        raise ValueError("config.json rope_parameters lacks a rope_theta or a partial_rotary_factor in (0, 1]")
    sections = rope.get("mrope_section", list(QWEN35_DEFAULT_ROPE_SECTIONS))
    # A section is a count of rotary dimensions: an integral float (11.0) is that count, which llama.cpp reads as INT32.
    if not isinstance(sections, list) or not all(_is_integral(value) for value in sections) or len(sections) > 4:
        raise ValueError(f"config.json mrope_section is {sections!r}")
    nextn_layers = base_config.get("mtp_num_hidden_layers", 0)
    if not isinstance(nextn_layers, int) or isinstance(nextn_layers, bool) or nextn_layers < 0:
        raise ValueError(f"config.json mtp_num_hidden_layers is {nextn_layers!r}")
    hparams: dict[str, float | int | str] = {
        "rope.freq_base": theta,
        "rope.dimension_count": int(head_dim * rotary),
        "ssm.conv_kernel": conv_kernel,
        "ssm.state_size": key_head_dim,
        "ssm.group_count": key_heads,
        "ssm.time_step_rank": value_heads,
        "ssm.inner_size": value_head_dim * value_heads,
        "full_attention_interval": interval,
    }
    arrays: dict[str, list[int | bool]] = {
        QWEN35_ROPE_SECTIONS: [int(value) for value in sections] + [0] * (4 - len(sections)),
        QWEN35_RECURRENT_LAYERS: recurrent,
    }
    return _Qwen35Layout(hparams=hparams, arrays=arrays, nextn_layers=nextn_layers)


def _check_architecture(architecture: str, base_config: dict, n_layer: int) -> None:
    """Raises ValueError for a base whose conversion llama.cpp would run as another model, by architecture (smollm3:
    _smollm3_rope_pattern, called by expected_gguf_base)."""
    if architecture == "olmo2":
        # Olmo2Model writes a sliding window (and its pattern) whenever the config has the key; llama.cpp's olmo2 needs
        # output.weight.
        if "sliding_window" in base_config:
            raise ValueError("config.json sliding_window is set: not supported for olmo2 GGUF tasks")
        if base_config.get("tie_word_embeddings") is True:
            raise ValueError("config.json tie_word_embeddings is true: llama.cpp's olmo2 needs its own output weight")
    elif architecture == "exaone4":
        # llama.cpp's exaone4 runs a 64-layer model with sliding-window layers whatever the file states.
        if base_config.get("sliding_window") is not None or n_layer == 64:
            raise ValueError("an exaone4 base with sliding-window layers is not supported for GGUF tasks")


def expected_gguf_base(
    base_config: dict, base_bf16_bytes: int, stores_output_head: bool = False, *, decoded: bool = False
) -> GgufBase:
    """Raises ValueError for a base a GGUF file cannot be held to: one whose config.json lacks the plain decoder fields,
    with experts (llama-quantize types those differently), of an architecture outside GGUF_ARCHITECTURES, with biases
    its architecture does not always have, with a rope scaling the check does not know for its architecture, or with a
    layout llama.cpp would run differently (_check_architecture).

    decoded: the file is decoded to bf16 under the input model's own config.json (the Affine task, quant_gguf_decode), not
    run in llama.cpp. A tied input model then never takes a stored output.weight, even when its checkpoint stores
    lm_head.weight: the decoded model ties its head to the embeddings, so a head of its own would be dropped
    (quant_gguf_decode.decode_plan refuses it the same way)."""
    for key in ("num_local_experts", "num_experts", "n_routed_experts"):
        experts = base_config.get(key)
        if isinstance(experts, int) and not isinstance(experts, bool) and experts > 1:
            raise ValueError(f"config.json {key} is {experts}: models with experts are not supported for GGUF tasks")
    architectures = base_config.get("architectures")
    hf_architecture = architectures[0] if isinstance(architectures, list) and len(architectures) == 1 else None
    if hf_architecture not in GGUF_ARCHITECTURES:
        raise ValueError(f"config.json architectures {architectures!r} is not supported for GGUF tasks")
    architecture = GGUF_ARCHITECTURES[hf_architecture]
    for key in ("attention_bias", "mlp_bias"):
        if base_config.get(key) is True:
            raise ValueError(f"config.json {key} is true: not supported for GGUF tasks")
    rope_type = _rope_type(base_config)
    if rope_type not in GGUF_ROPE_TYPES.get(architecture, _DEFAULT_ROPE_TYPES):
        raise ValueError(f"config.json rope_scaling type {rope_type!r} is not supported for {architecture} GGUF tasks")
    n_head = _config_int(base_config, "num_attention_heads")
    n_head_kv = base_config.get("num_key_value_heads")
    n_ff = base_config.get("intermediate_size")
    n_embd = _config_int(base_config, "hidden_size")
    n_layer = _config_int(base_config, "num_hidden_layers")
    _check_architecture(architecture, base_config, n_layer)
    rope_pattern = _smollm3_rope_pattern(base_config, n_layer) if architecture == "smollm3" else None
    float_tensors = set(GGUF_FLOAT_TENSORS[architecture])
    required_tensors: set[str] = set()
    if rope_type == "llama3":
        required_tensors.add(ROPE_FREQS)
    elif architecture == "phi3" and rope_type in ("longrope", "su"):
        required_tensors |= ROPE_FACTORS
    float_tensors |= required_tensors
    stated_hparams = _base_hparams(base_config, architecture, n_embd, n_head)
    qwen35 = _qwen35_layout(base_config, n_embd, n_head, n_layer) if architecture == "qwen35" else None
    if qwen35 is not None:
        stated_hparams.update(qwen35.hparams)
    stated_arrays = qwen35.arrays if qwen35 is not None else {}
    if rope_pattern is not None:
        stated_arrays = {SMOLLM3_ROPE_PATTERN: rope_pattern}
    tied = base_config.get("tie_word_embeddings")
    return GgufBase(
        n_layer=n_layer,
        n_embd=n_embd,
        n_head=n_head,
        n_head_kv=n_head if n_head_kv is None else _config_int(base_config, "num_key_value_heads"),
        n_vocab=_config_int(base_config, "vocab_size"),
        n_ff=n_ff if isinstance(n_ff, int) and not isinstance(n_ff, bool) else None,
        max_file_bytes=int(base_bf16_bytes * vcst.QUANT_GGUF_UPLOAD_BYTES_HEADROOM) + vcst.QUANT_GGUF_UPLOAD_BYTES_SLACK,
        architecture=architecture,
        stated_hparams=stated_hparams,
        required_hparams=GGUF_REQUIRED_HPARAMS.get(architecture, frozenset()),
        float_tensors=frozenset(float_tensors),
        required_tensors=frozenset(required_tensors),
        stated_arrays=stated_arrays,
        nextn_layers=qwen35.nextn_layers if qwen35 is not None else 0,
        tied_embeddings=tied if isinstance(tied, bool) else None,
        output_head_allowed=stores_output_head and not decoded and architecture not in CONVERTER_DROPS_OUTPUT_HEAD,
    )


def _metadata_int(header: GgufHeader, key: str) -> int | None:
    value = header.metadata.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _tensor_bytes(tensor: GgufTensor) -> int | None:
    """The bytes a tensor's data takes, or None when its type is not one an upload may hold or its row length is not a
    whole number of blocks."""
    if tensor.type_id not in GGML_TYPES:
        return None
    _, block_values, block_bytes = GGML_TYPES[tensor.type_id]
    if tensor.shape[0] % block_values:
        return None
    return tensor.n_values // block_values * block_bytes


def gguf_file_bytes(header: GgufHeader) -> int | None:
    """Where the last tensor's data ends: the size of a file with nothing after it. None when a tensor cannot be sized."""
    end = header.data_start
    for tensor in header.tensors:
        size = _tensor_bytes(tensor)
        if size is None:
            return None
        end = max(end, header.data_start + tensor.offset + size)
    return end


def _same_value(stated: object, expected: float | int | str) -> bool:
    if isinstance(expected, str) or not _is_number(stated):
        return stated == expected
    # Floats are stored as float32: equal to the config's value within float32 precision.
    return math.isclose(float(stated), float(expected), rel_tol=1e-6, abs_tol=0.0)


def _hparam_failure(header: GgufHeader, base: GgufBase) -> str | None:
    prefix = f"{base.architecture}."
    for key, value in header.metadata.items():
        if key.startswith(prefix):
            name = key[len(prefix) :]
            if name not in GGUF_ALLOWED_HPARAMS[base.architecture]:
                return f"metadata key {key[:80]!r} is not one a conversion of the input model writes"
            if name in base.stated_hparams and not _same_value(value, base.stated_hparams[name]):
                return f"{key} is {str(value)[:40]}, the input model's is {base.stated_hparams[name]}"
            if name.startswith("rope.scaling.") and name not in base.stated_hparams:
                return f"{key} is set; the input model has no such rope scaling"
        elif not key.startswith(GGUF_OTHER_KEY_PREFIXES):
            return f"metadata key {key[:80]!r} is outside general., tokenizer., quantize., split. and {prefix}"
    for key in header.array_lengths:
        if key.startswith(prefix):
            failure = _array_failure(header, base, key[len(prefix) :])
            if failure:
                return failure
        elif not key.startswith(GGUF_OTHER_KEY_PREFIXES):
            return f"metadata key {key[:80]!r} is outside general., tokenizer., quantize., split. and {prefix}"
    missing = sorted(
        name
        for name in base.required_hparams
        if (name in base.stated_hparams and prefix + name not in header.metadata)
        or (name in base.stated_arrays and prefix + name not in header.array_lengths)
    )
    if missing:
        return f"metadata {[prefix + name for name in missing]} missing; the input model sets them"
    if QWEN35_NEXTN_LAYERS in GGUF_ALLOWED_HPARAMS[base.architecture]:
        # llama.cpp runs the last nextn_predict_layers blocks as MTP layers, never in the trunk.
        nextn = _metadata_int(header, prefix + QWEN35_NEXTN_LAYERS) or 0
        if nextn != _block_count(header, base) - base.n_layer:
            layers = base.n_layer
            return f"{prefix}{QWEN35_NEXTN_LAYERS} is {nextn}; the file's other blocks must be the input model's {layers} layers"
    return None


def _block_count(header: GgufHeader, base: GgufBase) -> int:
    """The block_count a file of the base may state: its layers, or its layers and the MTP layers a conversion adds
    (llama.cpp's n_layer_all, which llama-quantize's rule counts the feed-forward layers by)."""
    stated = _metadata_int(header, f"{base.architecture}.block_count")
    return stated if base.nextn_layers and stated == base.n_layer + base.nextn_layers else base.n_layer


def _array_failure(header: GgufHeader, base: GgufBase, name: str) -> str | None:
    key = f"{base.architecture}.{name}"
    length = header.array_lengths[key]
    if name in base.stated_arrays:
        expected = base.stated_arrays[name]
        if name == QWEN35_RECURRENT_LAYERS:
            expected = expected + [False] * (_block_count(header, base) - base.n_layer)
        expected_length = len(expected)
        expected_type = _BOOL_TYPE if all(isinstance(value, bool) for value in expected) else _INT32_TYPE
        if header.array_types.get(key) != expected_type:
            stated_type = header.array_types.get(key)
            return f"{key} is an array of type {stated_type}, a conversion of the input model writes {expected_type}"
        if length == expected_length and header.array_values.get(key) != expected:
            stated = str(header.array_values.get(key))[:80]
            return f"{key} is {stated}, a conversion of the input model writes {str(expected)[:80]}"
    else:
        return f"metadata key {key[:80]!r} is not one a conversion of the input model writes"
    if length != expected_length:
        return f"{key} holds {length} values, a conversion of the input model writes {expected_length}"
    return None


def _metadata_failure(header: GgufHeader, base: GgufBase, spec: QuantGgufSpec) -> str | None:
    architecture = header.metadata.get(KEY_ARCHITECTURE)
    if not isinstance(architecture, str) or not architecture:
        return f"no {KEY_ARCHITECTURE}"
    if architecture != base.architecture:
        return f"{KEY_ARCHITECTURE} is {architecture[:40]!r}, a conversion of the input model is {base.architecture!r}"
    file_type = _metadata_int(header, KEY_FILE_TYPE)
    if file_type != GGUF_FILE_TYPE_IDS[spec.file_type]:
        return f"{KEY_FILE_TYPE} is {file_type}, {spec.file_type} is {GGUF_FILE_TYPE_IDS[spec.file_type]}"
    tokenizer_model = header.metadata.get(KEY_TOKENIZER_MODEL)
    if tokenizer_model not in GGUF_TOKENIZER_MODELS:
        allowed = sorted(GGUF_TOKENIZER_MODELS)
        return f"{KEY_TOKENIZER_MODEL} is {str(tokenizer_model)[:40]!r}, a conversion of the input model writes one of {allowed}"
    if _metadata_int(header, KEY_SPLIT_COUNT) not in (None, 0, 1):
        return "the model is split over several files; upload one .gguf file"
    expected = {
        f"{architecture}.block_count": _block_count(header, base),
        f"{architecture}.embedding_length": base.n_embd,
        f"{architecture}.attention.head_count": base.n_head,
        f"{architecture}.attention.head_count_kv": base.n_head_kv,
    }
    if base.n_ff is not None:
        expected[f"{architecture}.feed_forward_length"] = base.n_ff
    stated = {key: _metadata_int(header, key) for key in expected}
    if stated != expected:
        wrong = {key: stated[key] for key in expected if stated[key] != expected[key]}
        return f"metadata {wrong} differs from the input model's { ({key: expected[key] for key in wrong}) }"
    if _metadata_int(header, f"{architecture}.expert_count") not in (None, 0):
        return f"{architecture}.expert_count is set; the input model has no experts"
    n_tokens = header.array_lengths.get(KEY_TOKENS)
    if n_tokens != base.n_vocab:
        return f"{KEY_TOKENS} holds {n_tokens} tokens, the input model's vocabulary is {base.n_vocab}"
    return _hparam_failure(header, base)


def _known_float_tensor(name: str, base: GgufBase) -> bool:
    """Whether a tensor llama-quantize leaves float is one a conversion of the base has: an optional tensor llama.cpp
    would load and use (a bias, an extra norm) is not allowed in unless the base's architecture always has it."""
    if name in (TOKEN_EMBD, OUTPUT_WEIGHT):
        return True
    match = _LAYER_NAME.match(name)
    if match is None:
        return name in base.float_tensors
    return int(match.group(1)) < base.n_layer and f"blk.N.{name[match.end() :]}" in base.float_tensors


def _tensor_failure(header: GgufHeader, base: GgufBase, spec: QuantGgufSpec) -> str | None:
    by_name = {tensor.name: tensor for tensor in header.tensors}
    embedding = by_name.get(TOKEN_EMBD)
    if embedding is None or embedding.shape != [base.n_embd, base.n_vocab]:
        found = "missing" if embedding is None else f"{embedding.shape}"
        return f"{TOKEN_EMBD} is {found}, the input model's is {[base.n_embd, base.n_vocab]}"
    model = GgufModelShape(
        architecture=str(header.metadata[KEY_ARCHITECTURE]),
        n_layer=_block_count(header, base),
        n_head=base.n_head,
        n_head_kv=base.n_head_kv,
    )
    expected = expected_tensor_types(spec.file_type, header.tensors, model)
    problems: list[str] = []
    for tensor in header.tensors:
        stored = GGML_TYPES[tensor.type_id][0] if tensor.type_id in GGML_TYPES else f"type {tensor.type_id}"
        layer = _LAYER_NAME.match(tensor.name)
        if layer is not None and int(layer.group(1)) >= base.n_layer:
            problems.append(f"{tensor.name} is in a layer past the input model's {base.n_layer}")
        elif _tensor_bytes(tensor) is None:
            problems.append(f"{tensor.name} is {stored}{tensor.shape}, which no {spec.file_type} file holds")
        elif tensor.name in expected:
            if stored != expected[tensor.name]:
                problems.append(f"{tensor.name} is {stored}, {spec.file_type} stores it {expected[tensor.name]}")
        elif stored not in FLOAT_TYPES:
            problems.append(f"{tensor.name} is {stored}, llama-quantize leaves it float")
        elif not _known_float_tensor(tensor.name, base):
            problems.append(f"{tensor.name} is not a tensor of a {base.architecture} conversion of the input model")
    # An untied input model needs output.weight. A tied one may have it only when its checkpoint stores lm_head.weight
    # (convert_hf_to_gguf.py then writes it, e.g. Qwen3-0.6B); a file may still leave it out there.
    for name in sorted(base.required_tensors - by_name.keys()):
        problems.append(f"{name} is missing; a conversion of the input model writes it")
    if base.tied_embeddings is False and OUTPUT_WEIGHT not in by_name:
        problems.append(f"{OUTPUT_WEIGHT} is missing; the input model does not tie its output to its embeddings")
    if base.tied_embeddings is True and OUTPUT_WEIGHT in by_name and not base.output_head_allowed:
        problems.append(
            f"{OUTPUT_WEIGHT} is present; the input model ties its output to its embeddings and its checkpoint "
            "stores no lm_head.weight"
        )
    if not problems:
        return None
    shown = "; ".join(problems[:MAX_REPORTED_NAMES])
    return f"{len(problems)} tensors are not the {spec.name} layout: {shown}"


def gguf_layout_failure(header: GgufHeader, file_bytes: int, base: GgufBase, spec: QuantGgufSpec) -> str | None:
    """None when the header is the base model in the task's file type and the file ends with its last tensor; otherwise
    why not (a scored fail)."""
    failure = _metadata_failure(header, base, spec) or _tensor_failure(header, base, spec)
    if failure is None:
        expected_bytes = gguf_file_bytes(header)
        if file_bytes > base.max_file_bytes:
            failure = f"the file is {file_bytes} bytes, over the {base.max_file_bytes} a {spec.name} file can need"
        elif expected_bytes is None or not expected_bytes <= file_bytes <= expected_bytes + vcst.QUANT_GGUF_TRAILING_BYTES:
            failure = f"the file is {file_bytes} bytes, its header describes {expected_bytes}"
    return None if failure is None else f"structural: {failure}"[:STRUCTURAL_FAILURE_MAX_CHARS]


# ---- reading from the hub ----


class GgufUpload(BaseModel):
    """The one .gguf file of a miner repo, at one pinned commit."""

    filename: str
    size: int
    revision: str


def find_gguf_upload(repo: str, token: str | None = HUGGINGFACE_TOKEN) -> GgufUpload:
    """The repo's single top-level .gguf file. StructuralMismatch when there is none, more than one or its name has
    characters a download pattern could misread; anything else (the hub) propagates."""
    info = HfApi(token=token).model_info(repo, files_metadata=True)
    files = [sibling for sibling in info.siblings or [] if sibling.rfilename.endswith(GGUF_SUFFIX)]
    if len(files) != 1 or "/" in files[0].rfilename:
        names = sorted(sibling.rfilename[:80] for sibling in files)[:MAX_REPORTED_NAMES]
        raise StructuralMismatch(f"expected one top-level {GGUF_SUFFIX} file, found {len(files)}: {names}")
    filename = files[0].rfilename
    if not GGUF_FILE_NAME.fullmatch(filename):
        raise StructuralMismatch(f"file name {filename[:80]!r} has characters outside letters, digits, . _ -")
    revision = getattr(info, "sha", None)
    if files[0].size is None or not revision:
        raise RuntimeError(f"the hub reports no size or commit for {repo}/{filename}")
    return GgufUpload(filename=filename, size=files[0].size, revision=revision)


class _RangeReader:
    """read(n) over a hub file, fetched by HTTP range in chunks of QUANT_GGUF_HEADER_CHUNK_BYTES."""

    def __init__(self, repo: str, upload: GgufUpload, token: str | None) -> None:
        self._url = hf_hub_url(repo_id=repo, filename=upload.filename, revision=upload.revision)
        self._headers = build_hf_headers(token=token)
        self._size = upload.size
        self._buffer = bytearray()
        self._position = 0
        self._fetched = 0

    def read(self, n: int) -> bytes:
        # Reads advance an offset; consumed bytes are dropped only when a new chunk is fetched, so a header with many
        # small fields costs linear time, not a copy of the rest of the buffer per field.
        while len(self._buffer) - self._position < n and self._fetched < self._size:
            last = min(self._fetched + vcst.QUANT_GGUF_HEADER_CHUNK_BYTES, self._size) - 1
            response = get_session().get(
                self._url,
                headers={**self._headers, "range": f"bytes={self._fetched}-{last}"},
                timeout=vcst.QUANT_GGUF_HEADER_READ_TIMEOUT_SECONDS,
            )
            hf_raise_for_status(response)
            del self._buffer[: self._position]
            self._position = 0
            self._buffer += response.content
            self._fetched = last + 1
        data = bytes(self._buffer[self._position : self._position + n])
        self._position += len(data)
        return data


def fetch_gguf_header(repo: str, token: str | None = HUGGINGFACE_TOKEN) -> tuple[GgufHeader, GgufUpload]:
    """The header of the repo's .gguf file, read from the hub by range (never the weights). StructuralMismatch when the
    repo has no single .gguf file or its header does not parse; StructuralCheckUnavailable when the hub cannot be read."""
    try:
        upload = find_gguf_upload(repo, token)
        return parse_gguf_header(_RangeReader(repo, upload, token).read), upload
    except (StructuralMismatch, GgufFormatError) as e:
        raise StructuralMismatch(str(e)) from e
    except Exception as e:
        raise StructuralCheckUnavailable(f"could not read the GGUF header of {repo}: {e}") from e


def base_checkpoint_facts(base_repo: str, token: str | None) -> tuple[int, bool]:
    """The base's bf16 size in bytes, and whether its checkpoint stores an output head (lm_head.weight)."""
    try:
        metadata = HfApi(token=token).get_safetensors_metadata(base_repo)
    except Exception as e:
        raise StructuralCheckUnavailable(f"could not read safetensors metadata for {base_repo}: {e}") from e
    tensor_names = metadata.weight_map.keys() if metadata.weight_map else ()
    if not tensor_names:
        tensor_names = [name for file in metadata.files_metadata.values() for name in file.tensors]
    stores_output_head = any(name == LM_HEAD_WEIGHT or name.endswith("." + LM_HEAD_WEIGHT) for name in tensor_names)
    return 2 * sum(metadata.parameter_count.values()), stores_output_head


async def expected_gguf_base_for(base_repo: str, token: str | None = HUGGINGFACE_TOKEN, *, decoded: bool = False) -> GgufBase:
    """What every entrant of a GGUF task is held to, from the input it was given (decoded: see expected_gguf_base).
    ValueError for an unsupported base; raises StructuralCheckUnavailable."""
    try:
        base_config = await asyncio.to_thread(fetch_model_config, base_repo, token)
    except StructuralMismatch as e:
        raise ValueError(f"unsupported base model {base_repo}: {e}") from e
    return expected_gguf_base(base_config, *await asyncio.to_thread(base_checkpoint_facts, base_repo, token), decoded=decoded)


async def gguf_submission_failure(
    repo: str, base: GgufBase, spec: QuantGgufSpec, token: str | None = HUGGINGFACE_TOKEN
) -> str | None:
    """Scored-fail reason for a GGUF repo, or None when it passes. Raises StructuralCheckUnavailable."""
    try:
        header, upload = await asyncio.to_thread(fetch_gguf_header, repo, token)
    except StructuralMismatch as e:
        return f"structural: {e}"[:STRUCTURAL_FAILURE_MAX_CHARS]
    return gguf_layout_failure(header, upload.size, base, spec)

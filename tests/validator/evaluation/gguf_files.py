"""Builds GGUF files for tests: a header as llama.cpp writes it (GGUF v3, little-endian) and zeroed tensor data.

Also the tensor list of a plain decoder as convert_hf_to_gguf names it, so a test can hold the layout rule to a model
without a real file, and (converted_metadata, converted_tensors) what convert_hf_to_gguf writes for a real config.json of
the architectures it handles below.
"""

import math
import struct

from validator.evaluation.quant_gguf import GGML_TYPES
from validator.evaluation.quant_gguf import GGUF_DEFAULT_ALIGNMENT
from validator.evaluation.quant_gguf import GGUF_MAGIC
from validator.evaluation.quant_gguf import GgufModelShape
from validator.evaluation.quant_gguf import GgufTensor
from validator.evaluation.quant_gguf import expected_tensor_types


TYPE_IDS: dict[str, int] = {name: type_id for type_id, (name, _, _) in GGML_TYPES.items()}
U32, I32, F32, BOOL, STRING, ARRAY, U64 = 4, 5, 6, 7, 8, 9, 10


def _string(value: str) -> bytes:
    data = value.encode()
    return struct.pack("<Q", len(data)) + data


def _value(value) -> bytes:
    """A metadata value with its type tag: bool, int (u32), float (f32), str, or a list of bool / str / int."""
    if isinstance(value, bool):
        return struct.pack("<I?", BOOL, value)
    if isinstance(value, int):
        return struct.pack("<II", U32, value)
    if isinstance(value, float):
        return struct.pack("<If", F32, value)
    if isinstance(value, str):
        return struct.pack("<I", STRING) + _string(value)
    if value and isinstance(value[0], bool):
        return struct.pack("<IIQ", ARRAY, BOOL, len(value)) + b"".join(struct.pack("<?", item) for item in value)
    if value and isinstance(value[0], str):
        return struct.pack("<IIQ", ARRAY, STRING, len(value)) + b"".join(_string(item) for item in value)
    return struct.pack("<IIQ", ARRAY, I32, len(value)) + b"".join(struct.pack("<i", item) for item in value)


def tensor_bytes(shape: list[int], type_name: str) -> int:
    _, block_values, block_bytes = GGML_TYPES[TYPE_IDS[type_name]]
    count = 1
    for dim in shape:
        count *= dim
    return count // block_values * block_bytes


def gguf_header_bytes(
    metadata: dict, tensors: list[tuple[str, list[int], str | int]], version: int = 3, alignment: int = GGUF_DEFAULT_ALIGNMENT
) -> tuple[bytes, int]:
    """The header (padded to the alignment) and the data bytes its tensors take. A tensor's type is a name or a raw id."""
    out = GGUF_MAGIC + struct.pack("<IQQ", version, len(tensors), len(metadata))
    for key, value in metadata.items():
        out += _string(key) + _value(value)
    offset = 0
    for name, shape, tensor_type in tensors:
        type_id = TYPE_IDS[tensor_type] if isinstance(tensor_type, str) else tensor_type
        out += _string(name) + struct.pack("<I", len(shape)) + b"".join(struct.pack("<Q", dim) for dim in shape)
        out += struct.pack("<IQ", type_id, offset)
        if type_id in GGML_TYPES:
            size = tensor_bytes(shape, GGML_TYPES[type_id][0])
            offset += -(-size // alignment) * alignment
    return out + b"\x00" * (-len(out) % alignment), offset


def gguf_file_bytes(metadata: dict, tensors: list[tuple[str, list[int], str | int]], trailing: int = 0) -> bytes:
    header, data_bytes = gguf_header_bytes(metadata, tensors)
    return header + b"\x00" * (data_bytes + trailing)


def decoder_tensors(n_layer: int, n_embd: int, n_ff: int, n_vocab: int, tied: bool = False) -> list[tuple[str, list[int]]]:
    """(name, ggml shape) of every tensor of a plain decoder; ggml stores an [out, in] weight as [in, out]."""
    tensors: list[tuple[str, list[int]]] = [("token_embd.weight", [n_embd, n_vocab]), ("output_norm.weight", [n_embd])]
    if not tied:
        tensors.append(("output.weight", [n_embd, n_vocab]))
    for layer in range(n_layer):
        block = f"blk.{layer}"
        for name in ("attn_q", "attn_k", "attn_v", "attn_output"):
            tensors.append((f"{block}.{name}.weight", [n_embd, n_embd]))
        tensors.append((f"{block}.ffn_gate.weight", [n_embd, n_ff]))
        tensors.append((f"{block}.ffn_up.weight", [n_embd, n_ff]))
        tensors.append((f"{block}.ffn_down.weight", [n_ff, n_embd]))
        tensors.append((f"{block}.attn_norm.weight", [n_embd]))
        tensors.append((f"{block}.ffn_norm.weight", [n_embd]))
    return tensors


def as_gguf_tensors(tensors: list[tuple[str, list[int]]]) -> list[GgufTensor]:
    return [GgufTensor(name=name, shape=shape, type_id=0, offset=0) for name, shape in tensors]


def typed_tensors(
    file_type: str, tensors: list[tuple[str, list[int]]], model: GgufModelShape, has_imatrix: bool = True
) -> list[tuple[str, list[int], str]]:
    """The tensors with the types llama-quantize gives them for file_type: F32 where it quantises nothing."""
    types = expected_tensor_types(file_type, as_gguf_tensors(tensors), model, has_imatrix)
    return [(name, shape, types.get(name, "F32")) for name, shape in tensors]


# ---- What convert_hf_to_gguf writes for a config.json ----
# Derived by reading convert_hf_to_gguf (conversion/base.py TextModel, llama.py LlamaModel and SmolLM3Model, olmo.py
# Olmo2Model, exaone.py Exaone4Model, phi.py Phi3MiniModel, granite.py GraniteModel) and llama.cpp's loaders
# (src/models/*.cpp) at QUANT_LLAMA_CPP_COMMIT f5e6915c28f10330885fcb9243a93ae98d3115ab, not from a run of the converter.
# GPU check pending: a real conversion and llama-quantize of each test model must give the same header.


def _text_model_metadata(config: dict, arch: str) -> dict:
    """TextModel.set_gguf_parameters for a dense decoder."""
    metadata = {
        f"{arch}.block_count": config["num_hidden_layers"],
        f"{arch}.context_length": config["max_position_embeddings"],
        f"{arch}.embedding_length": config["hidden_size"],
        f"{arch}.feed_forward_length": config["intermediate_size"],
        f"{arch}.attention.head_count": config["num_attention_heads"],
        f"{arch}.attention.head_count_kv": config["num_key_value_heads"],
    }
    rope = config.get("rope_scaling") or {}
    if rope.get("rope_type", rope.get("type")) == "linear":
        metadata[f"{arch}.rope.scaling.type"] = "linear"
        metadata[f"{arch}.rope.scaling.factor"] = float(rope["factor"])
    metadata[f"{arch}.rope.freq_base"] = float(config["rope_theta"])
    if no_rope_layers := config.get("no_rope_layers"):
        metadata[f"{arch}.attention.rope_pattern"] = [bool(value) for value in no_rope_layers]
    metadata[f"{arch}.attention.layer_norm_rms_epsilon"] = float(config["rms_norm_eps"])
    if "head_dim" in config:
        metadata[f"{arch}.attention.key_length"] = config["head_dim"]
        metadata[f"{arch}.attention.value_length"] = config["head_dim"]
    return metadata


def _llama_model_metadata(config: dict, arch: str) -> dict:
    """LlamaModel.set_gguf_parameters: TextModel's keys, the vocabulary size and the rope dimensions."""
    metadata = _text_model_metadata(config, arch)
    metadata[f"{arch}.vocab_size"] = config["vocab_size"]
    metadata[f"{arch}.rope.dimension_count"] = config.get("head_dim", config["hidden_size"] // config["num_attention_heads"])
    return metadata


def _phi3_rope(config: dict) -> tuple[int, int, dict]:
    rope = {**(config.get("rope_scaling") or {})}
    for key in ("partial_rotary_factor", "original_max_position_embeddings"):
        if key in config:
            rope.setdefault(key, config[key])
    rope_dims = int(rope.get("partial_rotary_factor", 1.0) * config["hidden_size"]) // config["num_attention_heads"]
    return rope_dims, rope["original_max_position_embeddings"], rope


def _phi3_metadata(config: dict) -> dict:
    """Phi3MiniModel.set_gguf_parameters and the attention factor of generate_extra_tensors."""
    rope_dims, original, rope = _phi3_rope(config)
    metadata = {
        "phi3.context_length": config["max_position_embeddings"],
        "phi3.rope.scaling.original_context_length": original,
        "phi3.embedding_length": config["hidden_size"],
        "phi3.feed_forward_length": config["intermediate_size"],
        "phi3.block_count": config["num_hidden_layers"],
        "phi3.attention.head_count": config["num_attention_heads"],
        "phi3.attention.head_count_kv": config["num_key_value_heads"],
        "phi3.attention.layer_norm_rms_epsilon": float(config["rms_norm_eps"]),
        "phi3.rope.dimension_count": rope_dims,
        "phi3.rope.freq_base": float(config["rope_theta"]),
        "phi3.attention.sliding_window": config.get("sliding_window") or 0,
    }
    if rope.get("long_factor"):
        scale = config["max_position_embeddings"] / original
        attn_factor = math.sqrt(1 + math.log(scale) / math.log(original)) if scale > 1.0 else 1.0
        metadata["phi3.rope.scaling.attn_factor"] = attn_factor
    return metadata


def _granite_metadata(config: dict) -> dict:
    """GraniteModel.set_gguf_parameters: LlamaModel's keys without head_dim, and the four multipliers."""
    metadata = _llama_model_metadata({key: value for key, value in config.items() if key != "head_dim"}, "granite")
    for config_key, gguf_key in (
        ("attention_multiplier", "attention.scale"),
        ("embedding_multiplier", "embedding_scale"),
        ("residual_multiplier", "residual_scale"),
        ("logits_scaling", "logit_scale"),
    ):
        if config.get(config_key):
            metadata[f"granite.{gguf_key}"] = float(config[config_key])
    return metadata


CONVERTED_ARCHITECTURES = {
    "SmolLM3ForCausalLM": ("smollm3", lambda config: _llama_model_metadata(config, "smollm3")),
    "Olmo2ForCausalLM": ("olmo2", lambda config: _text_model_metadata(config, "olmo2")),
    "Exaone4ForCausalLM": (
        "exaone4",
        lambda config: {**_text_model_metadata(config, "exaone4"), "exaone4.vocab_size": config["vocab_size"]},
    ),
    "Phi3ForCausalLM": ("phi3", _phi3_metadata),
    "GraniteForCausalLM": ("granite", _granite_metadata),
}


def converted_metadata(config: dict) -> dict:
    """The "<architecture>." keys and general.architecture of a conversion of config.json."""
    arch, metadata = CONVERTED_ARCHITECTURES[config["architectures"][0]]
    return {"general.architecture": arch, **metadata(config)}


def converted_tensors(config: dict, stores_output_head: bool = False) -> list[tuple[str, list[int]]]:
    """(name, ggml shape) of every tensor of a conversion of config.json, as llama.cpp's loader for it names them."""
    arch = CONVERTED_ARCHITECTURES[config["architectures"][0]][0]
    n_embd, n_ff, n_vocab = config["hidden_size"], config["intermediate_size"], config["vocab_size"]
    n_head, n_head_kv = config["num_attention_heads"], config["num_key_value_heads"]
    head_dim = n_embd // n_head if arch == "granite" else config.get("head_dim", n_embd // n_head)
    n_q, n_kv = n_head * head_dim, n_head_kv * head_dim
    tensors: list[tuple[str, list[int]]] = [("token_embd.weight", [n_embd, n_vocab]), ("output_norm.weight", [n_embd])]
    if not config.get("tie_word_embeddings") or stores_output_head:
        tensors.append(("output.weight", [n_embd, n_vocab]))
    rope = config.get("rope_scaling") or {}
    if rope.get("rope_type", rope.get("type")) == "llama3":
        tensors.append(("rope_freqs.weight", [head_dim // 2]))
    if arch == "phi3" and rope.get("long_factor"):
        rope_dims = _phi3_rope(config)[0]
        tensors += [("rope_factors_long.weight", [rope_dims // 2]), ("rope_factors_short.weight", [rope_dims // 2])]
    for layer in range(config["num_hidden_layers"]):
        block = f"blk.{layer}"
        if arch == "phi3":
            tensors.append((f"{block}.attn_qkv.weight", [n_embd, n_q + 2 * n_kv]))
        else:
            tensors += [
                (f"{block}.attn_q.weight", [n_embd, n_q]),
                (f"{block}.attn_k.weight", [n_embd, n_kv]),
                (f"{block}.attn_v.weight", [n_embd, n_kv]),
            ]
        tensors.append((f"{block}.attn_output.weight", [n_q, n_embd]))
        if arch == "phi3":
            tensors.append((f"{block}.ffn_up.weight", [n_embd, 2 * n_ff]))
        else:
            tensors += [(f"{block}.ffn_gate.weight", [n_embd, n_ff]), (f"{block}.ffn_up.weight", [n_embd, n_ff])]
        tensors.append((f"{block}.ffn_down.weight", [n_ff, n_embd]))
        if arch in ("olmo2", "exaone4"):
            # olmo2 normalises q and k over the full width, exaone4 per head.
            q_norm, k_norm = ([n_q], [n_kv]) if arch == "olmo2" else ([head_dim], [head_dim])
            tensors += [
                (f"{block}.attn_q_norm.weight", q_norm),
                (f"{block}.attn_k_norm.weight", k_norm),
                (f"{block}.post_attention_norm.weight", [n_embd]),
                (f"{block}.post_ffw_norm.weight", [n_embd]),
            ]
        else:
            tensors += [(f"{block}.attn_norm.weight", [n_embd]), (f"{block}.ffn_norm.weight", [n_embd])]
    return tensors

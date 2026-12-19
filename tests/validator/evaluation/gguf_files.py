"""Builds GGUF files for tests: a header as llama.cpp writes it (GGUF v3, little-endian) and zeroed tensor data.

Also the tensor list of a plain decoder as convert_hf_to_gguf names it, so a test can hold the layout rule to a model
without a real file.
"""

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
    """A metadata value with its type tag: bool, int (u32), float (f32), str, or a list of str / int."""
    if isinstance(value, bool):
        return struct.pack("<I?", BOOL, value)
    if isinstance(value, int):
        return struct.pack("<II", U32, value)
    if isinstance(value, float):
        return struct.pack("<If", F32, value)
    if isinstance(value, str):
        return struct.pack("<I", STRING) + _string(value)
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

"""GGUF decode: turn a GGUF upload back into the bf16 checkpoint it stands for, so vLLM can grade it.

An Affine compression task is graded on generations in vLLM (evaluators/quant_grade.py), which cannot load a .gguf file.
The evaluator downloads the upload, holds it to the layout check (quant_llamacpp.fetch_gguf_file, quant_gguf), and then
rebuilds every tensor of the input model from the file:

- Values: every tensor is dequantised as llama.cpp reads it, by gguf-py's own dequantisation at QUANT_LLAMA_CPP_COMMIT
  (gguf.quants.dequantize, installed from the vendored copy in the pinned llama-cpp-python release), in float32, and
  rounded to bf16 once. A BF16, F16 or F32 tensor of the file is exact in float32, so a bf16 conversion decodes to the
  input model's own values.
- Names and layout: convert_hf_to_gguf.py at that commit, run backwards. The input model's own tensor list (its
  safetensors headers) is put through the converter's name mapping (gguf-py's TensorNameMap for the architecture, after
  the converter's renames), and each tensor is taken back out of the file with the converter's transform undone:
  - llama, smollm3, granite: the rotary permutation of q_proj and k_proj (LlamaModel.permute);
  - gemma2, gemma3: the norm weights, stored + 1;
  - qwen35 (Qwen3_5TextModel): the norms other than the Gated DeltaNet output norm, stored + 1; A_log, stored as
    ssm_a = -exp(A_log); the conv1d kernel, stored without its unit dim; the value heads of a Gated DeltaNet layer,
    stored in tiled order when it has more value than key heads (_LinearAttentionVReorderBase); and the pairs the converter
    joins into one tensor (attn_qkv + attn_gate as attn_qkv_gate, ssm_beta + ssm_alpha as ssm_beta_alpha), split again;
  - any architecture: attn_q, attn_k and attn_v joined into attn_qkv (--fuse-qkv), split again;
  - qwen2, qwen3, olmo2, exaone4, phi3: names only.
  A tied input model whose checkpoint stores lm_head.weight takes it from token_embd when the file has no output.weight,
  as llama.cpp runs such a file. rope_freqs and the rope factors are derived from config.json, which the decoded model
  keeps, so they are not read.
- Every tensor of the file must be used and every tensor of the input model found with its own shape; otherwise the upload
  is not decodable (GgufDecodeInvalid, a scored fail). So is an ssm_a with a value that is not negative (no A_log gives it).

The result is a model directory under the input model's own config.json and tokenizer, written bf16 like a decoded MLX
model (quant_mlx_decode), which vLLM grades like any bf16 model.

Runs in the quant evaluator image (torch, safetensors, gguf); imported only when a GGUF repo is decoded.
"""

import logging
from pathlib import Path

import gguf
import numpy as np
import torch
from huggingface_hub import snapshot_download
from pydantic import BaseModel

import validator.evaluation.constants as vcst
from core.models.quant_models import QuantGgufSpec
from validator.evaluation.quant_artifacts import BASE_WEIGHT_PATTERNS
from validator.evaluation.quant_artifacts import STALE_INDEX_PATTERN
from validator.evaluation.quant_gguf import GGML_TYPES
from validator.evaluation.quant_gguf import GGUF_ARCHITECTURES
from validator.evaluation.quant_gguf import OUTPUT_WEIGHT
from validator.evaluation.quant_gguf import ROPE_FACTORS
from validator.evaluation.quant_gguf import ROPE_FREQS
from validator.evaluation.quant_gguf import TOKEN_EMBD
from validator.evaluation.quant_gguf import GgufFormatError
from validator.evaluation.quant_gguf import GgufHeader
from validator.evaluation.quant_gguf import GgufTensor
from validator.evaluation.quant_llamacpp import GgufSubmissionInvalid
from validator.evaluation.quant_llamacpp import fetch_gguf_file
from validator.evaluation.quant_llamacpp import read_gguf_header
from validator.evaluation.quant_mlx_decode import DecodedWriter
from validator.evaluation.quant_structure import MAX_REPORTED_NAMES
from validator.evaluation.quant_structure import TensorSet
from validator.evaluation.quant_structure import fetch_model_config
from validator.evaluation.quant_structure import fetch_tensor_set


logger = logging.getLogger(__name__)

# Values dequantised per step, to bound the float32 working memory of a large tensor (an embedding).
DEQUANT_CHUNK_VALUES = 1 << 24
LM_HEAD_WEIGHT = "lm_head.weight"
# Tensors of the input model the converter never writes (convert_hf_to_gguf prepare_tensors): not written back either.
CONVERTER_SKIPPED_SUFFIXES = (".attention.masked_bias", ".attention.bias", ".rotary_emb.inv_freq")
# Tensors a file may hold that the decoded model does not read: computed from config.json, which it keeps.
DERIVED_TENSORS = frozenset({ROPE_FREQS}) | ROPE_FACTORS
# Architectures whose converter is LlamaModel with undo_permute: q_proj and k_proj are stored rotary-permuted.
ROPE_PERMUTED_ARCHITECTURES = frozenset({"llama", "smollm3", "granite"})
# Architectures whose converter stores every *norm.weight + 1 (Gemma's RMSNorm scales by 1 + weight).
GEMMA_ARCHITECTURES = frozenset({"gemma2", "gemma3"})
QWEN35 = "qwen35"
QWEN35_GATED_NORM = "linear_attn.norm.weight"
# Tensors the converter joins along their rows, by the joined tensor's name (without "blk.N."): the parts in order.
JOINED_TENSORS: dict[str, tuple[str, ...]] = {
    "attn_qkv_gate": ("attn_qkv", "attn_gate"),
    "ssm_beta_alpha": ("ssm_beta", "ssm_alpha"),
    "attn_qkv": ("attn_q", "attn_k", "attn_v"),
}


class GgufDecodeInvalid(GgufSubmissionInvalid):
    """The file passed the layout check but does not hold the input model's tensors: the miner's scored fail."""


class VHeadOrder(BaseModel):
    """_LinearAttentionVReorderBase's value-head reorder of one tensor: along dim, from start on, heads stored tiled
    ([v_per_k, k_heads, head_dim]) instead of grouped by key head ([k_heads, v_per_k, head_dim])."""

    dim: int
    start: int
    k_heads: int
    v_per_k: int
    head_dim: int


class TensorPlan(BaseModel):
    """Where one tensor of the input model is in the file and how the converter changed it on the way in."""

    name: str
    shape: list[int]
    source: str
    # Rows [first_row, first_row + n_rows) of a source the converter joined; n_rows None takes the whole source.
    first_row: int = 0
    n_rows: int | None = None
    norm_shift: float = 0.0
    # The source is ssm_a = -exp(A_log).
    neg_exp: bool = False
    # LlamaModel.permute with this head count.
    rope_heads: int | None = None
    v_heads: VHeadOrder | None = None

    @property
    def in_float32(self) -> bool:
        """Values the converter computed on: undone in float32 before the one rounding to bf16."""
        return self.norm_shift != 0.0 or self.neg_exp


def _is_lm_head(name: str) -> bool:
    return name == LM_HEAD_WEIGHT or name.endswith("." + LM_HEAD_WEIGHT)


def _numel(shape: list[int]) -> int:
    count = 1
    for dim in shape:
        count *= dim
    return count


def _gguf_arch(architecture: str) -> gguf.MODEL_ARCH:
    by_name = {name: arch for arch, name in gguf.MODEL_ARCH_NAMES.items()}
    if architecture not in by_name:
        raise RuntimeError(f"gguf-py has no architecture {architecture!r}")
    return by_name[architecture]


def base_architecture(base_config: dict) -> str:
    """The llama.cpp architecture of the input model (quant_gguf.GGUF_ARCHITECTURES)."""
    architectures = base_config.get("architectures")
    hf_architecture = architectures[0] if isinstance(architectures, list) and len(architectures) == 1 else None
    if hf_architecture not in GGUF_ARCHITECTURES:
        raise ValueError(f"config.json architectures {architectures!r} is not supported for GGUF tasks")
    return GGUF_ARCHITECTURES[hf_architecture]


def converted_name(name: str, architecture: str, tensor_map: gguf.TensorNameMap) -> str | None:
    """The name convert_hf_to_gguf writes the input model's tensor under, or None when it does not write it.

    The converter's own renames first (filter_tensors, modify_tensors), then gguf-py's TensorNameMap as map_tensor_name
    uses it. A tensor it would not map is a base the converter refuses: RuntimeError, never the miner's fault."""
    if name.endswith(CONVERTER_SKIPPED_SUFFIXES):
        return None
    mapped = name.replace("language_model.", "")
    if architecture in ROPE_PERMUTED_ARCHITECTURES:
        mapped = mapped.replace("text_model.", "")
    if architecture == "gemma2" and mapped == LM_HEAD_WEIGHT:
        return None
    if architecture == QWEN35 and mapped.endswith(".dt_bias"):
        mapped = mapped.rpartition(".dt_bias")[0] + ".dt_proj.bias"
    gguf_name = tensor_map.get_name(mapped, try_suffixes=(".weight", ".bias"))
    if gguf_name is None:
        raise RuntimeError(f"convert_hf_to_gguf cannot map the input model's tensor {name!r}")
    return gguf_name


def _converted_shape(name: str, shape: list[int]) -> list[int]:
    """The shape the converter writes a tensor in (numpy order): Qwen3NextModel drops the conv1d kernel's unit dim."""
    if "conv1d" in name:
        return [dim for dim in shape if dim != 1] or [1]
    return list(shape)


def _transforms(name: str, architecture: str, base_config: dict) -> dict:
    """The TensorPlan fields that undo what the converter did to the input model's tensor `name`."""
    fields: dict = {}
    if architecture in ROPE_PERMUTED_ARCHITECTURES:
        n_head = base_config["num_attention_heads"]
        if name.endswith("q_proj.weight"):
            fields["rope_heads"] = n_head
        elif name.endswith("k_proj.weight"):
            fields["rope_heads"] = base_config.get("num_key_value_heads") or n_head
    elif architecture in GEMMA_ARCHITECTURES:
        if name.endswith("norm.weight"):
            fields["norm_shift"] = 1.0
    elif architecture == QWEN35:
        if name.endswith("norm.weight") and not name.endswith(QWEN35_GATED_NORM):
            fields["norm_shift"] = 1.0
        if name.endswith(".A_log"):
            fields["neg_exp"] = True
        order = _qwen35_v_heads(name, base_config)
        if order is not None:
            fields["v_heads"] = order
    return fields


def _qwen35_v_heads(name: str, base_config: dict) -> VHeadOrder | None:
    """_LinearAttentionVReorderBase.modify_tensors: which part of a Gated DeltaNet tensor holds value heads stored tiled."""
    k_heads, v_heads = base_config.get("linear_num_key_heads", 0), base_config.get("linear_num_value_heads", 0)
    if not k_heads or not v_heads or k_heads == v_heads or "linear_attn." not in name:
        return None
    key_dim, value_dim = base_config["linear_key_head_dim"], base_config["linear_value_head_dim"]
    order = {"k_heads": k_heads, "v_per_k": v_heads // k_heads}
    if ".in_proj_qkv." in name:
        return VHeadOrder(dim=0, start=2 * key_dim * k_heads, head_dim=value_dim, **order)
    if ".in_proj_z." in name:
        return VHeadOrder(dim=0, start=0, head_dim=value_dim, **order)
    if ".in_proj_b." in name or ".in_proj_a." in name or ".A_log" in name or ".dt_bias" in name:
        return VHeadOrder(dim=0, start=0, head_dim=1, **order)
    if ".conv1d" in name:
        return VHeadOrder(dim=0, start=2 * key_dim * k_heads, head_dim=value_dim, **order)
    if ".out_proj." in name:
        return VHeadOrder(dim=1, start=0, head_dim=value_dim, **order)
    return None


def _ggml_shape(shape: list[int]) -> list[int]:
    """numpy order (rows first) to ggml order (row length first)."""
    return list(reversed(shape))


def _joined_source(gguf_name: str, present: dict[str, GgufTensor]) -> tuple[str, tuple[str, ...]] | None:
    """The joined tensor of the file that holds gguf_name as one of its parts, with the parts in order."""
    parts = gguf_name.split(".")
    if len(parts) < 3 or parts[0] != "blk":
        return None
    block, leaf, suffix = ".".join(parts[:2]), parts[2], "".join(f".{part}" for part in parts[3:])
    for joined, members in JOINED_TENSORS.items():
        if leaf in members and f"{block}.{joined}{suffix}" in present:
            return f"{block}.{joined}{suffix}", tuple(f"{block}.{member}{suffix}" for member in members)
    return None


def check_gguf_py_names() -> None:
    """RuntimeError unless the installed gguf-py knows every architecture of GGUF_ARCHITECTURES and, for qwen35, every
    tensor the decode splits (JOINED_TENSORS: the joined names and their parts). Run when the evaluator image is built, so
    a gguf-py from another commit fails the build instead of every Qwen 3.5 decode."""
    for architecture in sorted(set(GGUF_ARCHITECTURES.values())):
        _gguf_arch(architecture)
    qwen35_names = {gguf.TENSOR_NAMES[tensor] for tensor in gguf.MODEL_TENSORS[_gguf_arch(QWEN35)]}
    needed = {name for joined, members in JOINED_TENSORS.items() for name in (joined, *members)}
    missing = sorted(name for name in needed if f"blk.{{bid}}.{name}" not in qwen35_names)
    if missing:
        raise RuntimeError(f"gguf-py's {QWEN35} has no tensors {missing}")


def decode_plan(header: GgufHeader, base: TensorSet, base_config: dict) -> list[TensorPlan]:
    """Where every tensor of the input model is in the file. GgufDecodeInvalid when the file's tensors are not the
    input model's (one missing, one left over, a shape that is not the converter's)."""
    architecture = base_architecture(base_config)
    n_blocks = base_config["num_hidden_layers"] + (base_config.get("mtp_num_hidden_layers") or 0)
    tensor_map = gguf.get_tensor_name_map(_gguf_arch(architecture), n_blocks)
    present = {tensor.name: tensor for tensor in header.tensors}
    names = {name: converted_name(name, architecture, tensor_map) for name in sorted(base.tensors)}
    # The converted (numpy-order) shape of every tensor the converter writes, by its name in the file.
    converted = {gguf_name: _converted_shape(name, base.tensors[name].shape) for name, gguf_name in names.items() if gguf_name}
    tied = base_config.get("tie_word_embeddings") is True
    plans: list[TensorPlan] = []
    problems: list[str] = []
    for name, gguf_name in names.items():
        shape = base.tensors[name].shape
        if gguf_name is None and not (_is_lm_head(name) and tied):
            continue
        fields = _transforms(name, architecture, base_config)
        if _is_lm_head(name) and tied and OUTPUT_WEIGHT in present:
            problems.append(f"{OUTPUT_WEIGHT} is stored, but the input model ties it to {TOKEN_EMBD}")
            continue
        if gguf_name in present:
            plans.append(TensorPlan(name=name, shape=shape, source=gguf_name, **fields))
            continue
        if _is_lm_head(name) and (gguf_name is None or gguf_name == OUTPUT_WEIGHT):
            if tied and TOKEN_EMBD in present:
                plans.append(TensorPlan(name=name, shape=shape, source=TOKEN_EMBD))
            else:
                problems.append(f"{OUTPUT_WEIGHT} is missing; the input model does not tie it to {TOKEN_EMBD}")
            continue
        joined = _joined_source(gguf_name, present)
        if joined is None:
            problems.append(f"{gguf_name} (the input model's {name}) is missing")
            continue
        source, members = joined
        if any(member not in converted for member in members):
            problems.append(f"{source} joins tensors the input model does not have")
            continue
        first_row = sum(converted[member][0] for member in members[: members.index(gguf_name)])
        plans.append(
            TensorPlan(name=name, shape=shape, source=source, first_row=first_row, n_rows=converted[gguf_name][0], **fields)
        )
    used = {plan.source for plan in plans}
    for tensor in header.tensors:
        if tensor.name not in used and tensor.name not in DERIVED_TENSORS:
            problems.append(f"{tensor.name} is not a tensor of a conversion of the input model")
    problems += _shape_problems(plans, present, converted)
    if problems:
        shown = "; ".join(problems[:MAX_REPORTED_NAMES])
        raise GgufDecodeInvalid(f"structural: {len(problems)} tensors do not decode to the input model: {shown}")
    return plans


def _shape_problems(plans: list[TensorPlan], present: dict[str, GgufTensor], converted: dict[str, list[int]]) -> list[str]:
    """A source whose shape is not what the converter writes for the input model, or a type the decode cannot read."""
    expected: dict[str, list[int]] = {}
    for plan in plans:
        if plan.source == TOKEN_EMBD and _is_lm_head(plan.name):
            continue
        own = converted.get(plan.source)
        if plan.n_rows is None:
            expected[plan.source] = own if own is not None else _converted_shape(plan.name, plan.shape)
        else:
            rows = max(plan.first_row + plan.n_rows, expected.get(plan.source, [0])[0])
            expected[plan.source] = [rows, *_converted_shape(plan.name, plan.shape)[1:]]
    problems = []
    for source, shape in sorted(expected.items()):
        tensor = present[source]
        if tensor.type_id not in GGML_TYPES:
            problems.append(f"{source} has type {tensor.type_id}, which the decode does not read")
        elif _trimmed(_ggml_shape(shape)) != _trimmed(tensor.shape):
            problems.append(f"{source} is {tensor.shape}, a conversion of the input model writes {_ggml_shape(shape)}")
    return problems


def _trimmed(shape: list[int]) -> list[int]:
    """A ggml shape without trailing dimensions of 1 (a 1-D tensor stays 1-D)."""
    dims = list(shape)
    while len(dims) > 1 and dims[-1] == 1:
        dims.pop()
    return dims


def dequantise_tensor(path: Path, header: GgufHeader, tensor: GgufTensor, dtype: torch.dtype) -> torch.Tensor:
    """The tensor's values in numpy order (rows first), dequantised by gguf-py in float32 a chunk of rows at a time and
    cast to dtype (bf16: rounded once)."""
    _, block_values, block_bytes = GGML_TYPES[tensor.type_id]
    row_length = tensor.shape[0]
    rows = tensor.n_values // row_length
    raw = np.memmap(
        path,
        dtype=np.uint8,
        mode="r",
        offset=header.data_start + tensor.offset,
        shape=(rows, row_length // block_values * block_bytes),
    )
    qtype = gguf.GGMLQuantizationType(tensor.type_id)
    values = torch.empty((rows, row_length), dtype=dtype)
    rows_per_step = max(1, DEQUANT_CHUNK_VALUES // row_length)
    for first in range(0, rows, rows_per_step):
        chunk = gguf.quants.dequantize(np.array(raw[first : first + rows_per_step]), qtype)
        values[first : first + rows_per_step] = torch.from_numpy(np.asarray(chunk, dtype=np.float32)).to(dtype)
    del raw
    return values.reshape(list(reversed(_trimmed(tensor.shape))))


def _undo_rope_permute(weights: torch.Tensor, n_head: int) -> torch.Tensor:
    """The inverse of LlamaModel.permute: (n_head, 2, d // n_head // 2) back to (n_head, d // n_head // 2, 2) per head."""
    rows = weights.shape[0]
    return weights.reshape(n_head, rows // n_head // 2, 2, *weights.shape[1:]).swapaxes(1, 2).reshape(weights.shape)


def _undo_v_reorder(values: torch.Tensor, order: VHeadOrder) -> torch.Tensor:
    """The inverse of _LinearAttentionVReorderBase._reorder_v_heads on the part of values from order.start on."""
    dim, start = order.dim, order.start
    kept, tiled = values.narrow(dim, 0, start), values.narrow(dim, start, values.shape[dim] - start)
    shape = list(tiled.shape)
    grouped = tiled.reshape(shape[:dim] + [order.v_per_k, order.k_heads, order.head_dim] + shape[dim + 1 :])
    grouped = grouped.transpose(dim, dim + 1).contiguous().reshape(shape)
    return torch.cat([kept, grouped], dim=dim)


def decode_tensor(plan: TensorPlan, source: torch.Tensor) -> torch.Tensor:
    """The input model's tensor from its source's dequantised values (float32 when plan.in_float32, else bf16), in
    storage of its own (a source can hold several tensors, and safetensors writes no shared storage)."""
    values = source
    if plan.n_rows is not None:
        values = values[plan.first_row : plan.first_row + plan.n_rows]
    if plan.norm_shift:
        values = values - plan.norm_shift
    if plan.neg_exp:
        if not bool(torch.all(values < 0)):
            raise GgufDecodeInvalid(f"structural: {plan.source} holds a value that is not negative; no A_log gives it")
        values = torch.log(-values.to(torch.float64))
    if plan.rope_heads is not None:
        values = _undo_rope_permute(values, plan.rope_heads)
    if plan.v_heads is not None:
        values = _undo_v_reorder(values, plan.v_heads)
    if _numel(list(values.shape)) != _numel(plan.shape):
        raise GgufDecodeInvalid(f"structural: {plan.source} does not hold the input model's {plan.name} {plan.shape}")
    values = values.reshape(plan.shape).to(torch.bfloat16).contiguous()
    if not bool(torch.isfinite(values).all()):
        raise GgufDecodeInvalid(f"structural: {plan.source} decodes to a value that is not finite in {plan.name}")
    return values.clone() if values.untyped_storage().data_ptr() == source.untyped_storage().data_ptr() else values


def decode_gguf_file(
    path: Path,
    base: TensorSet,
    base_config: dict,
    dest: Path,
    max_shard_bytes: int = vcst.QUANT_GGUF_DECODED_SHARD_BYTES,
) -> None:
    """Write the bf16 weights of the input model a GGUF file stands for into dest. GgufDecodeInvalid when the file does
    not hold them (decode_plan)."""
    try:
        header = read_gguf_header(path)
    except GgufFormatError as e:
        raise GgufDecodeInvalid(f"structural: {e}") from e
    present = {tensor.name: tensor for tensor in header.tensors}
    plans = decode_plan(header, base, base_config)
    writer = DecodedWriter(dest, max_shard_bytes)
    cached: tuple[tuple[str, torch.dtype], torch.Tensor] | None = None
    # By source, so the parts of a joined tensor are cut from one dequantisation.
    for plan in sorted(plans, key=lambda plan: (plan.source, plan.in_float32, plan.first_row)):
        dtype = torch.float32 if plan.in_float32 else torch.bfloat16
        if cached is None or cached[0] != (plan.source, dtype):
            cached = None  # release the previous source before dequantising the next
            cached = ((plan.source, dtype), dequantise_tensor(path, header, present[plan.source], dtype))
        writer.add(plan.name, decode_tensor(plan, cached[1]))
    writer.flush()


def materialise_gguf_model(
    original_model: str, repo: str, spec: QuantGgufSpec, download_dir: Path, dest: Path, token: str | None
) -> Path:
    """Download repo's .gguf file, hold it to the task's layout and build the decoded bf16 model dir in dest.

    Raises GgufSubmissionInvalid (GgufDecodeInvalid included) when the upload is not the task's file type or does not
    hold the input model (a scored fail). Anything else (the hub, the input model, the disk) is not the miner's: it
    propagates as an evaluation error.
    """
    path = fetch_gguf_file(original_model, repo, spec, download_dir, token, decoded=True)
    base = fetch_tensor_set(original_model, token)
    base_config = fetch_model_config(original_model, token)
    snapshot_download(original_model, local_dir=dest, ignore_patterns=BASE_WEIGHT_PATTERNS, token=token)
    for stale_index in dest.glob(STALE_INDEX_PATTERN):
        stale_index.unlink()
    decode_gguf_file(path, base, base_config, dest)
    logger.info(f"Decoded {repo} ({spec.name}) to bf16 in {dest}")
    return dest

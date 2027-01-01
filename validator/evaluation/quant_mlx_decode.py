"""MLX decode: turn an MLX affine checkpoint into the bf16 model it stands for, so the fixed-task loss path can score it.

The evaluator has no MLX runtime. It downloads the upload, repeats the layout check on the files it actually got
(quant_mlx.mlx_layout_failure), and rebuilds every quantised weight as MLX reads it:

    w[row, j] = scales[row, j // group_size] * q[row, j] + biases[row, j // group_size]

q is unpacked from the uint32 `weight` as MLX packs it: each row is one little-endian bitstream, value j in bits [j *
bits, (j + 1) * bits), so a 3-bit value can straddle two words. The product is taken in float32 and stored bf16 (so it
can differ from MLX's own dequantize by one rounding step), the dtype every compression task is scored in. Tensors
stored float are cast to bf16. The result is a model directory under the input model's own config and tokenizer (as a
decoded freeform model is), which vLLM scores like any bf16 model: the same rows, the same engine and the same loss as
every other task, pre-tokenised general rows included.

Runs in the quant evaluator image (torch, safetensors); imported only when an MLX repo is scored.
"""

import json
import logging
import re
from pathlib import Path
from typing import NamedTuple

import torch
from huggingface_hub import HfApi
from huggingface_hub import snapshot_download
from safetensors import SafetensorError
from safetensors import safe_open
from safetensors.torch import save_file

import validator.evaluation.constants as vcst
from core.models.quant_models import QUANT_PACK_WORD_BITS
from core.models.quant_models import QuantMlxSpec
from validator.evaluation.quant_artifacts import BASE_WEIGHT_PATTERNS
from validator.evaluation.quant_artifacts import STALE_INDEX_PATTERN
from validator.evaluation.quant_mlx import MLX_BIASES
from validator.evaluation.quant_mlx import MLX_LM_NORM_SHIFT
from validator.evaluation.quant_mlx import MLX_SCALES
from validator.evaluation.quant_mlx import MLX_WEIGHT
from validator.evaluation.quant_mlx import MlxBase
from validator.evaluation.quant_mlx import MlxStoredLayout
from validator.evaluation.quant_mlx import expected_mlx_base
from validator.evaluation.quant_mlx import mlx_layout_failure
from validator.evaluation.quant_mlx import mlx_quantised_layers
from validator.evaluation.quant_mlx import stored_layout
from validator.evaluation.quant_structure import CONFIG_FILENAME
from validator.evaluation.quant_structure import TensorSet
from validator.evaluation.quant_structure import TensorSpec
from validator.evaluation.quant_structure import fetch_model_config
from validator.evaluation.quant_structure import fetch_tensor_set


logger = logging.getLogger(__name__)

SAFETENSORS_SUFFIX = ".safetensors"
SAFETENSORS_PATTERN = f"*{SAFETENSORS_SUFFIX}"
# Shard names are passed to the hub download as patterns: nothing a glob could read as a wildcard.
SHARD_NAME = re.compile(r"[A-Za-z0-9._-]+")
DECODED_SHARD_NAME = "model-{index:05d}.safetensors"
BF16_BYTES = 2
# Values unpacked per step, to bound the int64 working memory of a large layer (an embedding).
UNPACK_CHUNK_VALUES = 1 << 24


class MlxSubmissionInvalid(Exception):
    """The upload cannot be decoded as the task's MLX format: the miner's scored fail, with the reason."""


def unpack_mlx_weight(packed: torch.Tensor, bits: int, in_features: int) -> torch.Tensor:
    """The quantised values [rows, in_features] (int64, each in [0, 2**bits)) of a packed uint32 weight [rows, words].

    Each row is read as one little-endian bitstream. Value j starts at bit j * bits: in word (j * bits) // 32 at offset
    (j * bits) % 32, and continues in the next word when it does not fit (3-bit only).
    """
    words = packed.to(torch.int64) & 0xFFFFFFFF
    if words.ndim != 2 or words.shape[1] * QUANT_PACK_WORD_BITS != in_features * bits:
        raise MlxSubmissionInvalid(f"packed weight {list(packed.shape)} does not hold {in_features} values of {bits} bits")
    start = torch.arange(in_features, dtype=torch.int64) * bits
    word, offset = start // QUANT_PACK_WORD_BITS, start % QUANT_PACK_WORD_BITS
    next_word = torch.clamp(word + 1, max=words.shape[1] - 1)
    low = words[:, word] >> offset
    # Shifted past bit `bits` whenever the value does not straddle, so the mask drops it.
    high = words[:, next_word] << (QUANT_PACK_WORD_BITS - offset)
    return (low | high) & ((1 << bits) - 1)


def dequantise_mlx_weight(packed: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, spec: QuantMlxSpec) -> torch.Tensor:
    """The bf16 weight [out, in] an MLX layer stands for: scales * q + biases per group.

    Computed in float32 and rounded to bf16 once, so it can differ from MLX's own dequantize (in the stored dtype) by a
    rounding step (1 bf16 ulp on the GPU test of all 9 formats).
    """
    out_features, groups = scales.shape
    in_features = groups * spec.group_size
    scales, biases = scales.to(torch.float32), biases.to(torch.float32)
    decoded = torch.empty((out_features, in_features), dtype=torch.bfloat16)
    rows_per_step = max(1, UNPACK_CHUNK_VALUES // in_features)
    for first in range(0, out_features, rows_per_step):
        rows = slice(first, first + rows_per_step)
        q = unpack_mlx_weight(packed[rows], spec.bits, in_features).to(torch.float32)
        q = q.view(-1, groups, spec.group_size)
        weight = scales[rows].unsqueeze(-1) * q + biases[rows].unsqueeze(-1)
        decoded[rows] = weight.view(-1, in_features).to(torch.bfloat16)
    return decoded


def local_tensor_files(directory: Path) -> dict[str, Path]:
    """Which top-level safetensors file of directory holds each tensor. A name stored twice is invalid."""
    files: dict[str, Path] = {}
    for path in sorted(directory.glob(SAFETENSORS_PATTERN)):
        try:
            with safe_open(str(path), framework="pt") as shard:
                names = list(shard.keys())
        except SafetensorError as e:
            raise MlxSubmissionInvalid(f"{path.name} is not a readable safetensors file: {e}") from e
        for name in names:
            if name in files:
                raise MlxSubmissionInvalid(f"{name} is stored in both {files[name].name} and {path.name}")
            files[name] = path
    if not files:
        raise MlxSubmissionInvalid("no safetensors weights")
    return files


def local_tensor_set(files: dict[str, Path]) -> TensorSet:
    """The tensor set of downloaded shards, from their headers."""
    tensors: dict[str, TensorSpec] = {}
    for path in sorted(set(files.values())):
        with safe_open(str(path), framework="pt") as shard:
            for name in shard.keys():
                entry = shard.get_slice(name)
                tensors[name] = TensorSpec(dtype=entry.get_dtype(), shape=list(entry.get_shape()))
    return TensorSet(tensors=tensors)


class _Shards:
    """Reads tensors by base name across shards, keeping one file open at a time, undoing mlx_lm's own layout (a stored
    name, a [C, K, 1] conv1d weight, a norm weight stored + 1.0) where the submission uses it."""

    def __init__(self, files: dict[str, Path], layout: MlxStoredLayout) -> None:
        self._files, self._layout = files, layout

    def get(self, name: str) -> torch.Tensor:
        stored = self._layout.stored_name(name)
        try:
            with safe_open(str(self._files[stored]), framework="pt") as shard:
                tensor = shard.get_tensor(stored)
        except SafetensorError as e:
            raise MlxSubmissionInvalid(f"{stored} could not be read: {e}") from e
        if name in self._layout.transposed:
            tensor = tensor.transpose(1, 2).contiguous()
        if name in self._layout.shifted:
            tensor = tensor.to(torch.float32) - MLX_LM_NORM_SHIFT  # rounded once, by the caller's bf16 cast
        return tensor


class _DecodedWriter:
    """Writes decoded tensors as bf16 safetensors shards of at most max_bytes each."""

    def __init__(self, dest: Path, max_bytes: int) -> None:
        self._dest, self._max_bytes = dest, max_bytes
        self._pending: dict[str, torch.Tensor] = {}
        self._pending_bytes = 0
        self._written = 0

    def add(self, name: str, tensor: torch.Tensor) -> None:
        size = tensor.numel() * BF16_BYTES
        if self._pending and self._pending_bytes + size > self._max_bytes:
            self.flush()
        self._pending[name] = tensor
        self._pending_bytes += size

    def flush(self) -> None:
        if not self._pending:
            return
        self._written += 1
        save_file(self._pending, str(self._dest / DECODED_SHARD_NAME.format(index=self._written)), metadata={"format": "pt"})
        self._pending, self._pending_bytes = {}, 0


def decode_mlx_checkpoint(
    files: dict[str, Path],
    dest: Path,
    base: MlxBase,
    spec: QuantMlxSpec,
    max_shard_bytes: int = vcst.QUANT_MLX_DECODED_SHARD_BYTES,
) -> None:
    """Write the bf16 model of a checkpoint that passed the layout check into dest (weights only).

    Every tensor the base has is written under its own name, in the base's layout; a tied base's stored head is
    dropped."""
    view = stored_layout(local_tensor_set(files), base)
    if isinstance(view, str):
        raise MlxSubmissionInvalid(view)
    actual, layout = view
    shards = _Shards(files, layout)
    writer = _DecodedWriter(dest, max_shard_bytes)
    quantised = set(mlx_quantised_layers(actual, base))
    for prefix in [*base.linear, *base.either]:
        name = f"{prefix}.{MLX_WEIGHT}"
        if prefix in quantised:
            weight = dequantise_mlx_weight(
                shards.get(name), shards.get(f"{prefix}.{MLX_SCALES}"), shards.get(f"{prefix}.{MLX_BIASES}"), spec
            )
        else:
            weight = shards.get(name).to(torch.bfloat16)
        writer.add(name, weight)
    for name in base.unquantised:
        writer.add(name, shards.get(name).to(torch.bfloat16))
    writer.flush()


def mlx_max_upload_bytes(base: TensorSet) -> int:
    """The most safetensors bytes an upload may hold: the base stored bf16, with headroom for headers. A checkpoint in any
    of the formats is smaller."""
    values = sum(_numel(tensor.shape) for tensor in base.tensors.values())
    return int(values * BF16_BYTES * vcst.QUANT_MLX_UPLOAD_BYTES_HEADROOM) + vcst.QUANT_MLX_UPLOAD_BYTES_SLACK


def _numel(shape: list[int]) -> int:
    count = 1
    for dim in shape:
        count *= dim
    return count


class UploadListing(NamedTuple):
    """What the evaluator downloads of a miner repo: its top-level safetensors sizes, at one pinned commit."""

    files: dict[str, int]
    revision: str


def _upload_files(repo: str, token: str | None) -> UploadListing:
    """The size of each top-level safetensors file of the repo, and the commit they were read at.

    Only these (and config.json) are downloaded, from that commit, so a push after this listing cannot add bytes.
    """
    info = HfApi(token=token).model_info(repo, files_metadata=True)
    files: dict[str, int] = {}
    for sibling in info.siblings or []:
        name = sibling.rfilename
        if name == CONFIG_FILENAME and sibling.size is not None and sibling.size > vcst.QUANT_CONFIG_MAX_BYTES:
            raise MlxSubmissionInvalid(f"{CONFIG_FILENAME} is over the {vcst.QUANT_CONFIG_MAX_BYTES} byte cap")
        if "/" in name or not name.endswith(SAFETENSORS_SUFFIX):
            continue
        if not SHARD_NAME.fullmatch(name):
            raise MlxSubmissionInvalid(f"safetensors file name {name[:80]!r} has characters outside letters, digits, . _ -")
        if sibling.size is None:
            raise RuntimeError(f"the hub reports no size for {repo}/{name}")
        files[name] = sibling.size
    if not files:
        raise MlxSubmissionInvalid("no safetensors weights")
    revision = getattr(info, "sha", None)
    if not revision:
        raise RuntimeError(f"the hub reports no commit for {repo}")
    return UploadListing(files=files, revision=revision)


def _load_local_config(directory: Path) -> object:
    path = directory / CONFIG_FILENAME
    if not path.exists():
        raise MlxSubmissionInvalid(f"no {CONFIG_FILENAME}")
    if path.stat().st_size > vcst.QUANT_CONFIG_MAX_BYTES:
        raise MlxSubmissionInvalid(f"{CONFIG_FILENAME} is over the {vcst.QUANT_CONFIG_MAX_BYTES} byte cap")
    try:
        return json.loads(path.read_text())
    except (ValueError, RecursionError) as e:
        raise MlxSubmissionInvalid(f"{CONFIG_FILENAME} is not JSON") from e


def materialise_mlx_model(
    original_model: str, repo: str, spec: QuantMlxSpec, download_dir: Path, dest: Path, token: str | None
) -> Path:
    """Download repo, hold it to the task's MLX layout and build the decoded bf16 model dir in dest.

    Raises MlxSubmissionInvalid when the upload is not the task's format (a scored fail). Anything else (the hub, the
    input model, the disk) is not the miner's: it propagates as an evaluation error.
    """
    base_tensors = fetch_tensor_set(original_model, token)
    base = expected_mlx_base(base_tensors, fetch_model_config(original_model, token), spec)
    upload, cap = _upload_files(repo, token), mlx_max_upload_bytes(base_tensors)
    size = sum(upload.files.values())
    if size > cap:
        raise MlxSubmissionInvalid(f"safetensors files hold {size} bytes, over the {cap} a {spec.name} checkpoint can need")
    snapshot_download(
        repo, local_dir=download_dir, revision=upload.revision, allow_patterns=[*upload.files, CONFIG_FILENAME], token=token
    )
    files = local_tensor_files(download_dir)
    failure = mlx_layout_failure(local_tensor_set(files), _load_local_config(download_dir), base, spec)
    if failure is not None:
        raise MlxSubmissionInvalid(failure)
    snapshot_download(original_model, local_dir=dest, ignore_patterns=BASE_WEIGHT_PATTERNS, token=token)
    for stale_index in dest.glob(STALE_INDEX_PATTERN):
        stale_index.unlink()
    decode_mlx_checkpoint(files, dest, base, spec)
    logger.info(f"Decoded {repo} ({spec.name}) to bf16 in {dest}")
    return dest

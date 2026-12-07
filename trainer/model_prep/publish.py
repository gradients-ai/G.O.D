"""
Publish an augmented model in the same layout as the base snapshot it was loaded from, so every task starts from a
standard checkpoint.

The published repo holds the base snapshot's files: its model card, configs, tokenizer files and weight index
are copied byte for byte, and every safetensors shard is rewritten under its own name with the same tensor names,
dtypes, shapes and header metadata, holding the augmented values.
"""

import shutil
from collections.abc import Mapping
from pathlib import Path

import torch
from huggingface_hub import HfApi
from safetensors import safe_open
from safetensors.torch import save_file


SAFETENSORS_SUFFIX = ".safetensors"
# Weights in other formats duplicate the safetensors shards; they are not published.
SKIPPED_WEIGHT_SUFFIXES = (".bin", ".pt", ".pth", ".ckpt", ".h5", ".msgpack", ".gguf", ".onnx", ".ot")
SKIPPED_INDEX_SUFFIX = ".bin.index.json"
SKIPPED_DIRECTORIES = {".cache", ".git"}

SAFETENSORS_DTYPES: dict[str, torch.dtype] = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}


def _snapshot_files(base_dir: Path) -> list[Path]:
    """Every file in the snapshot, relative to it, outside the hub's cache and git directories."""
    return sorted(
        path.relative_to(base_dir)
        for path in base_dir.rglob("*")
        if path.is_file() and not SKIPPED_DIRECTORIES.intersection(path.relative_to(base_dir).parts)
    )


def _is_skipped_weight_file(path: Path) -> bool:
    return path.name.endswith(SKIPPED_WEIGHT_SUFFIXES) or path.name.endswith(SKIPPED_INDEX_SUFFIX)


def _shard_layout(
    shard_path: Path, state_dict: Mapping[str, torch.Tensor]
) -> tuple[dict[str, torch.dtype], dict[str, str] | None] | None:
    """Tensor name -> dtype and the header metadata of a shard, or None if state_dict cannot fill it."""
    with safe_open(str(shard_path), framework="pt") as shard:
        dtypes = {}
        for name in shard.keys():
            tensor_slice = shard.get_slice(name)
            dtype = SAFETENSORS_DTYPES.get(tensor_slice.get_dtype())
            tensor = state_dict.get(name)
            if dtype is None or tensor is None or list(tensor.shape) != list(tensor_slice.get_shape()):
                return None
            dtypes[name] = dtype
        return dtypes, shard.metadata()


def write_augmented_snapshot(base_dir: str, out_dir: str, state_dict: Mapping[str, torch.Tensor]) -> bool:
    """Write the base snapshot's files to out_dir with the shards' tensors replaced by state_dict's.

    Returns False, writing nothing, when the layout cannot be mirrored: no safetensors shards, an unsupported
    dtype, or a shard tensor that state_dict lacks or holds with another shape. Shards are written one at a time.
    """
    base = Path(base_dir)
    out = Path(out_dir)
    files = _snapshot_files(base)
    shards = [path for path in files if path.name.endswith(SAFETENSORS_SUFFIX)]
    if not shards:
        return False

    layouts = {}
    for shard in shards:
        layout = _shard_layout(base / shard, state_dict)
        if layout is None:
            return False
        layouts[shard] = layout

    for path in files:
        if path in layouts or _is_skipped_weight_file(path):
            continue
        (out / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(base / path, out / path)

    for shard, (dtypes, metadata) in layouts.items():
        tensors = {
            name: state_dict[name].detach().to(device="cpu", dtype=dtype).contiguous()
            for name, dtype in dtypes.items()
        }
        (out / shard).parent.mkdir(parents=True, exist_ok=True)
        save_file(tensors, str(out / shard), metadata=metadata)
        del tensors
    return True


def upload_snapshot(out_dir: str, repo_id: str, hf_token: str) -> None:
    """Upload a written snapshot to a public repo; files in the repo that are not in the snapshot are removed."""
    print(f"Uploading augmented snapshot to {repo_id}", flush=True)
    api = HfApi(token=hf_token)
    api.create_repo(repo_id, private=False, exist_ok=True)
    api.upload_folder(repo_id=repo_id, folder_path=out_dir, delete_patterns="*", commit_message="Upload model")
    print(f"Upload complete: {repo_id}", flush=True)

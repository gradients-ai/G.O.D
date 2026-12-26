import argparse
import asyncio
import fcntl
import json
import os
import re
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from pathlib import PurePosixPath
from urllib.parse import urlsplit
from urllib.parse import urlunsplit

from huggingface_hub import HfApi
from huggingface_hub import hf_hub_download
from huggingface_hub import snapshot_download
from pydantic import BaseModel
from pydantic import ValidationError

import trainer.training_paths as train_paths
from core.downloads import download_s3_file
from core.models.dataset_models import FileFormat
from core.models.image_models import AI_TOOLKIT_COMFY_FILES
from core.models.image_models import AI_TOOLKIT_RUNTIME_REPOS
from core.models.image_models import FLUX_TEXT_ENCODER_ARTIFACTS
from core.models.image_models import FLUX_VAE_ARTIFACT
from core.models.image_models import IMAGE_SIBLING_CHECKPOINTS
from core.models.image_models import ImageModelType
from core.models.image_models import ImageTrainingMode
from core.models.image_models import select_standalone_flux_checkpoint
from core.models.task_models import TaskType
from core.tokenizer_utils import ensure_chat_template
from core.tokenizer_utils import read_chat_template
from core.tokenizer_utils import sanitize_tokenizer_config
from trainer import constants as cst
from trainer.model_artifacts import get_anonymous_model_dir
from trainer.model_artifacts import scrub_model_identity


LORA_ADAPTER_CONFIG = "adapter_config.json"
IDEOGRAM4_TEXT_ENCODER_REPO = "Qwen/Qwen3-VL-8B-Instruct"
KREA2_TEXT_ENCODER_REPO = "Qwen/Qwen3-VL-4B-Instruct"
DIFFUSERS_COMPONENT_DIRS = {
    "scheduler",
    "text_encoder",
    "text_encoder_2",
    "tokenizer",
    "tokenizer_2",
    "transformer",
    "unet",
    "vae",
}
SHARDED_CHECKPOINT_PATTERN = re.compile(r"-\d{5}-of-\d{5}\.safetensors$")
WEIGHT_INDEX_SUFFIXES = (".bin.index.json", ".safetensors.index.json")


def _huggingface_token() -> str | None:
    return os.environ.get("HUGGINGFACE_TOKEN") or None


hf_api = HfApi(token=_huggingface_token())


@dataclass(frozen=True)
class RepoFileMetadata:
    path: str
    size: int | None


class CachedFileSource(BaseModel):
    """Where a cached file was downloaded from: its URL without the query, so a re-signed URL of the same object matches."""

    source: str

    @classmethod
    def from_url(cls, url: str) -> "CachedFileSource":
        parsed = urlsplit(url)
        return cls(source=urlunsplit((parsed.scheme, parsed.netloc, parsed.path, "", "")))


def _recorded_source(record_text: str) -> CachedFileSource | None:
    try:
        return CachedFileSource.model_validate_json(record_text)
    except ValidationError:
        return None


async def _cache_url_file(url: str, dest: Path, source_record: Path) -> None:
    """Make dest a copy of the file at url, reusing the cached copy only when source_record says it came from url.

    The record is written after dest is in place and is locked for the whole check and download, so jobs of one task
    starting together download once, and an interrupted download leaves a record that no longer matches.
    """
    expected = CachedFileSource.from_url(url)
    source_record.parent.mkdir(parents=True, exist_ok=True)
    with open(source_record, "a+", encoding="utf-8") as record:
        fcntl.flock(record, fcntl.LOCK_EX)
        record.seek(0)
        if dest.is_file() and _recorded_source(record.read()) == expected:
            # cache cleanup keeps recently written files, so a reuse counts as a write
            os.utime(dest)
            os.utime(source_record)
            print(f"Dataset is already cached at {dest}. Skipping download.", flush=True)
            return

        if dest.exists():
            print(f"Cached dataset at {dest} came from another source. Downloading it again.", flush=True)
        local_path = await download_s3_file(url)
        _copy_file_into_place(Path(local_path), dest)
        record.seek(0)
        record.truncate()
        record.write(expected.model_dump_json())
        record.flush()
        os.fsync(record.fileno())


async def download_text_dataset(task_id, dataset_url, file_format, dataset_dir):
    os.makedirs(dataset_dir, exist_ok=True)

    if file_format == FileFormat.S3.value:
        input_data_path = train_paths.get_text_dataset_path(task_id)
        await _cache_url_file(
            dataset_url, Path(input_data_path), Path(train_paths.get_text_dataset_source_path(task_id))
        )

    elif file_format == FileFormat.HF.value:
        repo_name = dataset_url.replace("/", "--")
        input_data_path = str(
            _cache_directory(
                Path(dataset_dir) / repo_name,
                lambda download_path: _snapshot_download_to(dataset_url, "dataset", download_path),
                label=f"Dataset {dataset_url}",
            )
        )

    return input_data_path, file_format


async def download_image_dataset(dataset_zip_url, task_id, dataset_dir):
    os.makedirs(dataset_dir, exist_ok=True)
    local_zip_path = Path(train_paths.get_image_training_zip_save_path(task_id))
    local_zip_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading image dataset for task {task_id}")
    # Every job for a task shares this path, and another job may be reading it while this one downloads: write to a
    # private partial file and rename it into place, so a reader always sees a whole zip.
    partial_dir = _new_partial_download_dir(local_zip_path)
    try:
        partial_zip = Path(await download_s3_file(dataset_zip_url, str(partial_dir / local_zip_path.name)))
        partial_zip.chmod(CACHE_FILE_MODE)
        os.replace(partial_zip, local_zip_path)
    finally:
        shutil.rmtree(partial_dir, ignore_errors=True)
    print(f"Downloaded image dataset to: {local_zip_path}")
    return str(local_zip_path)


def _repo_file_metadata(repo_id: str) -> tuple[RepoFileMetadata, ...]:
    repo_files = []
    for entry in hf_api.list_repo_tree(
        repo_id=repo_id,
        repo_type="model",
        recursive=True,
        token=_huggingface_token(),
    ):
        if not hasattr(entry, "size"):
            continue

        path = str(entry.path)
        if path.startswith("./"):
            path = path[2:]
        parsed_path = PurePosixPath(path)
        if parsed_path.is_absolute() or ".." in parsed_path.parts:
            raise ValueError(f"Unsafe path returned for Hugging Face repository {repo_id}")
        repo_files.append(RepoFileMetadata(path=path, size=entry.size))

    if not repo_files:
        raise RuntimeError(f"Hugging Face repository {repo_id} contains no model files")
    return tuple(repo_files)


def _is_flux_model_type(model_type: ImageModelType | str) -> bool:
    return model_type == ImageModelType.FLUX or model_type == ImageModelType.FLUX.value


def _is_standalone_flux_cache(model_type: ImageModelType | str, model_path: str) -> bool:
    if not _is_flux_model_type(model_type):
        return False
    cache_path = Path(model_path)
    root_files = [entry for entry in cache_path.iterdir() if entry.is_file()]
    return (
        len(root_files) == 1
        and root_files[0].suffix == ".safetensors"
        and not any((cache_path / component).exists() for component in DIFFUSERS_COMPONENT_DIRS)
    )


def _standalone_flux_checkpoint(
    model_type: ImageModelType | str,
    repo_files: tuple[RepoFileMetadata, ...],
) -> RepoFileMetadata | None:
    if not _is_flux_model_type(model_type):
        return None

    paths = [PurePosixPath(repo_file.path) for repo_file in repo_files]
    root_checkpoints = [
        repo_file
        for repo_file, path in zip(repo_files, paths)
        if len(path.parts) == 1 and path.suffix == ".safetensors"
    ]
    if not root_checkpoints:
        return None
    if any(path == PurePosixPath("model_index.json") for path in paths):
        return None
    if any(path.parts[0] in DIFFUSERS_COMPONENT_DIRS for path in paths if len(path.parts) > 1):
        return None
    if any(repo_file.path.endswith(WEIGHT_INDEX_SUFFIXES) for repo_file in repo_files):
        return None
    if any(SHARDED_CHECKPOINT_PATTERN.search(repo_file.path) for repo_file in root_checkpoints):
        return None
    try:
        selected_name = select_standalone_flux_checkpoint(
            [(repo_file.path, repo_file.size) for repo_file in root_checkpoints]
        )
    except ValueError:
        return None
    return next(repo_file for repo_file in root_checkpoints if repo_file.path == selected_name)


def _local_repo_path(root: Path, repo_path: str) -> Path:
    return root.joinpath(*PurePosixPath(repo_path).parts)


def _file_matches_metadata(path: Path, expected_size: int | None) -> bool:
    if not path.is_file():
        return False
    if expected_size is None:
        return True
    return path.stat().st_size == expected_size


def _standalone_checkpoint_is_complete(cache_path: Path, checkpoint: RepoFileMetadata) -> bool:
    checkpoint_path = _local_repo_path(cache_path, checkpoint.path)
    return (
        cache_path.is_dir()
        and not checkpoint_path.is_symlink()
        and _file_matches_metadata(checkpoint_path, checkpoint.size)
        and (checkpoint.size is not None or checkpoint_path.stat().st_size > 0)
    )


def _weight_index_references_exist(cache_path: Path) -> bool:
    for index_path in cache_path.rglob("*.index.json"):
        if not index_path.name.endswith(WEIGHT_INDEX_SUFFIXES):
            continue
        try:
            with index_path.open(encoding="utf-8") as index_file:
                weight_map = json.load(index_file).get("weight_map")
        except (AttributeError, json.JSONDecodeError, OSError):
            return False
        if not isinstance(weight_map, dict) or not weight_map:
            return False
        for shard_path in set(weight_map.values()):
            if not isinstance(shard_path, str):
                return False
            parsed_path = PurePosixPath(shard_path)
            if parsed_path.is_absolute() or ".." in parsed_path.parts:
                return False
            relative_parts = parsed_path.parts
            if not any(
                candidate.is_file() and candidate.stat().st_size > 0
                for candidate in (
                    index_path.parent.joinpath(*relative_parts),
                    cache_path.joinpath(*relative_parts),
                )
            ):
                return False
    return True


def _snapshot_is_complete(
    cache_path: Path,
    repo_files: tuple[RepoFileMetadata, ...],
    anonymized: bool,
) -> bool:
    if not cache_path.is_dir():
        return False
    for repo_file in repo_files:
        local_path = _local_repo_path(cache_path, repo_file.path)
        if not local_path.is_file():
            return False
        if anonymized and repo_file.path == "config.json":
            continue
        if repo_file.size is not None and local_path.stat().st_size != repo_file.size:
            return False
    return _weight_index_references_exist(cache_path)


def _normalize_standalone_checkpoint(cache_path: Path, checkpoint: RepoFileMetadata) -> None:
    checkpoint_name = PurePosixPath(checkpoint.path).name
    for entry in cache_path.iterdir():
        if entry.name != checkpoint_name and (entry.is_file() or entry.is_symlink()):
            entry.unlink()

    top_level_files = [entry for entry in cache_path.iterdir() if entry.is_file() or entry.is_symlink()]
    if len(top_level_files) != 1 or top_level_files[0].name != checkpoint_name or top_level_files[0].is_symlink():
        raise RuntimeError(f"Failed to normalize standalone FLUX checkpoint cache at {cache_path}")


CACHE_DIR_MODE = 0o755
CACHE_FILE_MODE = 0o644


def _remove_path(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.exists():
        shutil.rmtree(path)


def _promote_directory(download_path: Path, save_path: Path) -> None:
    if not os.path.lexists(save_path):
        os.rename(download_path, save_path)
        return

    backup_path = Path(tempfile.mkdtemp(prefix=f".{save_path.name}.backup-", dir=save_path.parent))
    backup_path.rmdir()
    os.rename(save_path, backup_path)
    try:
        os.rename(download_path, save_path)
    except BaseException:
        os.rename(backup_path, save_path)
        raise
    else:
        _remove_path(backup_path)


def _new_partial_download_dir(save_path: Path) -> Path:
    # mkdtemp creates the directory owner-only (0o700); it is renamed into place as the cache entry, which containers
    # running as other users (decode, upload checks) must read, so give it the permissions a normal mkdir would.
    path = Path(tempfile.mkdtemp(prefix=f".{save_path.name}{cst.CACHE_DOWNLOAD_TAG}", dir=save_path.parent))
    path.chmod(CACHE_DIR_MODE)
    return path


def _legacy_model_dir_is_complete(model_dir: Path) -> bool:
    """Whether a model directory cached before downloads were atomic holds a whole checkpoint.

    Hugging Face writes each file under .cache/huggingface/download and renames it into place once it is complete, so an
    interrupted snapshot shows up as missing files, not truncated ones. The weights are the bulk of a snapshot, so they
    are what an interrupted one lacks: every shard a weight index names must be present and non-empty, or for an
    unsharded checkpoint a root weight file must. An unmerged LoRA adapter is never a finished entry (it is merged
    before caching).
    """
    if not (model_dir / "config.json").is_file() or (model_dir / LORA_ADAPTER_CONFIG).exists():
        return False
    if any(index.name.endswith(WEIGHT_INDEX_SUFFIXES) for index in model_dir.rglob("*.index.json")):
        return _weight_index_references_exist(model_dir)
    return any(
        entry.suffix in (".safetensors", ".bin") and entry.is_file() and entry.stat().st_size > 0
        for entry in model_dir.iterdir()
    )


def _directory_cache_is_complete(cache_path: Path, legacy_is_complete: Callable[[Path], bool] | None) -> bool:
    """A directory carrying the completion marker was renamed into place whole. One without it predates atomic
    downloads: it is adopted (and marked) only if legacy_is_complete vouches for it."""
    if cache_path.is_symlink() or not cache_path.is_dir():
        return False
    marker = cache_path / cst.CACHE_COMPLETE_MARKER
    if marker.is_file():
        return True
    if legacy_is_complete is None or not legacy_is_complete(cache_path):
        return False
    marker.touch()
    return True


def _cache_directory(
    cache_path: Path,
    fill: Callable[[Path], None],
    label: str,
    legacy_is_complete: Callable[[Path], bool] | None = None,
) -> Path:
    """Return cache_path, first building it with fill(partial_dir) unless it is already a complete entry.

    fill writes into a fresh partial directory beside cache_path (same filesystem), which is marked complete and renamed
    over cache_path only after fill returns, so an interrupted download never leaves a usable-looking entry.
    """
    if _directory_cache_is_complete(cache_path, legacy_is_complete):
        print(f"{label} is already cached at {cache_path}. Skipping download.", flush=True)
        return cache_path

    if os.path.lexists(cache_path):
        print(f"{label} cache at {cache_path} is incomplete. Downloading it again.", flush=True)
    else:
        print(f"Downloading {label} to {cache_path}.", flush=True)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    download_path = _new_partial_download_dir(cache_path)
    try:
        fill(download_path)
        (download_path / cst.CACHE_COMPLETE_MARKER).touch()
        if _directory_cache_is_complete(cache_path, None):
            _remove_path(download_path)  # a concurrent download of the same entry finished first
        else:
            _promote_directory(download_path, cache_path)
    except BaseException:
        _remove_path(download_path)
        raise

    print(f"{label} cache is ready at {cache_path}.", flush=True)
    return cache_path


def _copy_file_into_place(source: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, partial_path = tempfile.mkstemp(prefix=f".{dest.name}{cst.CACHE_DOWNLOAD_TAG}", dir=dest.parent)
    os.close(fd)
    os.chmod(partial_path, CACHE_FILE_MODE)  # mkstemp is owner-only (0o600); readers may run as other users
    try:
        shutil.copyfile(source, partial_path)
        os.replace(partial_path, dest)
    except BaseException:
        Path(partial_path).unlink(missing_ok=True)
        raise


def _snapshot_download_to(repo_id: str, repo_type: str, local_dir: Path) -> None:
    snapshot_download(
        repo_id=repo_id,
        repo_type=repo_type,
        local_dir=str(local_dir),
        local_dir_use_symlinks=False,
        token=_huggingface_token(),
    )


def _download_standalone_checkpoint(repo_id: str, checkpoint: RepoFileMetadata, download_path: Path) -> None:
    checkpoint_path = _local_repo_path(download_path, checkpoint.path)
    downloaded_path = Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=checkpoint.path,
            local_dir=str(download_path),
            local_dir_use_symlinks=False,
            token=_huggingface_token(),
        )
    )
    if not checkpoint_path.is_file() and downloaded_path.is_file():
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(downloaded_path, checkpoint_path)
    if not _standalone_checkpoint_is_complete(download_path, checkpoint):
        raise RuntimeError(f"Standalone FLUX checkpoint download is incomplete for {repo_id}")
    _normalize_standalone_checkpoint(download_path, checkpoint)


def write_environment_task_proxy_dataset(
    out_path: str,
    dataset_size: int = 1000,
    prompt_text: str = "Interact with this environment.",
    prompt_field: str = "prompt",
):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    records = [{prompt_field: prompt_text} for _ in range(dataset_size)]

    with out_path.open("w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)

    print(f"Wrote {len(records)} records to {out_path} with field '{prompt_field}'")


def _model_dir_name(repo_id: str, anonymize: bool) -> str:
    if anonymize:
        return get_anonymous_model_dir(repo_id)
    return repo_id.replace("/", "--")


async def download_base_model(
    repo_id: str,
    save_root: str,
    model_type: ImageModelType | str,
    anonymize: bool = True,
) -> str:
    model_name = _model_dir_name(repo_id, anonymize)
    save_root_path = Path(save_root)
    save_path = save_root_path / model_name
    save_root_path.mkdir(parents=True, exist_ok=True)

    repo_files = _repo_file_metadata(repo_id)
    standalone_checkpoint = _standalone_flux_checkpoint(model_type, repo_files)

    if standalone_checkpoint and _standalone_checkpoint_is_complete(save_path, standalone_checkpoint):
        _normalize_standalone_checkpoint(save_path, standalone_checkpoint)
        print(f"Standalone FLUX checkpoint cache is ready at {save_path}. Skipping download.", flush=True)
        return str(save_path)
    if standalone_checkpoint is None and _snapshot_is_complete(save_path, repo_files, anonymize):
        print(f"Model cache is complete at {save_path}. Skipping download.", flush=True)
        return str(save_path)

    if os.path.lexists(save_path):
        print(f"Model cache at {save_path} is incomplete. Replacing it safely.", flush=True)
    else:
        print(f"Downloading model to {save_path}.", flush=True)

    download_path = _new_partial_download_dir(save_path)
    try:
        if standalone_checkpoint:
            _download_standalone_checkpoint(repo_id, standalone_checkpoint, download_path)
        else:
            snapshot_download(
                repo_id=repo_id,
                repo_type="model",
                local_dir=str(download_path),
                local_dir_use_symlinks=False,
                token=_huggingface_token(),
            )
            if not _snapshot_is_complete(download_path, repo_files, anonymized=False):
                raise RuntimeError(f"Hugging Face snapshot download is incomplete for {repo_id}")

        if anonymize:
            scrub_model_identity(str(download_path))
        _promote_directory(download_path, save_path)
    except BaseException:
        _remove_path(download_path)
        raise

    print(f"Model cache is ready at {save_path}.", flush=True)
    return str(save_path)


def _detect_and_merge_lora(model_dir: str) -> None:
    """If model_dir contains a LoRA adapter, merge it into the base model in-place.

    After merge the directory contains full merged weights and the adapter
    files are removed so downstream code sees a normal model.
    """
    adapter_config_path = os.path.join(model_dir, LORA_ADAPTER_CONFIG)
    if not os.path.exists(adapter_config_path):
        return

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    from transformers import AutoTokenizer

    with open(adapter_config_path) as f:
        adapter_config = json.load(f)

    base_model_id = adapter_config.get("base_model_name_or_path")
    if not base_model_id:
        print(f"WARNING: {LORA_ADAPTER_CONFIG} missing base_model_name_or_path, skipping merge", flush=True)
        return

    # Collect every adapter in the chain and merge them all, bottom-to-top.
    chain: list[str] = []
    real_base = base_model_id
    for _ in range(10):  # max depth guard
        try:
            remote_adapter = hf_hub_download(real_base, LORA_ADAPTER_CONFIG, token=_huggingface_token())
            with open(remote_adapter) as f:
                parent_base = json.load(f).get("base_model_name_or_path")
        except Exception:
            break  # Not a LoRA repo; real_base is the foundation model.
        if not parent_base:
            break
        print(f"[downloader] Chained LoRA: {real_base} -> {parent_base}", flush=True)
        chain.append(real_base)
        real_base = parent_base

    print(f"[downloader] LoRA chain detected in {model_dir}: base={real_base}, depth={len(chain)}", flush=True)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    hf_token = _huggingface_token()

    base_model = AutoModelForCausalLM.from_pretrained(
        real_base, torch_dtype=torch.float16, device_map=device, token=hf_token,
    )
    base_tokenizer = AutoTokenizer.from_pretrained(real_base, token=hf_token)

    def _merge_adapter(model, adapter_src):
        try:
            tok = AutoTokenizer.from_pretrained(adapter_src, token=hf_token)
        except Exception:
            tok = base_tokenizer
        if len(tok) > model.get_input_embeddings().weight.shape[0]:
            model.resize_token_embeddings(len(tok))
        peft_model = PeftModel.from_pretrained(model, adapter_src, token=hf_token)
        return peft_model.merge_and_unload(safe_merge=False), tok

    lora_tokenizer = base_tokenizer
    for adapter_repo in reversed(chain):
        base_model, lora_tokenizer = _merge_adapter(base_model, adapter_repo)
    merged, top_tokenizer = _merge_adapter(base_model, model_dir)
    if top_tokenizer is not base_tokenizer:
        lora_tokenizer = top_tokenizer

    # Disable peft hooks that break save_pretrained in newer transformers
    if hasattr(merged, "_hf_peft_config_loaded"):
        merged._hf_peft_config_loaded = False

    # Save merged model to a temp dir, then swap into model_dir
    merge_tmp = model_dir + ".merged_tmp"
    os.makedirs(merge_tmp, exist_ok=True)
    merged.save_pretrained(merge_tmp, safe_serialization=True)
    target_tokenizer = lora_tokenizer if len(lora_tokenizer) >= len(base_tokenizer) else base_tokenizer
    # Carry the adapter's chat template onto the saved tokenizer (base selection would drop it).
    ensure_chat_template(target_tokenizer, read_chat_template(model_dir), base_tokenizer.chat_template)
    target_tokenizer.save_pretrained(merge_tmp)
    # Keep the merged dir loadable by the read-only, any-version miner training container.
    sanitize_tokenizer_config(merge_tmp)

    del base_model, merged
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Replace adapter dir with merged weights
    shutil.rmtree(model_dir)
    os.rename(merge_tmp, model_dir)
    print(f"[downloader] LoRA merge complete → {model_dir}", flush=True)


async def download_axolotl_base_model(repo_id: str, save_dir: str, anonymize: bool = True) -> str:
    def fill(download_path: Path) -> None:
        _snapshot_download_to(repo_id, "model", download_path)
        _detect_and_merge_lora(str(download_path))
        if anonymize:
            scrub_model_identity(str(download_path))

    model_dir = Path(save_dir) / _model_dir_name(repo_id, anonymize)
    return str(_cache_directory(model_dir, fill, label="Model", legacy_is_complete=_legacy_model_dir_is_complete))


async def download_huggingface_snapshot(repo_id: str, save_root: str) -> str:
    """Download a Hugging Face model snapshot to a stable cache directory."""
    save_path = Path(save_root) / repo_id.replace("/", "--")
    return str(
        _cache_directory(
            save_path,
            lambda download_path: _snapshot_download_to(repo_id, "model", download_path),
            label=f"Model {repo_id}",
            legacy_is_complete=_legacy_model_dir_is_complete,
        )
    )


async def download_adapter(repo_id: str, filename: str, adapters_dir: str) -> str:
    """Download adapter file and save it in the adapters directory"""
    adapter_path = os.path.join(adapters_dir, filename)
    os.makedirs(adapters_dir, exist_ok=True)
    os.makedirs(os.path.dirname(adapter_path), exist_ok=True)
    
    if os.path.exists(adapter_path):
        print(f"Adapter {filename} already exists at {adapter_path}. Skipping download.", flush=True)
        return adapter_path
    
    print(f"Downloading adapter {filename} from {repo_id}...", flush=True)
    # Download beside the cache (same filesystem) so the final rename is atomic and a killed download leaves only a
    # partial directory the cache cleaner removes.
    download_path = _new_partial_download_dir(Path(adapters_dir) / PurePosixPath(filename).name)
    try:
        temp_file_path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=str(download_path),
            token=_huggingface_token(),
        )
        os.replace(temp_file_path, adapter_path)
        print(f"Adapter {filename} downloaded successfully to {adapter_path}", flush=True)
        return adapter_path
    except Exception as e:
        print(f"Error downloading adapter {filename}: {e}", flush=True)
        raise e
    finally:
        _remove_path(download_path)


async def download_flux_evaluation_artifacts(cache_dir: str) -> tuple[str, ...]:
    """Cache the exact text encoders and VAE used by FLUX evaluation."""
    paths = []
    for repo_id, filename in (*FLUX_TEXT_ENCODER_ARTIFACTS, FLUX_VAE_ARTIFACT):
        paths.append(await download_adapter(repo_id, filename, cache_dir))
    return tuple(paths)


async def download_sibling_checkpoint(model_type: str, training_mode: str, cache_dir: str) -> str | None:
    """Cache the family's sibling checkpoint, if it has one. Raises on failure, like the base model download: a job starts
    only with its sibling in place, so every miner on a task has the same files."""
    sibling = IMAGE_SIBLING_CHECKPOINTS.get((model_type, training_mode))
    if sibling is None:
        return None
    print(f"Downloading sibling checkpoint {sibling.repo_id}...", flush=True)
    if sibling.filename:
        path = await download_adapter(sibling.repo_id, sibling.filename, cache_dir)
    else:
        path = await download_huggingface_snapshot(sibling.repo_id, cache_dir)
    print(f"Sibling checkpoint downloaded to: {path}", flush=True)
    return path


async def main():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command")

    miner_ds_parser = subparsers.add_parser("download-miner-dataset")
    miner_ds_parser.add_argument("--repo-id", required=True)
    miner_ds_parser.add_argument("--cache-dir", required=True)

    parser.add_argument("--task-id")
    parser.add_argument("--model")
    parser.add_argument(
        "--task-type",
        choices=[t.value for t in TaskType],
    )
    parser.add_argument("--dataset")
    parser.add_argument("--file-format")
    parser.add_argument(
        "--model-type",
        choices=[
            ImageModelType.FLUX.value,
            ImageModelType.Z_IMAGE.value,
            ImageModelType.QWEN_IMAGE.value,
            ImageModelType.IDEOGRAM4.value,
            ImageModelType.KREA2.value,
            ImageModelType.FLUX2_KLEIN_4B.value,
            ImageModelType.QWEN_IMAGE_EDIT_2511.value,
            ImageModelType.HIDREAM_O1.value,
            ImageModelType.MOSS_IMAGE_BASE.value,
        ],
    )
    parser.add_argument(
        "--training-mode",
        choices=[mode.value for mode in ImageTrainingMode],
        default=ImageTrainingMode.TEXT_TO_IMAGE.value,
    )
    parser.add_argument("--anonymize", action="store_true", help="Anonymize model directory name and scrub identity")
    args = parser.parse_args()

    if args.command == "download-miner-dataset":
        download_miner_dataset(args.repo_id, args.cache_dir)
        return

    if not args.task_id or not args.model or not args.task_type or not args.dataset:
        parser.error("--task-id, --model, --task-type, and --dataset are required for training downloads")

    dataset_dir = cst.CACHE_DATASETS_DIR
    model_dir = cst.CACHE_MODELS_DIR
    adapters_dir = cst.HUGGINGFACE_CACHE_PATH
    os.makedirs(dataset_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(adapters_dir, exist_ok=True)

    print(f"Downloading datasets to: {dataset_dir}", flush=True)
    print(f"Downloading models to: {model_dir}", flush=True)

    if args.task_type == TaskType.IMAGETASK.value:
        await download_image_dataset(args.dataset, args.task_id, dataset_dir)
        is_hidream_edit = (
            args.model_type == ImageModelType.HIDREAM_O1.value
            and args.training_mode == ImageTrainingMode.EDIT.value
        )
        if is_hidream_edit:
            print("Downloading HiDream O1 consolidated checkpoint...", flush=True)
            model_path = await download_adapter(
                repo_id="Comfy-Org/HiDream-O1-Image",
                filename="checkpoints/hidream_o1_image_bf16.safetensors",
                adapters_dir=adapters_dir,
            )
            print(f"HiDream O1 checkpoint downloaded to: {model_path}", flush=True)
            # Musubi loads the processor and config from the hub repo; trainers run offline.
            snapshot_download(
                repo_id="HiDream-ai/HiDream-O1-Image",
                cache_dir=cst.HUGGINGFACE_CACHE_PATH,
                ignore_patterns=["*.safetensors", "*.bin", "*.pt", "*.pth", "*.gguf"],
                token=_huggingface_token(),
            )
        else:
            model_path = await download_base_model(
                args.model,
                model_dir,
                args.model_type,
                anonymize=args.anonymize,
            )
            for repo_id, allow_patterns in AI_TOOLKIT_RUNTIME_REPOS.get(args.model_type, ()):
                print(f"Caching AI Toolkit runtime repo {repo_id}...", flush=True)
                snapshot_download(
                    repo_id=repo_id,
                    cache_dir=cst.HUGGINGFACE_CACHE_PATH,
                    allow_patterns=list(allow_patterns) if allow_patterns else None,
                    token=_huggingface_token(),
                )
            for repo_id, filename in AI_TOOLKIT_COMFY_FILES.get(args.model_type, ()):
                print(f"Caching AI Toolkit comfy file {repo_id}/{filename}...", flush=True)
                hf_hub_download(
                    repo_id=repo_id,
                    filename=filename,
                    local_dir=cst.AI_TOOLKIT_MODELS_PATH,
                    token=_huggingface_token(),
                )

        await download_sibling_checkpoint(args.model_type, args.training_mode, adapters_dir)

        if args.model_type == ImageModelType.Z_IMAGE.value:
            print("Downloading Z-Image adapter...", flush=True)
            zimage_adapter_path = await download_adapter(
                repo_id="ostris/zimage_turbo_training_adapter",
                filename="zimage_turbo_training_adapter_v2.safetensors",
                adapters_dir=adapters_dir
            )
            print(f"Z-Image adapter downloaded to: {zimage_adapter_path}", flush=True)
            
        elif args.model_type == ImageModelType.QWEN_IMAGE.value:
            print("Downloading Qwen-Image adapter...", flush=True)
            qwen_adapter_path = await download_adapter(
                repo_id="ostris/accuracy_recovery_adapters",
                filename="qwen_image_torchao_uint3.safetensors",
                adapters_dir=adapters_dir
            )
            print(f"Qwen-Image adapter downloaded to: {qwen_adapter_path}", flush=True)

        elif args.model_type == ImageModelType.IDEOGRAM4.value:
            print("Downloading Ideogram 4 text encoder...", flush=True)
            text_encoder_path = await download_huggingface_snapshot(
                IDEOGRAM4_TEXT_ENCODER_REPO,
                adapters_dir,
            )
            print(f"Ideogram 4 text encoder downloaded to: {text_encoder_path}", flush=True)

            print("Downloading Ideogram 4 unconditional LoRA...", flush=True)
            ideogram_adapter_path = await download_adapter(
                repo_id="ostris/ideogram_4_unconditional_lora",
                filename="ideogram_4_unconditional_lora_r16.safetensors",
                adapters_dir=adapters_dir
            )
            print(f"Ideogram 4 unconditional LoRA downloaded to: {ideogram_adapter_path}", flush=True)

        elif args.model_type == ImageModelType.KREA2.value:
            print("Downloading Krea 2 text encoder...", flush=True)
            text_encoder_path = await download_huggingface_snapshot(
                KREA2_TEXT_ENCODER_REPO,
                adapters_dir,
            )
            print(f"Krea 2 text encoder downloaded to: {text_encoder_path}", flush=True)

        elif _is_standalone_flux_cache(args.model_type, model_path):
            print("Downloading FLUX evaluation text encoders and VAE...", flush=True)
            artifact_paths = await download_flux_evaluation_artifacts(adapters_dir)
            print(f"FLUX evaluation artifacts downloaded to: {', '.join(artifact_paths)}", flush=True)

        if not is_hidream_edit:
            from transformers import CLIPTokenizer

            print("Downloading clip models", flush=True)
            hf_token = _huggingface_token()
            CLIPTokenizer.from_pretrained(
                "openai/clip-vit-large-patch14",
                cache_dir=cst.HUGGINGFACE_CACHE_PATH,
                token=hf_token,
            )
            CLIPTokenizer.from_pretrained(
                "laion/CLIP-ViT-bigG-14-laion2B-39B-b160k",
                cache_dir=cst.HUGGINGFACE_CACHE_PATH,
                token=hf_token,
            )
            snapshot_download(
                repo_id="google/t5-v1_1-xxl",
                repo_type="model",
                cache_dir=cst.HUGGINGFACE_CACHE_PATH,
                local_dir_use_symlinks=False,
                allow_patterns=["tokenizer_config.json", "spiece.model", "special_tokens_map.json", "config.json"],
                token=hf_token,
            )
    elif args.task_type == TaskType.ENVIRONMENTTASK.value:
        model_path = await download_axolotl_base_model(args.model, model_dir, anonymize=args.anonymize)
        input_data_path = train_paths.get_text_dataset_path(args.task_id)
        write_environment_task_proxy_dataset(
            out_path=input_data_path,
            dataset_size=1000,
            prompt_text="Interact with this environment.",
            prompt_field="prompt",
        )
    else:
        dataset_path, _ = await download_text_dataset(args.task_id, args.dataset, args.file_format, dataset_dir)
        model_path = await download_axolotl_base_model(args.model, model_dir, anonymize=args.anonymize)

    print(f"Model path: {model_path}", flush=True)
    print(f"Dataset path: {dataset_dir}", flush=True)


def download_miner_dataset(repo_id: str, cache_dir: str) -> str:
    """Download a single HF dataset to the miner datasets cache."""
    cache_path = Path(cache_dir) / repo_id.replace("/", "--")
    # Entries from before the completion marker were already renamed into place whole, so they are trusted as they are.
    return str(
        _cache_directory(
            cache_path,
            lambda download_path: _snapshot_download_to(repo_id, "dataset", download_path),
            label=f"Dataset {repo_id}",
            legacy_is_complete=lambda _: True,
        )
    )


if __name__ == "__main__":
    asyncio.run(main())

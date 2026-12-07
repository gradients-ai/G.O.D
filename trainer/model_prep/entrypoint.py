"""
Model prep container entrypoint.
Handles LoRA detection + merge, augmentation, baseline stats, and HF upload.
Outputs JSON result on the last line of stdout for the caller to parse.
"""

import argparse
import asyncio
import hashlib
import json
import os
import tempfile
import time

import torch
from huggingface_hub import HfApi
from huggingface_hub import hf_hub_download
from huggingface_hub import repo_exists
from peft import PeftModel
from transformers import AutoConfig
from transformers import AutoModelForCausalLM
from transformers import AutoTokenizer

from core.constants.paths import LORA_ADAPTER_CONFIG_FILE
from core.downloads import download_s3_file
from core.merged_repo import merged_repo_name
from core.models.model_prep_models import AUGMENTATION_VERSION_SINGLE
from core.models.model_prep_models import AugmentationCalibration
from core.models.model_prep_models import AugmentationConfig
from core.models.model_prep_models import AugmentationScope
from core.models.model_prep_models import AugmentationType
from core.models.model_prep_models import ModelPrepResult
from core.models.task_models import TaskType
from core.tokenizer_utils import ensure_chat_template
from core.tokenizer_utils import read_chat_template
from core.tokenizer_utils import sanitize_tokenizer_config
from trainer.model_prep.augmentation import augment_for_publish
from trainer.model_prep.calibration import CALIBRATION_MAX_LENGTH
from trainer.model_prep.calibration import CALIBRATION_SAMPLE_SIZE
from trainer.model_prep.calibration import calibrate_damage
from trainer.model_prep.calibration import calibration_texts
from trainer.model_prep.calibration import measure_init_loss
from trainer.model_prep.publish import upload_snapshot
from trainer.model_prep.publish import write_augmented_snapshot
from trainer.model_prep.stats import compute_text_stats


# Augmented snapshots are written on the cache volume, which has room for a full copy of the weights.
SNAPSHOT_WORK_DIR = "/cache"


def detect_and_merge_lora(model_id: str, hf_token: str) -> ModelPrepResult:
    """Auto-detect LoRA adapter and merge with base if needed.

    model_id can be a local path or HF repo. Checks for adapter_config.json
    locally first, falls back to HF API for remote repos.
    """
    adapter_config_path = os.path.join(model_id, LORA_ADAPTER_CONFIG_FILE)
    is_local = os.path.isdir(model_id)

    if is_local:
        if not os.path.exists(adapter_config_path):
            return ModelPrepResult(effective_model_path=model_id)
    else:
        try:
            api = HfApi(token=hf_token)
            repo_files = api.list_repo_files(model_id, token=hf_token)
            if LORA_ADAPTER_CONFIG_FILE not in repo_files:
                return ModelPrepResult(effective_model_path=model_id)
        except Exception as exc:
            print(f"Could not check for LoRA: {exc}, loading as full weights", flush=True)
            return ModelPrepResult(effective_model_path=model_id)

    print(f"LoRA adapter detected: {model_id}", flush=True)

    try:
        if is_local:
            with open(adapter_config_path) as f:
                adapter_config = json.load(f)
        else:
            config_path = hf_hub_download(model_id, LORA_ADAPTER_CONFIG_FILE, token=hf_token)
            with open(config_path) as f:
                adapter_config = json.load(f)

        base_model_id = adapter_config.get("base_model_name_or_path")
        if not base_model_id:
            print("WARNING: adapter_config missing base_model_name_or_path, loading as-is", flush=True)
            return ModelPrepResult(effective_model_path=model_id)

        # Walk the LoRA chain and merge all adapters bottom-to-top. The immediate base
        # may itself be an adapter, so loading it directly can fail or drop deltas.
        chain: list[str] = []
        real_base = base_model_id
        for _ in range(10):
            try:
                cfg = hf_hub_download(real_base, LORA_ADAPTER_CONFIG_FILE, token=hf_token)
                with open(cfg) as f:
                    parent_base = json.load(f).get("base_model_name_or_path")
            except Exception:
                break
            if not parent_base:
                break
            chain.append(real_base)
            real_base = parent_base

        print(f"Merging LoRA chain into base: {real_base} (depth {len(chain)})", flush=True)

        base_model = AutoModelForCausalLM.from_pretrained(
            real_base, torch_dtype="auto", token=hf_token,
            device_map="cuda:0" if torch.cuda.is_available() else "auto",
            trust_remote_code=False,
        )
        base_tokenizer = AutoTokenizer.from_pretrained(real_base, token=hf_token, trust_remote_code=False)

        def _merge_adapter(model, adapter_src):
            try:
                tok = AutoTokenizer.from_pretrained(adapter_src, token=hf_token)
            except Exception:
                tok = base_tokenizer
            if len(tok) > model.get_input_embeddings().weight.shape[0]:
                model.resize_token_embeddings(len(tok))
            pm = PeftModel.from_pretrained(model, adapter_src, token=hf_token)
            return pm.merge_and_unload(safe_merge=False), tok

        lora_tokenizer = base_tokenizer
        for adapter_repo in reversed(chain):
            base_model, lora_tokenizer = _merge_adapter(base_model, adapter_repo)
        merged, top_tokenizer = _merge_adapter(base_model, model_id)
        if top_tokenizer is not base_tokenizer:
            lora_tokenizer = top_tokenizer

        # merge_and_unload removes the adapter layers, but newer Transformers versions can leave
        # this flag enabled and then try to save a now-nonexistent active adapter.
        if hasattr(merged, "_hf_peft_config_loaded"):
            merged._hf_peft_config_loaded = False

        merge_dir = "/cache/merged_model"
        os.makedirs(merge_dir, exist_ok=True)
        merged.save_pretrained(merge_dir, safe_serialization=True)
        target_tokenizer = lora_tokenizer if len(lora_tokenizer) >= len(base_tokenizer) else base_tokenizer
        # Carry the adapter's chat template onto the saved tokenizer (base selection would drop it).
        ensure_chat_template(target_tokenizer, read_chat_template(model_id, hf_token), base_tokenizer.chat_template)
        target_tokenizer.save_pretrained(merge_dir)
        sanitize_tokenizer_config(merge_dir)

        del base_model, merged
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print(f"LoRA merge complete → {merge_dir}", flush=True)
        return ModelPrepResult(
            effective_model_path=merge_dir,
            base_model_id=base_model_id,
            was_lora=True,
        )
    except Exception as exc:
        print(f"WARNING: LoRA merge failed ({exc}), falling back to full-weight loading", flush=True)
        return ModelPrepResult(effective_model_path=model_id)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="HuggingFace model ID or local cache path")
    parser.add_argument(
        "--source-model-id",
        default=None,
        help=(
            "Original HuggingFace repo id before local download/merge. Used to key the "
            "merged-base publish when --model is already a flattened cache directory."
        ),
    )
    parser.add_argument("--training-data", required=True, help="S3 URL or local path to training data")
    parser.add_argument(
        "--task-type", default=TaskType.INSTRUCTTEXTTASK.value,
        choices=[t.value for t in TaskType],
        help="Task type",
    )
    parser.add_argument("--augmentation-config", default=None, help="AugmentationConfig JSON (version 2)")
    # A version 1 config arrives as separate flags.
    parser.add_argument("--aug-type", choices=[t.value for t in AugmentationType], default=None)
    parser.add_argument("--scope", choices=[s.value for s in AugmentationScope], default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--intensity", type=float, default=None)
    parser.add_argument("--reward-functions", default=None, help="JSON list of reward function objects (for GRPO)")
    parser.add_argument(
        "--env-configs",
        default=None,
        help=(
            "JSON dict of {env_name: {url, task_id_min, task_id_max, "
            "num_episodes, eval_payload_extra}}. num_episodes is retained for compatibility; "
            "environment baselines are time-budgeted."
        ),
    )
    return parser.parse_args()


def build_augmentation_config(args) -> AugmentationConfig | None:
    if args.augmentation_config is not None:
        return AugmentationConfig.model_validate_json(args.augmentation_config)
    if args.aug_type is None:
        return None
    return AugmentationConfig(
        aug_type=AugmentationType(args.aug_type),
        scope=AugmentationScope(args.scope),
        seed=args.seed,
        intensity=args.intensity,
    )


def generate_anonymous_repo_name(model_id: str, seed: int) -> str:
    """Generate an opaque repo name that doesn't leak the original model identity."""
    hf_username = os.environ.get("HUGGINGFACE_USERNAME", "gradients-io")
    hash_input = f"{model_id}:{seed}"
    repo_hash = hashlib.sha256(hash_input.encode()).hexdigest()[:16]
    return f"{hf_username}/augmented-{repo_hash}"


def generate_merged_repo_name(model_id: str) -> str:
    """Opaque, deterministic repo name for a published LoRA-merge; namespaced apart from augmented-*."""
    return merged_repo_name(model_id, os.environ.get("HUGGINGFACE_USERNAME", "gradients-io"))


def remote_repo_is_adapter(repo_id: str, hf_token: str) -> bool:
    """True if a remote HF repo contains adapter_config.json (i.e. is a LoRA adapter)."""
    if not repo_id or os.path.isdir(repo_id):
        return False
    try:
        files = HfApi(token=hf_token).list_repo_files(repo_id, token=hf_token)
    except Exception as exc:
        print(f"[model_prep] Could not list {repo_id} for LoRA check ({exc})", flush=True)
        return False
    return LORA_ADAPTER_CONFIG_FILE in files


def merge_publish_target(
    model_arg: str,
    source_model_id: str | None,
    was_lora: bool,
    source_is_adapter: bool,
) -> str | None:
    """HF repo to publish a flat merged base to, or None if no publish is needed.

    Keyed on the original source repo id (not the anonymized local cache path) so
    retries reuse one deterministic name and two different sources never collide.
    Fires when either the local path was still a LoRA at detect time, or the
    source HF repo is an adapter that the downloader already flattened in place.
    """
    if not (was_lora or source_is_adapter):
        return None
    return generate_merged_repo_name(source_model_id or model_arg)


def load_training_data(path: str) -> list[dict]:
    """Load all training data records from a JSON file.

    Stats functions subsample internally for expensive operations, but need the
    full record count for total-token estimates.
    """
    if path.startswith("http"):
        local_path = asyncio.run(download_s3_file(path))
    else:
        local_path = path

    with open(local_path, "r") as f:
        data = json.load(f)

    if isinstance(data, list):
        return data
    return []


def upload_augmented_model(model, tokenizer, repo_id: str, hf_token: str) -> None:
    """Upload augmented model to HuggingFace, scrubbing identity."""
    print(f"Uploading augmented model to {repo_id}")

    api = HfApi(token=hf_token)
    model.config._name_or_path = repo_id
    model.push_to_hub(repo_id, token=hf_token, private=False)
    # Save the tokenizer locally so its config can be sanitized before upload; a straight
    # tokenizer.push_to_hub would publish the broken TokenizersBackend class name.
    with tempfile.TemporaryDirectory() as tok_dir:
        tokenizer.save_pretrained(tok_dir)
        sanitize_tokenizer_config(tok_dir)
        api.upload_folder(repo_id=repo_id, folder_path=tok_dir, commit_message="Upload tokenizer")

    # Scrub _name_or_path from config
    with tempfile.TemporaryDirectory() as tmp:
        config_path = api.hf_hub_download(repo_id=repo_id, filename="config.json", local_dir=tmp, token=hf_token)
        with open(config_path, "r") as f:
            config = json.load(f)
        if "_name_or_path" in config:
            del config["_name_or_path"]
            modified_path = os.path.join(tmp, "config_clean.json")
            with open(modified_path, "w") as f:
                json.dump(config, f, indent=2)
            api.upload_file(
                path_or_fileobj=modified_path,
                path_in_repo="config.json",
                repo_id=repo_id,
            )

    print(f"Upload complete: {repo_id}")


def publish_augmented_model(model, tokenizer, base_dir: str, repo_id: str, hf_token: str) -> None:
    """Publish with the file layout of the base snapshot at base_dir when it can be mirrored, else via push_to_hub."""
    if os.path.isdir(base_dir):
        with tempfile.TemporaryDirectory(dir=SNAPSHOT_WORK_DIR) as out_dir:
            if write_augmented_snapshot(base_dir, out_dir, model.state_dict()):
                upload_snapshot(out_dir, repo_id, hf_token)
                return
    print(f"[model_prep] {base_dir} has no safetensors layout matching the model, publishing via push_to_hub", flush=True)
    upload_augmented_model(model, tokenizer, repo_id, hf_token)


def augment_calibrated_for_publish(
    model,
    tokenizer,
    config: AugmentationConfig,
    data_records: list[dict],
    task_type: TaskType,
    base_dir: str,
    repo_id: str,
    hf_token: str,
) -> AugmentationCalibration | None:
    """Augment with a version 2 config at its calibrated damage scale, then publish unless already published.

    A published repo counts only when the config already carries its damage scale: otherwise the scale is
    calibrated again and the weights re-published, so the published weights and the baseline stats always match.
    """
    already_published = config.damage_scale is not None and _published_repo_is_complete(repo_id, hf_token)
    if already_published:
        print(f"[model_prep] Augmented model already exists at {repo_id}, skipping upload", flush=True)
    texts = calibration_texts(data_records, task_type, config.seed, CALIBRATION_SAMPLE_SIZE)
    calibration = calibrate_damage(
        model, config, lambda: measure_init_loss(model, tokenizer, texts, CALIBRATION_MAX_LENGTH)
    )
    if not already_published:
        publish_augmented_model(model, tokenizer, base_dir, repo_id, hf_token)
    return calibration


def _published_repo_is_complete(repo_id: str, hf_token: str) -> bool:
    """A repo counts as already-published only if it holds a config AND real weight shards.

    push_to_hub is non-atomic (create_repo, then weight commit, then a tokenizer commit): a run that
    crashed mid-upload leaves a repo that exists but has no/partial weights. A bare repo_exists check
    would treat that as done forever and pin the lineage to a broken base, so re-upload unless complete.
    """
    if not repo_exists(repo_id, token=hf_token):
        return False
    try:
        files = HfApi(token=hf_token).list_repo_files(repo_id, token=hf_token)
    except Exception as exc:
        print(f"[model_prep] Could not list {repo_id} ({exc}); treating as incomplete", flush=True)
        return False
    has_config = "config.json" in files
    has_weights = any(f.endswith((".safetensors", ".bin")) for f in files)
    return has_config and has_weights


def _load_config_with_yarn_fix(model_path: str, hf_token: str):
    """Load model config while avoiding a transformers YaRN head_dim=None crash."""
    config = AutoConfig.from_pretrained(model_path, token=hf_token, trust_remote_code=False)
    head_dim = config.head_dim if hasattr(config, "head_dim") else None
    if head_dim is None and hasattr(config, "hidden_size") and hasattr(config, "num_attention_heads"):
        config.head_dim = config.hidden_size // config.num_attention_heads
        print(f"[model_prep] set head_dim={config.head_dim} (was None) to avoid YaRN rope crash", flush=True)
    return config


def main():
    t_total = time.time()

    # Cap CPU threads. Several model-prep containers can share one node, and
    # torch/OpenMP otherwise each spawn one thread per physical core (hundreds
    # on big boxes). That oversubscription makes the CPU-bound stats (BPB,
    # near-duplicate, tokenisation) spend their time in OMP barrier spin rather
    # than real work. A modest cap keeps each container fast and well-behaved.
    cpu_threads = int(os.environ.get("MODEL_PREP_CPU_THREADS", "8"))
    torch.set_num_threads(cpu_threads)
    print(f"[model_prep] CPU threads capped at {cpu_threads}", flush=True)

    args = parse_args()
    aug_config = build_augmentation_config(args)
    hf_token = os.environ.get("HUGGINGFACE_TOKEN", "")

    # Auto-detect LoRA and merge if needed (for model continuation between rounds)
    prep_result = detect_and_merge_lora(args.model, hf_token)
    model_path = prep_result.effective_model_path
    if prep_result.was_lora:
        print(f"Using merged model from {model_path} (base: {prep_result.base_model_id})", flush=True)

    # --- Model loading ---
    t0 = time.time()
    n_gpus = torch.cuda.device_count()
    print(f"[model_prep] Loading model: {model_path} (gpus={n_gpus})", flush=True)
    model_config = _load_config_with_yarn_fix(model_path, hf_token)
    # Load in the model's native dtype ("auto" reads config.torch_dtype) rather than forcing
    # fp16: bf16-native models can overflow in fp16, producing NaN baseline stats.
    if n_gpus > 1:
        print(f"[model_prep] Multi-GPU detected ({n_gpus}), using device_map=auto", flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_path, config=model_config, torch_dtype="auto", token=hf_token, device_map="auto",
            trust_remote_code=False,
        )
    elif torch.cuda.is_available():
        model = AutoModelForCausalLM.from_pretrained(
            model_path, config=model_config, torch_dtype="auto", token=hf_token, trust_remote_code=False,
        )
        model.to("cuda")
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path, config=model_config, torch_dtype="auto", token=hf_token, trust_remote_code=False,
        )
    tokenizer = AutoTokenizer.from_pretrained(model_path, token=hf_token, trust_remote_code=False)
    # Baseline-stats forward passes run in loss mode (like training/eval), so disable the KV cache.
    model.config.use_cache = False
    num_params = sum(p.numel() for p in model.parameters())
    print(f"[model_prep] Model loaded in {time.time() - t0:.1f}s ({num_params / 1e9:.1f}B params)", flush=True)

    # Training records: the calibration sample and the baseline stats both come from them.
    data_records = load_training_data(args.training_data)
    task_type_enum = TaskType(args.task_type)

    # --- Augmentation ---
    augmented_model_id = None
    calibration = None
    if aug_config is not None:
        repo_id = generate_anonymous_repo_name(args.model, aug_config.seed)
        t0 = time.time()
        print(f"[model_prep] Applying augmentation config version {aug_config.version}", flush=True)
        if aug_config.version == AUGMENTATION_VERSION_SINGLE:
            already_published = _published_repo_is_complete(repo_id, hf_token)
            if already_published:
                print(f"[model_prep] Augmented model already exists at {repo_id}, skipping upload", flush=True)
            augment_for_publish(
                model,
                aug_config,
                already_published,
                publish=lambda: upload_augmented_model(model, tokenizer, repo_id, hf_token),
            )
        else:
            calibration = augment_calibrated_for_publish(
                model, tokenizer, aug_config, data_records, task_type_enum, model_path, repo_id, hf_token
            )
        print(f"[model_prep] Augmentation and publish done in {time.time() - t0:.1f}s", flush=True)
        augmented_model_id = repo_id

    # No-augmentation continuation (e.g. continuous-SFT): the downloader may already have
    # flattened a LoRA seed into the local cache, so was_lora can be False even when the
    # source HF repo is an adapter. Publish a flat merged base keyed on the source repo id
    # so eval (on another box) never sees a raw adapter. `model` is already the merged weights.
    if augmented_model_id is None:
        source_is_adapter = remote_repo_is_adapter(args.source_model_id or "", hf_token)
        repo_id = merge_publish_target(
            args.model,
            args.source_model_id,
            prep_result.was_lora,
            source_is_adapter,
        )
        if repo_id is not None:
            if _published_repo_is_complete(repo_id, hf_token):
                print(f"[model_prep] Merged LoRA base already published at {repo_id}, skipping upload", flush=True)
            else:
                t0 = time.time()
                print(f"[model_prep] Publishing merged LoRA base to {repo_id}...", flush=True)
                upload_augmented_model(model, tokenizer, repo_id, hf_token)
                print(f"[model_prep] Merged-base upload done in {time.time() - t0:.1f}s", flush=True)
            augmented_model_id = repo_id

    # --- Baseline stats ---
    print("[model_prep] Computing baseline stats...", flush=True)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    t0 = time.time()
    try:
        reward_functions = json.loads(args.reward_functions) if args.reward_functions else None

        if data_records:
            print(f"[model_prep] {len(data_records)} data records, task_type={args.task_type}", flush=True)
            stats = compute_text_stats(
                model, tokenizer, data_records,
                task_type=task_type_enum,
                reward_functions=reward_functions,
            )
        else:
            print("[model_prep] Warning: no training data available for stats", flush=True)
            stats = None
    except torch.cuda.OutOfMemoryError:
        print("[model_prep] CUDA OOM during stats computation, returning partial results", flush=True)
        torch.cuda.empty_cache()
        stats = None

    print(f"[model_prep] Stats computation done in {time.time() - t0:.1f}s", flush=True)

    if stats and getattr(stats, "training", None) is not None:
        print(f"[model_prep] loss={stats.training.init_loss:.4f}, entropy={stats.training.output_entropy:.4f}", flush=True)
    elif stats and hasattr(stats, "env_stats"):
        for env_name, env_stat in stats.env_stats.items():
            print(
                f"[model_prep]   {env_name.value}: {env_stat.num_episodes} episodes, "
                f"mean={env_stat.mean_score:.3f}",
                flush=True,
            )

    print(f"[model_prep] Total time: {time.time() - t_total:.1f}s", flush=True)

    # Output result as JSON on last line (parsed by caller)
    result = {
        "augmented_model_id": augmented_model_id,
        "baseline_stats": stats.model_dump() if stats else None,
        "lora_merge": prep_result.model_dump() if prep_result.was_lora else None,
        "augmentation_calibration": calibration.model_dump() if calibration else None,
    }
    def sanitize_floats(obj):
        """Replace NaN/Inf with None for JSON compliance."""
        if isinstance(obj, float):
            if obj != obj or obj == float("inf") or obj == float("-inf"):
                return None
            return obj
        if isinstance(obj, dict):
            return {k: sanitize_floats(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [sanitize_floats(v) for v in obj]
        return obj

    print(json.dumps(sanitize_floats(result)), flush=True)


if __name__ == "__main__":
    main()

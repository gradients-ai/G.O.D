from __future__ import annotations

import os
import time
from typing import TYPE_CHECKING

from huggingface_hub import HfApi

from core.logging import get_logger
from validator.infrastructure.retries import retry_on_5xx


if TYPE_CHECKING:
    from transformers import AutoModelForCausalLM


logger = get_logger(__name__)
hf_api = HfApi()


def model_is_a_finetune(
    original_repo: str,
    finetuned_model: AutoModelForCausalLM,
    local_files_only: bool = False,
) -> bool:
    from transformers import AutoConfig

    max_retries = 3
    base_delay = 2

    # For local files, try to load config directly from snapshot
    if local_files_only:
        cache_dir = os.path.expanduser("~/.cache/huggingface")
        cache_path = os.path.join(cache_dir, "hub", f"models--{original_repo.replace('/', '--')}")

        if os.path.exists(cache_path):
            snapshots_dir = os.path.join(cache_path, "snapshots")
            if os.path.exists(snapshots_dir):
                snapshots = sorted(os.listdir(snapshots_dir))

                for snapshot in snapshots:
                    snapshot_path = os.path.join(snapshots_dir, snapshot)
                    if ".no_exist" in snapshot_path:
                        continue
                    config_path = os.path.join(snapshot_path, "config.json")

                    if os.path.exists(config_path) and os.path.getsize(config_path) > 0:
                        logger.info(f"Loading original model config from snapshot: {snapshot}")
                        try:
                            original_config = AutoConfig.from_pretrained(
                                snapshot_path, local_files_only=True, trust_remote_code=False
                            )
                            logger.info("Successfully loaded config from snapshot")
                            break
                        except Exception as e:
                            logger.warning(f"Failed to load config from snapshot {snapshot}: {e}")
                            continue
                else:
                    logger.error(f"No valid config found in snapshots for {original_repo}")
                    return False
            else:
                logger.error(f"No snapshots directory found for {original_repo}")
                return False
        else:
            logger.error(f"No cache found for {original_repo}")
            return False
    else:
        # Standard online loading with retries
        for attempt in range(max_retries):
            try:
                kwargs = {"token": os.environ.get("HUGGINGFACE_TOKEN"), "trust_remote_code": False}

                original_config = AutoConfig.from_pretrained(original_repo, **kwargs)
                break
            except Exception as e:
                if attempt == max_retries - 1:
                    raise e

                error_msg = str(e).lower()
                if any(
                    pattern in error_msg for pattern in ["connection", "timeout", "5xx", "too many requests", "couldn't connect"]
                ):
                    delay = base_delay * (2**attempt)
                    logger.info(
                        f"HuggingFace connection issue (attempt {attempt + 1}/{max_retries}): {e}. Retrying in {delay}s..."
                    )
                    time.sleep(delay)
                else:
                    raise e
    return config_is_a_finetune(original_config, finetuned_model.config)


def language_model_config(config):
    """The language model's part of a config: its text config for a multimodal config, the config itself otherwise."""
    get_text_config = getattr(config, "get_text_config", None)
    if callable(get_text_config):
        return get_text_config()
    text_config = getattr(config, "text_config", None)
    return text_config if text_config is not None else config


def _is_language_model_of(finetuned_config, original_config) -> bool:
    """Whether finetuned_config is a text-only config of the original's own language model: the original wraps a text
    config, the submission has none of its own, and its model_type is that text config's. A text-only save of the
    same weights (a ForCausalLM checkpoint of a ForConditionalGeneration model, as a LoRA merge into the language model
    writes) is still a fine-tune of the original; the language model's shape is then compared like any other."""
    original_text = language_model_config(original_config)
    if original_text is original_config or language_model_config(finetuned_config) is not finetuned_config:
        return False
    model_type = getattr(original_text, "model_type", None)
    return model_type is not None and getattr(finetuned_config, "model_type", None) == model_type


def config_is_a_finetune(original_config, finetuned_config) -> bool:
    """Whether a submission's config is a fine-tune of the original's: the same architecture classes, or a text-only
    config of the original's language model (_is_language_model_of); the same language-model shape; and no smaller
    context window. The shape is compared on the language model's config on both sides."""
    try:
        architecture_classes_match = finetuned_config.architectures == original_config.architectures or (
            _is_language_model_of(finetuned_config, original_config)
        )
    except Exception as e:
        logger.debug(f"There is an issue with checking the architecture classes {e}")
        architecture_classes_match = False
    original_config = language_model_config(original_config)
    finetuned_config = language_model_config(finetuned_config)

    attrs_to_compare = [
        "architectures",
        "hidden_size",
        "n_layer",
        "intermediate_size",
        "head_dim",
        "hidden_act",
        "model_type",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
    ]
    architecture_same = True
    for attr in attrs_to_compare:
        if getattr(original_config, attr, None) is not None:
            if not hasattr(finetuned_config, attr):
                architecture_same = False
                logger.info(f"Architecture mismatch: {attr} missing from the submitted config")
                break
            if getattr(original_config, attr) != getattr(finetuned_config, attr):
                architecture_same = False
                logger.info(
                    f"Architecture mismatch on {attr}: base={getattr(original_config, attr)} "
                    f"submitted={getattr(finetuned_config, attr)}"
                )
                break

    # Context window is checked directionally rather than for equality. Declaring a SMALLER context
    # than the base lowers the eval sequence_len (_load_and_update_evaluation_config only ever
    # shrinks it), which makes axolotl drop the longer held-out rows - so the submission is scored
    # on a shorter subset than everyone else and the mean losses stop being comparable. A LARGER
    # declared context cannot shrink anyone's eval set, and rejecting it would fail benign pipelines
    # that rewrite the field when applying rope scaling. YaRN tasks are unaffected either way: the
    # validator bakes the extended value into the base model miners receive.
    context_window_ok = True
    original_max_pos = getattr(original_config, "max_position_embeddings", None)
    finetuned_max_pos = getattr(finetuned_config, "max_position_embeddings", None)
    if isinstance(original_max_pos, int) and isinstance(finetuned_max_pos, int):
        if finetuned_max_pos < original_max_pos:
            context_window_ok = False
            logger.info(
                f"Context window shrunk: base max_position_embeddings={original_max_pos} "
                f"submitted={finetuned_max_pos} - this would shorten the evaluation set"
            )

    logger.info(
        f"Architecture same: {architecture_same}, Architecture classes match: {architecture_classes_match}, "
        f"Context window ok: {context_window_ok}"
    )
    return architecture_same and architecture_classes_match and context_window_ok


@retry_on_5xx()
def check_for_lora(model_id: str, local_files_only: bool = False) -> bool:
    """
    Check if a Hugging Face model has LoRA adapters by looking for adapter_config.json.

    Args:
        model_id (str): The Hugging Face model ID (e.g., 'username/model-name') or path
        local_files_only (bool): If True, only check local files without making API calls

    Returns:
        bool: True if it's a LoRA adapter, False otherwise
    """
    LORA_CONFIG_FILE = "adapter_config.json"
    try:
        if local_files_only:
            cache_dir = os.path.expanduser("~/.cache/huggingface/hub")
            repo_path = os.path.join(cache_dir, "models--" + model_id.replace("/", "--"))
            if os.path.exists(repo_path):
                for root, dirs, files in os.walk(repo_path):
                    if ".no_exist" in root:
                        continue
                    if LORA_CONFIG_FILE in files:
                        config_path = os.path.join(root, LORA_CONFIG_FILE)
                        if os.path.getsize(config_path) > 0:
                            return True
            return False
        else:
            return LORA_CONFIG_FILE in hf_api.list_repo_files(model_id)
    except Exception as e:
        logger.error(f"Error checking for LoRA adapters: {e}")
        return False


@retry_on_5xx()
def check_lora_has_added_tokens(model_id: str, local_files_only: bool = False) -> bool:
    """
    Check if a LoRA repo includes added_tokens.json.

    This is used to decide whether we need to merge LoRA into base model
    before launching SGLang.
    """
    ADDED_TOKENS_FILE = "added_tokens.json"
    try:
        if local_files_only:
            cache_dir = os.path.expanduser("~/.cache/huggingface/hub")
            repo_path = os.path.join(cache_dir, "models--" + model_id.replace("/", "--"))
            if os.path.exists(repo_path):
                for root, dirs, files in os.walk(repo_path):
                    if ".no_exist" in root:
                        continue
                    if ADDED_TOKENS_FILE in files:
                        token_file = os.path.join(root, ADDED_TOKENS_FILE)
                        if os.path.getsize(token_file) > 0:
                            return True
            return False
        return ADDED_TOKENS_FILE in hf_api.list_repo_files(model_id)
    except Exception as e:
        logger.error(f"Error checking for added_tokens.json in LoRA repo: {e}")
        return False

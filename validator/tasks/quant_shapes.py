"""Which base models a quant task may use, per kind: dense, no remote code, a type tested for the kind, packable shapes.

The check reads the validator's own download of the model's config.json, never miner-supplied metadata.
Parameter bounds are not checked here; they stay in the model-pool query. A chat-data quant task also
needs a tokenizer with its own chat template (filter_has_chat_template).
"""

import asyncio
import json
from collections.abc import Collection
from typing import AsyncGenerator

from huggingface_hub import hf_hub_download

from core.constants.credentials import HUGGINGFACE_TOKEN
from core.constants.quant import QUANT_MODEL_CONFIG_FILENAME
from core.logging import get_logger
from core.models.quant_models import QuantKind
from core.tokenizer_utils import read_chat_template
from validator.evaluation.quant_gguf import expected_gguf_base


logger = get_logger(__name__)


class QuantConfigUnavailable(Exception):
    """config.json of a model could not be downloaded, so whether a compression kind fits it is not known
    (check_quant_kind_fit). Never read as a fit: the caller decides what an unchecked model does."""


# Dense architectures vLLM loads natively (no trust_remote_code) that every kind of task can use (MLX and GGUF add checks
# of their own: mlx_supported, gguf_supported). The shared quant pools take these only: their models also train text tasks.
QUANT_SUPPORTED_MODEL_TYPES = (
    "llama",
    "qwen2",
    "qwen3",
    "mistral",
    "gemma2",
    "gemma3_text",
    "phi3",
    "olmo2",
    "granite",
    "smollm3",
)
# More dense architectures a task of a named kind can use, checked for that kind alone (general slots check their drawn
# kind). Each was tested kind by kind on one small public model, on an H100 in the quant-evaluator image (GGUF: the
# layout check, gguf_supported, from convert_hf_to_gguf).
QUANT_KIND_MODEL_TYPES: dict[QuantKind, tuple[str, ...]] = {
    # Free also takes the types vLLM loads natively and scores within 0.005 nats of HF transformers in bf16 (probe A,
    # 28 Dec 2026, one model each); it needs no packed shapes. starcoder2 runs on vLLM's Transformers backend.
    QuantKind.FREE: ("exaone4", "lfm2", "gemma", "falcon_h1", "opt", "phi", "starcoder2"),
    QuantKind.FIXED: ("exaone4",),
    QuantKind.MIXED: ("exaone4",),
    QuantKind.MLX: ("exaone4",),
    QuantKind.GGUF: ("exaone4",),
}
# Any of these in config.json marks a mixture-of-experts model, which is not supported.
MOE_CONFIG_KEYS = ("num_local_experts", "num_experts", "n_routed_experts", "moe_intermediate_size", "num_experts_per_tok")
_REQUIRED_SHAPE_KEYS = ("hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads")
# Architectures an MLX task cannot use. Granite is allowed: stock mlx_lm.convert keeps its o_proj, down_proj and lm_head
# at 8-bit, which the one-format MLX check rejects, so a miner passes their own quant_predicate (docs/miner_compression.md).
MLX_UNSUPPORTED_MODEL_TYPES: tuple[str, ...] = ()


def quant_kind_compatible(config: dict, kind: QuantKind, group_size: int = 128, *, shared_pool: bool = False) -> str | None:
    """None when the model's type and shapes fit a task of this kind, else why not. shared_pool: QUANT_SUPPORTED_MODEL_TYPES
    only, without the kind's QUANT_KIND_MODEL_TYPES.

    A free upload is decoded to bf16 before scoring, so it has no packed layout and no group size: the shape keys and
    the divisibility rule hold only for the packed kinds. Group 128 is the largest launch group size, so divisibility by
    128 covers every launch format. The MLX and GGUF checks of their own are mlx_supported and gguf_supported
    (quant_kind_supported runs all of them).
    """
    if "auto_map" in config:
        return "requires remote code (auto_map)"
    model_type = config.get("model_type")
    kind_types = () if shared_pool else QUANT_KIND_MODEL_TYPES.get(kind, ())
    if model_type not in QUANT_SUPPORTED_MODEL_TYPES and model_type not in kind_types:
        return f"model_type {model_type!r} is not supported for {kind.value} tasks"
    moe_keys = [key for key in MOE_CONFIG_KEYS if key in config]
    if moe_keys:
        return f"mixture-of-experts config keys {moe_keys}"
    if kind == QuantKind.FREE:
        return None
    missing = [key for key in _REQUIRED_SHAPE_KEYS if key not in config]
    if missing:
        return f"missing shape keys {missing}"

    head_dim = config.get("head_dim") or config["hidden_size"] // config["num_attention_heads"]
    dims = {
        "hidden_size": config["hidden_size"],
        "intermediate_size": config["intermediate_size"],
        "num_key_value_heads * head_dim": config["num_key_value_heads"] * head_dim,
    }
    for name, value in dims.items():
        if value % group_size:
            return f"{name}={value} is not divisible by group size {group_size}"
    return None


def quant_compatible(config: dict, group_size: int = 128) -> str | None:
    """None when the model fits every launch format of the free, fixed and mixed kinds, else why not: the check of the
    shared quant pools, whose tasks may draw any of those kinds."""
    for kind in (QuantKind.FIXED, QuantKind.MIXED, QuantKind.FREE):
        reason = quant_kind_compatible(config, kind, group_size, shared_pool=True)
        if reason:
            return reason
    return None


def quant_kind_supported(config: dict, kind: QuantKind) -> str | None:
    """None when a task of this kind can use the model (quant_kind_compatible, then mlx_supported or gguf_supported for
    those kinds), else why not."""
    reason = quant_kind_compatible(config, kind)
    if reason is None and kind == QuantKind.MLX:
        reason = mlx_supported(config)
    if reason is None and kind == QuantKind.GGUF:
        reason = gguf_supported(config)
    return reason


def quant_kinds_supported(config: dict) -> list[QuantKind]:
    """The kinds of task that can use the model, in QuantKind order."""
    return [kind for kind in QuantKind if quant_kind_supported(config, kind) is None]


async def _download_config(model_id: str, token: str | None) -> dict:
    path = await asyncio.to_thread(hf_hub_download, model_id, QUANT_MODEL_CONFIG_FILENAME, token=token)
    with open(path) as f:
        return json.load(f)


async def filter_quant_compatible(
    models: AsyncGenerator[str, None], token: str | None = HUGGINGFACE_TOKEN, kind: QuantKind | None = None
) -> AsyncGenerator[str, None]:
    """Yield only the model ids whose config.json passes quant_compatible (or, with kind, quant_kind_compatible for that
    kind); skip (and log) the rest.

    token defaults to the validator's HUGGINGFACE_TOKEN because huggingface_hub reads HF_TOKEN, not
    HUGGINGFACE_TOKEN: without it the gated families (meta-llama, gemma) fail the config download and
    drop out of the pool.
    """
    async for model_id in models:
        try:
            config = await _download_config(model_id, token)
        except Exception as e:
            logger.warning(f"Skipping {model_id} for quant: could not read {QUANT_MODEL_CONFIG_FILENAME}: {e}")
            continue
        reason = quant_compatible(config) if kind is None else quant_kind_compatible(config, kind)
        if reason:
            logger.info(f"Skipping {model_id} for quant: {reason}")
            continue
        yield model_id


async def filter_some_kind_supported(
    models: AsyncGenerator[str, None], kinds: Collection[QuantKind], token: str | None = HUGGINGFACE_TOKEN
) -> AsyncGenerator[str, None]:
    """Yield only the model ids at least one of kinds can use (quant_kind_supported); skip (and log) the rest. For a text
    task a compression task later compresses: its slot's kind is drawn after the text model and changes to a kind that fits
    when the drawn one does not (quant_kind_draw.slot_draw_for_model), so the model only needs one kind it fits."""
    async for model_id in models:
        try:
            config = await _download_config(model_id, token)
        except Exception as e:
            logger.warning(
                f"Skipping {model_id} for a compression-linked task: could not read {QUANT_MODEL_CONFIG_FILENAME}: {e}"
            )
            continue
        try:
            reasons = [f"{kind.value}: {why}" for kind in kinds if (why := quant_kind_supported(config, kind)) is not None]
        except Exception as e:
            logger.warning(f"Skipping {model_id} for a compression-linked task: unreadable {QUANT_MODEL_CONFIG_FILENAME}: {e}")
            continue
        if len(reasons) == len(kinds):
            logger.info(f"Skipping {model_id} for a compression-linked task: no compression kind fits ({'; '.join(reasons)})")
            continue
        yield model_id


def gguf_supported(config: dict) -> str | None:
    """None when a GGUF file can be held to the model (expected_gguf_base accepts its config.json), else why not."""
    try:
        expected_gguf_base(config, 1)
    except (ValueError, TypeError, KeyError) as e:
        return str(e) or type(e).__name__
    return None


async def filter_gguf_supported(
    models: AsyncGenerator[str, None], token: str | None = HUGGINGFACE_TOKEN
) -> AsyncGenerator[str, None]:
    """Yield only the model ids a GGUF task can use (gguf_supported); skip (and log) the rest. For the input model of a
    slot that drew GGUF: on any other base every repo of the task would be an evaluation error."""
    async for model_id in models:
        try:
            config = await _download_config(model_id, token)
        except Exception as e:
            logger.warning(f"Skipping {model_id} for a GGUF task: could not read {QUANT_MODEL_CONFIG_FILENAME}: {e}")
            continue
        reason = gguf_supported(config)
        if reason:
            logger.info(f"Skipping {model_id} for a GGUF task: {reason}")
            continue
        yield model_id


def mlx_supported(config: dict) -> str | None:
    """None when an MLX task can use the model, else why not."""
    model_type = config.get("model_type")
    if model_type in MLX_UNSUPPORTED_MODEL_TYPES:
        return f"model_type {model_type!r} is not supported by MLX tasks"
    return None


async def filter_mlx_supported(
    models: AsyncGenerator[str, None], token: str | None = HUGGINGFACE_TOKEN
) -> AsyncGenerator[str, None]:
    """Yield only the model ids an MLX task can use (mlx_supported); skip (and log) the rest."""
    async for model_id in models:
        try:
            config = await _download_config(model_id, token)
        except Exception as e:
            logger.warning(f"Skipping {model_id} for an MLX task: could not read {QUANT_MODEL_CONFIG_FILENAME}: {e}")
            continue
        reason = mlx_supported(config)
        if reason:
            logger.info(f"Skipping {model_id} for an MLX task: {reason}")
            continue
        yield model_id


async def filter_has_chat_template(
    models: AsyncGenerator[str, None], token: str | None = HUGGINGFACE_TOKEN
) -> AsyncGenerator[str, None]:
    """Yield only the model ids whose tokenizer ships a chat template; skip (and log) the rest.

    Chat-data quant tasks label chat rows with `tokenizer_default`, the base tokenizer's own template, as the continuous-SFT
    boss task does, and resolve_chat_template raises when there is none, failing prep. The template is read the
    way the LoRA-merge paths read it (read_chat_template: chat_template.jinja, else a string chat_template in
    tokenizer_config.json). A tokenizer that keeps only named templates in tokenizer_config.json reads as none
    and is skipped, which only narrows the pool; an unreadable tokenizer is skipped too.
    """
    async for model_id in models:
        if await asyncio.to_thread(read_chat_template, model_id, token):
            yield model_id
        else:
            logger.info(f"Skipping {model_id} for a chat quant task: its tokenizer has no chat template")


async def check_quant_kind_fit(model_id: str, kind: QuantKind, token: str | None = HUGGINGFACE_TOKEN) -> str | None:
    """Why a task of this kind cannot use the model (quant_kind_supported), else None. For a compression task chained on a
    text task, whose model is drawn from the whole text band: a reason makes the slot take another kind that the model fits
    (quant_kind_draw.slot_draw_for_model). A config.json that cannot be downloaded raises QuantConfigUnavailable (nothing
    is known, and it is not a fit); one that is malformed (not JSON, not a dict, or shapes the check cannot read) gives a
    reason: no repo could pass on it."""
    try:
        config = await _download_config(model_id, token)
    except json.JSONDecodeError as e:
        reason = f"malformed {QUANT_MODEL_CONFIG_FILENAME} ({type(e).__name__}: {e})"
        logger.info(f"A {kind.value} compression task cannot use {model_id}: {reason}")
        return reason
    except Exception as e:
        raise QuantConfigUnavailable(f"could not read {QUANT_MODEL_CONFIG_FILENAME} of {model_id}: {e}") from e
    try:
        reason = quant_kind_supported(config, kind)
    except Exception as e:
        reason = f"malformed {QUANT_MODEL_CONFIG_FILENAME} ({type(e).__name__}: {e})"
    if reason:
        logger.info(f"A {kind.value} compression task cannot use {model_id}: {reason}")
    return reason

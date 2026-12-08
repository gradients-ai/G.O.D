"""
Model augmentation: weight modifications that make a text task's starting model need genuine recovery.

Version 1 configs run trainer/model_prep/augmentation_v1.py. Version 2 configs apply a list of ops, each
scaled by a depth profile and by a damage scale. Every random draw comes from a stream seeded by
(config seed, op index, parameter name), so the result does not depend on parameter order or device, and the
random directions are the same at every damage scale: only their magnitudes change with the scale, up to
per-op caps past which an op's effect stays constant.
"""

import math
import re
import zlib
from collections.abc import Callable
from functools import partial

import numpy as np
import torch

from core.models.model_prep_models import AUGMENTATION_VERSION_MIXED
from core.models.model_prep_models import AUGMENTATION_VERSION_SINGLE
from core.models.model_prep_models import AugmentationConfig
from core.models.model_prep_models import AugmentationLayerGroup
from core.models.model_prep_models import AugmentationOp
from core.models.model_prep_models import AugmentationOpType
from core.models.model_prep_models import DepthProfile
from core.models.model_prep_models import ShuffleSelector
from trainer.model_prep import augmentation_v1
from trainer.model_prep.layer_groups import classify_layer


CHUNK_ELEMENTS = 1 << 22
THRESHOLD_SAMPLE_LIMIT = 1 << 22
POWER_ITERATIONS = 30
DEFAULT_BLOCK_POSITION = 0.5
MAX_SMALL_MAGNITUDE_FRACTION = 0.7
MAX_RANDOM_FRACTION = 0.5
MAX_ROW_FRACTION = 0.25
# Added singular values stay within the tensor's own spectrum.
MAX_GAIN_FRACTION = 0.25
# Slices whose log norm is further than this many robust standard deviations from the median keep their norm.
GAIN_MAX_ROBUST_Z = 3.0
# Fraction past a slice's key over which its norm moves all the way to its partner's.
GAIN_RAMP = MAX_GAIN_FRACTION
MAX_LOWRANK_STRENGTH = 0.5
MAX_DEPTH_GAIN_SCALE = 1.0
ALL_LAYER_GROUPS = frozenset(group.value for group in AugmentationLayerGroup)

_BLOCK_INDEX = re.compile(r"(?:^|\.)(\d+)(?:\.|$)")
_UINT64_MASK = (1 << 64) - 1


# --- Randomness ---

def op_rng(seed: int, op_index: int, name: str, stream: int = 0) -> np.random.Generator:
    """Random stream for one (seed, op, parameter) and sub-stream; independent of iteration order and device."""
    return np.random.default_rng([seed & _UINT64_MASK, op_index, zlib.crc32(name.encode()), stream])


def standard_normal(rng: np.random.Generator, numel: int, device: torch.device, chunk: int = CHUNK_ELEMENTS) -> torch.Tensor:
    """Flat float32 N(0, 1) draws generated on the host in chunks and copied to the device."""
    out = torch.empty(numel, dtype=torch.float32, device=device)
    for start in range(0, numel, chunk):
        end = min(start + chunk, numel)
        out[start:end] = torch.from_numpy(rng.standard_normal(end - start, dtype=np.float32)).to(device)
    return out


def uniform_keys(rng: np.random.Generator, numel: int, device: torch.device) -> torch.Tensor:
    """Flat float32 U[0, 1) draws on the device."""
    return torch.from_numpy(rng.random(numel, dtype=np.float32)).to(device)


# --- Depth ---

def block_index(name: str) -> int | None:
    """First integer component of a dotted parameter name, e.g. 7 for `model.layers.7.mlp.up_proj.weight`."""
    match = _BLOCK_INDEX.search(name)
    return int(match.group(1)) if match else None


def block_positions(names: list[str]) -> dict[str, float]:
    """Block position in [0, 1] per parameter; names without a block index, or a model with one block, get 0.5."""
    indices = {name: block_index(name) for name in names}
    found = [index for index in indices.values() if index is not None]
    last = max(found, default=0)
    return {
        name: index / last if index is not None and last > 0 else DEFAULT_BLOCK_POSITION
        for name, index in indices.items()
    }


def profile_value(profile: DepthProfile | None, x: float) -> float:
    """Depth multiplier a(x); 1 when the op has no profile."""
    if profile is None:
        return 1.0
    total = 1.0 + sum(
        amplitude * math.cos(math.pi * (k + 1) * x + phase)
        for k, (amplitude, phase) in enumerate(zip(profile.amplitudes, profile.phases))
    )
    return min(max(total, profile.low), profile.high)


# --- Ops: float32 tensor in, float32 tensor out ---

def reference_scale(w: torch.Tensor) -> float:
    """Standard deviation of w, or mean |w| when the tensor has one element or zero spread."""
    if w.numel() > 1:
        std = w.std().item()
        if std > 0:
            return std
    return w.abs().mean().item()


def add_noise(w: torch.Tensor, strength: float, rng: np.random.Generator) -> torch.Tensor:
    """w + strength * std(w) * eps, eps iid N(0, 1)."""
    eps = standard_normal(rng, w.numel(), w.device).view_as(w)
    return w + (strength * reference_scale(w)) * eps


def magnitude_threshold(
    magnitudes: torch.Tensor, q: float, rng: np.random.Generator, sample_limit: int = THRESHOLD_SAMPLE_LIMIT
) -> float:
    """q-quantile of a flat magnitude tensor, estimated from at most sample_limit entries drawn with replacement."""
    if magnitudes.numel() > sample_limit:
        picks = torch.from_numpy(rng.integers(0, magnitudes.numel(), size=sample_limit)).to(magnitudes.device)
        magnitudes = magnitudes[picks]
    ordered = torch.sort(magnitudes).values
    return ordered[min(int(q * ordered.numel()), ordered.numel() - 1)].item()


def rotate_magnitudes(values: torch.Tensor, selected: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
    """Move each selected entry's magnitude one step along the selected entries' key order; signs stay in place.

    Zero entries count as positive, so the multiset of magnitudes is unchanged exactly.
    """
    positions = torch.nonzero(selected, as_tuple=True)[0]
    if positions.numel() < 2:
        return values
    ordered = positions[torch.sort(keys[positions], stable=True).indices]
    magnitudes = values[ordered].abs()
    signs = torch.where(values[ordered] < 0, -1.0, 1.0)
    out = values.clone()
    out[ordered] = signs * torch.roll(magnitudes, 1)
    return out


def shuffle_entries(
    w: torch.Tensor,
    selector: ShuffleSelector,
    fraction: float,
    rng_for: Callable[[int], np.random.Generator],
    chunk: int = CHUNK_ELEMENTS,
    sample_limit: int = THRESHOLD_SAMPLE_LIMIT,
) -> torch.Tensor:
    """Permute magnitudes within a selected set of entries (SMALL_MAGNITUDE or RANDOM), chunk by chunk.

    Every entry gets a fixed random key that orders the permutation. SMALL_MAGNITUDE selects entries below the
    fraction-quantile of |w|; RANDOM selects entries whose key is below fraction. The selected set grows with fraction.
    """
    flat = w.reshape(-1)
    threshold = None
    if selector == ShuffleSelector.SMALL_MAGNITUDE:
        threshold = magnitude_threshold(flat.abs(), fraction, rng_for(0), sample_limit)
    key_rng = rng_for(1)
    pieces = []
    for start in range(0, flat.numel(), chunk):
        piece = flat[start:start + chunk]
        keys = uniform_keys(key_rng, piece.numel(), w.device)
        selected = piece.abs() < threshold if threshold is not None else keys < fraction
        pieces.append(rotate_magnitudes(piece, selected, keys))
    return torch.cat(pieces).view_as(w)


def shuffle_rows(
    w: torch.Tensor, fraction: float, rng_for: Callable[[int], np.random.Generator], chunk: int = CHUNK_ELEMENTS
) -> torch.Tensor:
    """Permute magnitudes within each row of a random fraction of rows; signs stay in place."""
    rows, cols = w.shape
    selected_rows = uniform_keys(rng_for(0), rows, w.device) < fraction
    order_rng = rng_for(1)
    rows_per_chunk = max(1, chunk // cols)
    out = w.clone()
    for start in range(0, rows, rows_per_chunk):
        end = min(start + rows_per_chunk, rows)
        keys = uniform_keys(order_rng, (end - start) * cols, w.device).view(end - start, cols)
        chosen = torch.nonzero(selected_rows[start:end], as_tuple=True)[0]
        if chosen.numel() == 0 or cols < 2:
            continue
        block = w[start:end][chosen]
        order = torch.sort(keys[chosen], dim=1, stable=True).indices
        magnitudes = torch.roll(block.abs().gather(1, order), 1, dims=1)
        new_abs = torch.empty_like(block).scatter_(1, order, magnitudes)
        out[start + chosen] = torch.where(block < 0, -new_abs, new_abs)
    return out


def bulk_slices(norms: torch.Tensor, max_z: float = GAIN_MAX_ROBUST_Z) -> torch.Tensor:
    """Mask of the slices whose log norm is within max_z robust standard deviations (1.4826 MAD) of the median.

    Outlier slices, such as the tiny input columns that pair with a model's massive activation channels, carry
    norms the rest of the network depends on: moving one onto an ordinary slice breaks the model outright.
    """
    log_norms = norms.clamp_min(1e-30).log()
    deviation = (log_norms - log_norms.median()).abs()
    return deviation <= max_z * 1.4826 * deviation.median()


def exchange_norms(w: torch.Tensor, fraction: float, keys: torch.Tensor, dim: int) -> torch.Tensor:
    """Move the log norm of each selected slice along dim toward the norm of its partner.

    Every slice with an ordinary norm (bulk_slices) is paired with the previous one along the key order, whatever
    the fraction. A slice is selected once fraction passes its key; with share s = min((fraction - key) / GAIN_RAMP, 1)
    and angle t = s * pi / 2, its log norm's deviation from the median becomes cos(t) times its own plus sin(t) times
    its partner's. The result changes continuously with the fraction (no slice switches on at full strength), the
    spread of the log norms is kept, and a fully moved set of slices exchanges its norms exactly.
    """
    norms = w.norm(dim=1 - dim)
    positions = torch.nonzero(bulk_slices(norms), as_tuple=True)[0]
    if fraction <= 0 or positions.numel() < 2:
        return w
    ordered = positions[torch.sort(keys[positions], stable=True).indices]
    log_norms = norms[ordered].clamp_min(1e-30).log()
    deviations = log_norms - log_norms.median()
    angle = ((fraction - keys[ordered]) / GAIN_RAMP).clamp(0.0, 1.0) * (math.pi / 2)
    moved = torch.cos(angle) * deviations + torch.sin(angle) * torch.roll(deviations, 1)
    factors = torch.ones_like(norms)
    factors[ordered] = torch.exp(moved - deviations)
    return w * (factors[:, None] if dim == 0 else factors[None, :])


def apply_gain(w: torch.Tensor, fraction: float, rng: np.random.Generator) -> torch.Tensor:
    """Move the norms of a fraction of rows toward their partners' norms, then of a fraction of columns.

    Each step rescales whole rows or columns to norms between existing ones, so the distribution of channel norms
    stays where it was; the result is rescaled to the tensor's Frobenius norm.
    """
    row_keys = uniform_keys(rng, w.shape[0], w.device)
    column_keys = uniform_keys(rng, w.shape[1], w.device)
    return with_norm_of(exchange_norms(exchange_norms(w, fraction, row_keys, 0), fraction, column_keys, 1), w)


def largest_singular_value(w: torch.Tensor, rng: np.random.Generator, iterations: int = POWER_ITERATIONS) -> float:
    """Largest singular value of a 2-D tensor by power iteration from a random start."""
    v = standard_normal(rng, w.shape[1], w.device)
    sigma = 0.0
    for _ in range(iterations):
        v = v / v.norm().clamp_min(1e-30)
        u = w @ v
        sigma = u.norm().item()
        v = w.T @ u
    return sigma


def random_orthonormal(rng: np.random.Generator, rows: int, rank: int) -> np.ndarray:
    """rows x rank matrix with orthonormal columns, from the QR of a Gaussian matrix."""
    q, r = np.linalg.qr(rng.standard_normal((rows, rank)))
    return q * np.sign(np.diag(r))


def add_lowrank(w: torch.Tensor, strength: float, rank: int, rng: np.random.Generator) -> torch.Tensor:
    """w + sum_i (strength * sigma1(w) / i) * u_i v_i^T over i = 1..rank, with U, V random orthonormal sets.

    The added singular values decay with i, as a trained matrix's leading singular values do.
    """
    rank = min(rank, *w.shape)
    u = torch.from_numpy(random_orthonormal(rng, w.shape[0], rank).astype(np.float32)).to(w.device)
    v = torch.from_numpy(random_orthonormal(rng, w.shape[1], rank).astype(np.float32)).to(w.device)
    decay = 1.0 / torch.arange(1, rank + 1, dtype=torch.float32, device=w.device)
    sigma1 = largest_singular_value(w, rng)
    return w + (strength * sigma1) * ((u * decay) @ v.T)


# --- Version 2 driver ---

def _op_groups(op: AugmentationOp) -> frozenset[str]:
    return frozenset(group.value for group in op.layer_groups) or ALL_LAYER_GROUPS


def op_targets(op: AugmentationOp, name: str, param: torch.Tensor) -> bool:
    """Whether an op modifies a parameter: wash takes every float tensor, the others 2-D weights in their groups."""
    if not param.is_floating_point():
        return False
    if op.op_type == AugmentationOpType.WASH:
        return True
    return param.dim() == 2 and name.endswith("weight") and classify_layer(name) in _op_groups(op)


def with_norm_of(result: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """result rescaled to the Frobenius norm of reference, so an op leaves a tensor's norm where it was."""
    return result * (reference.norm() / result.norm().clamp_min(1e-30))


def step_unchanged(stored: torch.Tensor, previous: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """Move every entry of stored that equals previous to the adjacent representable value, up or down at random.

    previous is the tensor before augmentation, so no entry of the result equals its original value.

    The wash is added in float32 and rounded to the storage dtype; in bfloat16 or float16 a small relative noise
    rounds back to the same value for most entries. One step of the storage dtype is the smallest change it can hold.
    """
    unchanged = stored == previous
    if not unchanged.any():
        return stored
    keys = uniform_keys(rng, stored.numel(), stored.device).view_as(stored)
    direction = torch.where(keys < 0.5, -math.inf, math.inf).to(stored.dtype)
    return torch.where(unchanged, torch.nextafter(stored, direction), stored)


def apply_op(
    w: torch.Tensor, op: AugmentationOp, scale: float, depth: float, rng_for: Callable[[int], np.random.Generator]
) -> torch.Tensor:
    """One op on a float32 tensor at damage scale `scale` and depth multiplier `depth`.

    Noise and lowrank are rescaled to the tensor's Frobenius norm; shuffle and gain keep it by construction. The
    only norm change is gain's log-offset, which varies smoothly with depth.
    """
    strength = max(op.intensity * scale * depth, 0.0)
    if op.op_type == AugmentationOpType.WASH:
        return add_noise(w, op.intensity, rng_for(0))
    if op.op_type == AugmentationOpType.NOISE:
        return with_norm_of(add_noise(w, strength, rng_for(0)), w)
    if op.op_type == AugmentationOpType.SHUFFLE:
        if op.selector == ShuffleSelector.ROWS:
            return shuffle_rows(w, min(strength, MAX_ROW_FRACTION), rng_for)
        limit = MAX_SMALL_MAGNITUDE_FRACTION if op.selector == ShuffleSelector.SMALL_MAGNITUDE else MAX_RANDOM_FRACTION
        return shuffle_entries(w, op.selector, min(strength, limit), rng_for)
    if op.op_type == AugmentationOpType.GAIN:
        log_offset = (op.depth_gain or 0.0) * min(scale, MAX_DEPTH_GAIN_SCALE) * (depth - 1.0)
        return apply_gain(w, min(strength, MAX_GAIN_FRACTION), rng_for(0)) * math.exp(log_offset)
    if op.op_type == AugmentationOpType.LOWRANK:
        return with_norm_of(add_lowrank(w, min(strength, MAX_LOWRANK_STRENGTH), op.rank, rng_for(0)), w)
    raise ValueError(f"unknown augmentation op: {op.op_type}")


def _augment_mixed(model, config: AugmentationConfig, scale: float) -> None:
    params = dict(model.named_parameters())
    positions = block_positions(list(params))
    print(f"Augmenting with {len(config.ops)} ops (damage_scale={scale:.4f}, seed={config.seed})")
    # Each op's draws depend only on (seed, op index, parameter name), so the ops run parameter by parameter;
    # the wash compares against the parameter as it was before any op.
    with torch.no_grad():
        for name, param in params.items():
            ops = [(index, op) for index, op in enumerate(config.ops) if op_targets(op, name, param)]
            original = param.detach().clone() if any(op.op_type == AugmentationOpType.WASH for _, op in ops) else None
            for op_index, op in ops:
                depth = profile_value(op.profile, positions[name])
                rng_for = partial(op_rng, config.seed, op_index, name)
                result = apply_op(param.detach().float(), op, scale, depth, rng_for).to(param.dtype)
                if op.op_type == AugmentationOpType.WASH:
                    result = step_unchanged(result, original, rng_for(1))
                param.data.copy_(result)


def augment_model(model, config: AugmentationConfig, damage_scale: float | None = None) -> None:
    """Augment a loaded model in place.

    Version 1 configs run the version 1 code. Version 2 applies config.ops at multiplier damage_scale, else
    config.damage_scale, else 1.0; wash is never scaled.
    """
    if config.version == AUGMENTATION_VERSION_SINGLE:
        augmentation_v1.augment_model(model, config)
        return
    if config.version != AUGMENTATION_VERSION_MIXED:
        raise ValueError(f"unknown augmentation config version: {config.version}")
    scale = damage_scale if damage_scale is not None else config.damage_scale
    _augment_mixed(model, config, 1.0 if scale is None else scale)


def targeted_parameter_names(model, config: AugmentationConfig) -> list[str]:
    """Names of the parameters a version 2 config modifies (every op, wash included), in model order."""
    if config.version != AUGMENTATION_VERSION_MIXED:
        raise ValueError("targeted parameter names are defined for version 2 configs")
    return [
        name for name, param in model.named_parameters()
        if any(op_targets(op, name, param) for op in config.ops)
    ]


def augment_for_publish(model, config: AugmentationConfig, already_published: bool, publish: Callable[[], None]) -> None:
    """Augment the loaded model in place, then publish it unless a complete copy is already published.

    The weights are augmented either way: augmentation is deterministic from the seed, and the baseline
    stats computed afterwards must describe the model the miners receive.
    """
    augment_model(model, config)
    if not already_published:
        publish()

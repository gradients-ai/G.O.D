"""
Pure functions for deciding augmentation config.
No heavy dependencies — only stdlib, core models, and validator constants.
"""

import math
import random
import secrets
from typing import TypeVar

import validator.tasks.prep.constants as vcst
from core.models.model_prep_models import AUGMENTATION_VERSION_MIXED
from core.models.model_prep_models import AugmentationConfig
from core.models.model_prep_models import AugmentationLayerGroup
from core.models.model_prep_models import AugmentationOp
from core.models.model_prep_models import AugmentationOpType
from core.models.model_prep_models import AugmentationScope
from core.models.model_prep_models import AugmentationType
from core.models.model_prep_models import DepthProfile
from core.models.model_prep_models import ShuffleSelector
from core.models.task_models import TaskType


T = TypeVar("T", AugmentationType, AugmentationScope, AugmentationOpType, ShuffleSelector)

# OS randomness: the process-wide Mersenne Twister is predictable from its other outputs.
_SYSTEM_RANDOM = random.SystemRandom()
AUGMENTATION_SEED_BITS = 63


def draw_augmentation_seed() -> int:
    """Unguessable seed for one task's augmentation; 63 bits fit a signed bigint and are far too many to search."""
    return secrets.randbits(AUGMENTATION_SEED_BITS)


def weighted_choice(weights: dict[T, float], rng: random.Random) -> T:
    """Pick an enum member from a weighted dict, normalising weights at runtime."""
    keys = list(weights.keys())
    vals = list(weights.values())
    total = sum(vals)
    normalised = [v / total for v in vals]
    return rng.choices(keys, weights=normalised, k=1)[0]


def seeded_intensity(aug_type: AugmentationType, rng: random.Random) -> float:
    """Return a random intensity for each augmentation type, driven by the seeded RNG."""
    low, high = vcst.AUGMENTATION_INTENSITY_RANGES.get(aug_type, (0.01, 0.01))
    return rng.uniform(low, high)


def _draw_layer_groups(rng: random.Random) -> list[AugmentationLayerGroup]:
    """Empty (every group) or a random non-empty proper subset, in enum order."""
    if rng.random() < vcst.AUGMENTATION_ALL_GROUPS_PROBABILITY:
        return []
    groups = list(AugmentationLayerGroup)
    subset = set(rng.sample(groups, rng.randint(1, len(groups) - 1)))
    return [group for group in groups if group in subset]


def _draw_profile(rng: random.Random) -> DepthProfile:
    limit = vcst.AUGMENTATION_PROFILE_MAX_AMPLITUDE
    return DepthProfile(
        amplitudes=[rng.uniform(-limit, limit) for _ in range(vcst.AUGMENTATION_PROFILE_MODES)],
        phases=[rng.uniform(0.0, 2 * math.pi) for _ in range(vcst.AUGMENTATION_PROFILE_MODES)],
    )


def _draw_op(op_type: AugmentationOpType, rng: random.Random) -> AugmentationOp:
    """One damaging op: selector (shuffle), intensity, layer groups, depth profile and its type-specific field."""
    selector: ShuffleSelector | None = None
    if op_type == AugmentationOpType.SHUFFLE:
        selector = weighted_choice(vcst.AUGMENTATION_SHUFFLE_SELECTOR_WEIGHTS, rng)
        low, high = vcst.AUGMENTATION_SHUFFLE_INTENSITY_RANGES[selector]
    else:
        low, high = vcst.AUGMENTATION_OP_INTENSITY_RANGES[op_type]
    intensity = rng.uniform(low, high)
    layer_groups = _draw_layer_groups(rng)
    profile = _draw_profile(rng)
    rank = rng.randint(*vcst.AUGMENTATION_LOWRANK_RANK_RANGE) if op_type == AugmentationOpType.LOWRANK else None
    depth_gain = rng.uniform(*vcst.AUGMENTATION_GAIN_DEPTH_RANGE) if op_type == AugmentationOpType.GAIN else None
    return AugmentationOp(
        op_type=op_type,
        intensity=intensity,
        layer_groups=layer_groups,
        profile=profile,
        selector=selector,
        rank=rank,
        depth_gain=depth_gain,
    )


def draw_mixed_config(seed: int) -> AugmentationConfig:
    """Version 2 config: distinct damaging ops, a trailing wash op and a loss target, all reproducible from the seed.

    Every mix has a noise op: its strength has no upper limit, so the loss target is always within reach.
    """
    rng = random.Random(seed)
    num_ops = rng.randint(*vcst.AUGMENTATION_OPS_PER_TASK_RANGE)
    remaining = dict(vcst.AUGMENTATION_OP_WEIGHTS)
    ops = [_draw_op(AugmentationOpType.NOISE, rng)]
    for _ in range(num_ops - 1):
        op_type = weighted_choice(remaining, rng)
        del remaining[op_type]
        ops.append(_draw_op(op_type, rng))
    ops.append(AugmentationOp(op_type=AugmentationOpType.WASH, intensity=vcst.AUGMENTATION_WASH_INTENSITY))
    return AugmentationConfig(
        version=AUGMENTATION_VERSION_MIXED,
        seed=seed,
        ops=ops,
        target_loss_ratio=rng.uniform(*vcst.AUGMENTATION_TARGET_LOSS_RATIO_RANGE),
        min_loss_increase=vcst.AUGMENTATION_MIN_LOSS_INCREASE,
    )


def skip_augmentation_for_params(num_params: int | None) -> bool:
    """True when an augmented copy would be too large to publish during model-prep."""
    if not num_params:
        return False
    return num_params >= int(vcst.AUGMENTATION_SKIP_MIN_SIZE_B * 1_000_000_000)


def maybe_get_augmentation_config(task_type: TaskType) -> AugmentationConfig | None:
    """Randomly decide whether to augment a model and return the full config.

    Text tasks get a version 2 mixed config when AUGMENTATION_MIXED_ENABLED, everything else a version 1 config.
    All random choices after the initial coin flip are driven by a single seed,
    so the config is fully reproducible from {seed}.
    """
    if task_type == TaskType.IMAGETASK and not vcst.AUGMENTATION_ENABLED_IMAGE:
        return None
    elif task_type == TaskType.ENVIRONMENTTASK and not vcst.AUGMENTATION_ENABLED_ENV:
        return None
    elif task_type not in (TaskType.IMAGETASK, TaskType.ENVIRONMENTTASK) and not vcst.AUGMENTATION_ENABLED_TEXT:
        return None

    if _SYSTEM_RANDOM.random() >= vcst.AUGMENTATION_PROBABILITY:
        return None

    seed = draw_augmentation_seed()
    if vcst.AUGMENTATION_MIXED_ENABLED and task_type not in (TaskType.IMAGETASK, TaskType.ENVIRONMENTTASK):
        return draw_mixed_config(seed)
    rng = random.Random(seed)

    aug_type: AugmentationType = weighted_choice(vcst.AUGMENTATION_TYPE_WEIGHTS, rng)
    scope: AugmentationScope = weighted_choice(vcst.AUGMENTATION_SCOPE_WEIGHTS, rng)
    # LAYER_REINIT and WEIGHT_SCALING are the most damaging ops; constrain them to
    # MULTI_LAYER scope so they never hit a single isolated layer or every layer at once.
    if aug_type in (AugmentationType.LAYER_REINIT, AugmentationType.WEIGHT_SCALING):
        scope = AugmentationScope.MULTI_LAYER
    intensity = seeded_intensity(aug_type, rng)

    return AugmentationConfig(
        aug_type=aug_type,
        scope=scope,
        seed=seed,
        intensity=intensity,
    )

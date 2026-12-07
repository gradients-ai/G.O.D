"""AUC table of the indistinguishability checks on toy checkpoints, for version 1 and version 2 augmentation.

Each condition augments toy checkpoints (one config per seed) and compares their check scores with the same toy
seeds unaugmented, so the AUC measures the augmentation rather than which seeds were drawn. Version 1 conditions
draw configs as the validator does for a fixed type. Version 2 conditions are single ops over every layer group
(with the trailing wash) at damage scales 1, 2 and 4, and mixes drawn by the validator's version 2 draw.

    python -m ops.augmentation_validation.toy_report
"""

import contextlib
import io
import math
import multiprocessing
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor

import torch
from pydantic import BaseModel

import validator.tasks.prep.constants as vcst
from core.models.model_prep_models import AUGMENTATION_VERSION_MIXED
from core.models.model_prep_models import AugmentationConfig
from core.models.model_prep_models import AugmentationOp
from core.models.model_prep_models import AugmentationOpType
from core.models.model_prep_models import AugmentationScope
from core.models.model_prep_models import AugmentationType
from core.models.model_prep_models import DepthProfile
from core.models.model_prep_models import ShuffleSelector
from ops.augmentation_validation.checks import WEIGHT_CHECKS
from ops.augmentation_validation.checks import CheckAuc
from ops.augmentation_validation.checks import auc
from ops.augmentation_validation.checks import bit_equal_fraction
from ops.augmentation_validation.checks import float_parameters
from ops.augmentation_validation.checks import run_weight_checks
from ops.augmentation_validation.checks import weight_matrices
from ops.augmentation_validation.toy import toy_checkpoint
from trainer.model_prep.augmentation import augment_model
from validator.tasks.prep.augmentation import draw_mixed_config
from validator.tasks.prep.augmentation import weighted_choice


AUGMENTED_SEEDS = 96
VERSION1_SEEDS = 32
DAMAGE_SCALES = (1.0, 2.0, 4.0)
MIN_SCALING_DISTANCE = 0.05  # version 1 weight_scaling draws closer than this to 1.0 are redrawn
AUGMENTED_SEED_OFFSET = 100_000
SINGLE_OPS: tuple[tuple[AugmentationOpType, ShuffleSelector | None], ...] = (
    (AugmentationOpType.NOISE, None),
    (AugmentationOpType.SHUFFLE, ShuffleSelector.SMALL_MAGNITUDE),
    (AugmentationOpType.SHUFFLE, ShuffleSelector.RANDOM),
    (AugmentationOpType.SHUFFLE, ShuffleSelector.ROWS),
    (AugmentationOpType.GAIN, None),
    (AugmentationOpType.LOWRANK, None),
)


class ToyCondition(BaseModel):
    """One augmentation condition: a config per augmented toy seed and the damage scale to apply it at."""

    name: str
    configs: list[AugmentationConfig]
    damage_scale: float | None = None


class ToyScores(BaseModel):
    """Check scores of one toy checkpoint, and its fraction of parameters bitwise equal to the unaugmented one."""

    checks: dict[str, float]
    bit_equal: float


class ConditionBitEquality(BaseModel):
    condition: str
    max_fraction: float


class ToyReport(BaseModel):
    aucs: list[CheckAuc]
    bit_equality: list[ConditionBitEquality]
    seconds: float

    def auc_of(self, condition: str, check: str) -> float:
        return next(row.auc for row in self.aucs if row.condition == condition and row.check == check)


def _version1_config(aug_type: AugmentationType, seed: int) -> AugmentationConfig:
    """Version 1 config drawn as the validator draws one, for a fixed type; scaling factors near 1 are redrawn."""
    rng = random.Random(seed)
    scope = weighted_choice(vcst.AUGMENTATION_SCOPE_WEIGHTS, rng)
    if aug_type in (AugmentationType.LAYER_REINIT, AugmentationType.WEIGHT_SCALING):
        scope = AugmentationScope.MULTI_LAYER
    low, high = vcst.AUGMENTATION_INTENSITY_RANGES[aug_type]
    intensity = rng.uniform(low, high)
    while aug_type == AugmentationType.WEIGHT_SCALING and abs(intensity - 1.0) < MIN_SCALING_DISTANCE:
        intensity = rng.uniform(low, high)
    return AugmentationConfig(aug_type=aug_type, scope=scope, seed=seed, intensity=intensity)


def version1_conditions() -> list[ToyCondition]:
    return [
        ToyCondition(
            name=f"v1:{aug_type.value}",
            configs=[_version1_config(aug_type, AUGMENTED_SEED_OFFSET + seed) for seed in range(VERSION1_SEEDS)],
        )
        for aug_type in AugmentationType
    ]


def _profile(rng: random.Random) -> DepthProfile:
    limit = vcst.AUGMENTATION_PROFILE_MAX_AMPLITUDE
    return DepthProfile(
        amplitudes=[rng.uniform(-limit, limit) for _ in range(vcst.AUGMENTATION_PROFILE_MODES)],
        phases=[rng.uniform(0.0, 2 * math.pi) for _ in range(vcst.AUGMENTATION_PROFILE_MODES)],
    )


def _single_op_config(op_type: AugmentationOpType, selector: ShuffleSelector | None, seed: int) -> AugmentationConfig:
    """One op over every layer group with a random depth profile and intensity in its draw range, then the wash."""
    rng = random.Random(seed)
    if selector is None:
        low, high = vcst.AUGMENTATION_OP_INTENSITY_RANGES[op_type]
    else:
        low, high = vcst.AUGMENTATION_SHUFFLE_INTENSITY_RANGES[selector]
    op = AugmentationOp(
        op_type=op_type,
        intensity=rng.uniform(low, high),
        profile=_profile(rng),
        selector=selector,
        rank=rng.randint(*vcst.AUGMENTATION_LOWRANK_RANK_RANGE) if op_type == AugmentationOpType.LOWRANK else None,
        depth_gain=rng.uniform(*vcst.AUGMENTATION_GAIN_DEPTH_RANGE) if op_type == AugmentationOpType.GAIN else None,
    )
    wash = AugmentationOp(op_type=AugmentationOpType.WASH, intensity=vcst.AUGMENTATION_WASH_INTENSITY)
    return AugmentationConfig(
        version=AUGMENTATION_VERSION_MIXED,
        seed=seed,
        ops=[op, wash],
        target_loss_ratio=vcst.AUGMENTATION_TARGET_LOSS_RATIO_RANGE[0],
        min_loss_increase=vcst.AUGMENTATION_MIN_LOSS_INCREASE,
    )


def _op_label(op_type: AugmentationOpType, selector: ShuffleSelector | None) -> str:
    return op_type.value if selector is None else f"{op_type.value}_{selector.value}"


def version2_conditions() -> list[ToyCondition]:
    seeds = [AUGMENTED_SEED_OFFSET + seed for seed in range(AUGMENTED_SEEDS)]
    conditions = [
        ToyCondition(
            name=f"v2:{_op_label(op_type, selector)}@{scale:g}",
            configs=[_single_op_config(op_type, selector, seed) for seed in seeds],
            damage_scale=scale,
        )
        for op_type, selector in SINGLE_OPS
        for scale in DAMAGE_SCALES
    ]
    conditions += [
        ToyCondition(name=f"v2:mix@{scale:g}", configs=[draw_mixed_config(seed) for seed in seeds],
                     damage_scale=scale)
        for scale in DAMAGE_SCALES
    ]
    return conditions


class SeedScores(BaseModel):
    """Scores of one toy seed unaugmented and under each condition that has a config for it, by condition index."""

    clean: ToyScores
    augmented: dict[int, ToyScores]


def _scores(model: torch.nn.Module, base: dict[str, torch.Tensor]) -> ToyScores:
    return ToyScores(
        checks=run_weight_checks(weight_matrices(model)),
        bit_equal=bit_equal_fraction(float_parameters(model), base),
    )


def score_seed(seed: int, conditions: list[ToyCondition]) -> SeedScores:
    """Build toy checkpoint `seed` once, score it, then score it under every condition from restored weights."""
    torch.set_num_threads(1)
    model = toy_checkpoint(seed)
    base = {name: tensor.clone() for name, tensor in float_parameters(model).items()}
    clean = _scores(model, base)
    augmented: dict[int, ToyScores] = {}
    for index, condition in enumerate(conditions):
        if seed >= len(condition.configs):
            continue
        with contextlib.redirect_stdout(io.StringIO()):
            augment_model(model, condition.configs[seed], condition.damage_scale)
        augmented[index] = _scores(model, base)
        with torch.no_grad():
            for name, param in float_parameters(model).items():
                param.copy_(base[name])
    return SeedScores(clean=clean, augmented=augmented)


def build_report(conditions: list[ToyCondition], workers: int | None = None) -> ToyReport:
    """Score every seed in parallel processes and tabulate each condition's AUC against the same seeds unaugmented."""
    start = time.monotonic()
    seeds = range(max(len(condition.configs) for condition in conditions))
    with ProcessPoolExecutor(workers or os.cpu_count() or 1, mp_context=multiprocessing.get_context("spawn")) as pool:
        per_seed = list(pool.map(score_seed, seeds, [conditions] * len(seeds)))
    aucs, bit_equality = [], []
    for index, condition in enumerate(conditions):
        clean = [scores.clean for scores in per_seed[: len(condition.configs)]]
        augmented = [scores.augmented[index] for scores in per_seed[: len(condition.configs)]]
        aucs += [
            CheckAuc(condition=condition.name, check=check,
                     auc=auc([s.checks[check] for s in augmented], [s.checks[check] for s in clean]))
            for check in WEIGHT_CHECKS
        ]
        bit_equality.append(ConditionBitEquality(condition=condition.name, max_fraction=max(s.bit_equal for s in augmented)))
    return ToyReport(aucs=aucs, bit_equality=bit_equality, seconds=time.monotonic() - start)


def format_table(report: ToyReport) -> str:
    """Markdown table: one row per condition, an AUC column per check, the largest |AUC - 0.5| and bit-equal fraction."""
    checks = list(WEIGHT_CHECKS)
    lines = [
        "| condition | " + " | ".join(checks) + " | max_deviation | bit_equal |",
        "| --- |" + " --- |" * (len(checks) + 2),
    ]
    for row in report.bit_equality:
        values = [report.auc_of(row.condition, check) for check in checks]
        aucs = " | ".join(f"{value:.2f}" for value in values)
        deviation = max(abs(value - 0.5) for value in values)
        lines.append(f"| {row.condition} | {aucs} | {deviation:.2f} | {row.max_fraction:.2f} |")
    return "\n".join(lines)


if __name__ == "__main__":
    toy_report = build_report(version1_conditions() + version2_conditions())
    print(format_table(toy_report))
    print(f"\n{toy_report.seconds:.1f} s")

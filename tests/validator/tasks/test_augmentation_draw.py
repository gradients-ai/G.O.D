"""Augmentation config draw: version 2 mixed configs, the version 1 single-op draw, and the gating around both."""

import random

import pytest

import validator.tasks.prep.augmentation as aug
import validator.tasks.prep.constants as vcst
from core.models.model_prep_models import AUGMENTATION_VERSION_MIXED
from core.models.model_prep_models import AUGMENTATION_VERSION_SINGLE
from core.models.model_prep_models import AugmentationConfig
from core.models.model_prep_models import AugmentationLayerGroup
from core.models.model_prep_models import AugmentationOpType
from core.models.model_prep_models import AugmentationScope
from core.models.model_prep_models import AugmentationType
from core.models.model_prep_models import ShuffleSelector
from core.models.task_models import TaskType


SEEDS = range(500)
CONFIGS = [aug.draw_mixed_config(seed) for seed in SEEDS]
TEXT_TASK_TYPES = [TaskType.INSTRUCTTEXTTASK, TaskType.DPOTASK, TaskType.GRPOTASK, TaskType.CHATTASK]


def _within(value: float, bounds: tuple[float, float]) -> bool:
    return bounds[0] <= value <= bounds[1]


def test_mixed_draw_is_deterministic_and_varies() -> None:
    assert aug.draw_mixed_config(42) == aug.draw_mixed_config(42)
    assert aug.draw_mixed_config(42) != aug.draw_mixed_config(43)


def test_mixed_config_structure() -> None:
    for config in CONFIGS:
        assert config.version == AUGMENTATION_VERSION_MIXED
        *damaging, wash = config.ops
        assert vcst.AUGMENTATION_OPS_PER_TASK_RANGE[0] <= len(damaging) <= vcst.AUGMENTATION_OPS_PER_TASK_RANGE[1]
        assert len({op.op_type for op in damaging}) == len(damaging)
        assert damaging[0].op_type == AugmentationOpType.NOISE
        assert all(op.op_type != AugmentationOpType.WASH for op in damaging)
        assert wash.op_type == AugmentationOpType.WASH
        assert wash.intensity == vcst.AUGMENTATION_WASH_INTENSITY
        assert wash.profile is None and wash.layer_groups == []
        assert config.min_loss_increase == vcst.AUGMENTATION_MIN_LOSS_INCREASE
        assert config.damage_scale is None
        assert _within(config.target_loss_ratio, vcst.AUGMENTATION_TARGET_LOSS_RATIO_RANGE)


def test_mixed_op_fields_within_ranges() -> None:
    groups = list(AugmentationLayerGroup)
    for config in CONFIGS:
        for op in config.ops[:-1]:
            if op.op_type == AugmentationOpType.SHUFFLE:
                assert op.selector is not None
                assert _within(op.intensity, vcst.AUGMENTATION_SHUFFLE_INTENSITY_RANGES[op.selector])
            else:
                assert op.selector is None
                assert _within(op.intensity, vcst.AUGMENTATION_OP_INTENSITY_RANGES[op.op_type])
            if op.op_type == AugmentationOpType.LOWRANK:
                assert op.rank is not None and _within(op.rank, vcst.AUGMENTATION_LOWRANK_RANK_RANGE)
            else:
                assert op.rank is None
            if op.op_type == AugmentationOpType.GAIN:
                assert op.depth_gain is not None and _within(op.depth_gain, vcst.AUGMENTATION_GAIN_DEPTH_RANGE)
            else:
                assert op.depth_gain is None
            if op.layer_groups:
                assert 0 < len(op.layer_groups) < len(groups)
                assert op.layer_groups == [group for group in groups if group in op.layer_groups]
            assert op.profile is not None
            assert len(op.profile.amplitudes) == len(op.profile.phases) == vcst.AUGMENTATION_PROFILE_MODES
            assert all(abs(a) <= vcst.AUGMENTATION_PROFILE_MAX_AMPLITUDE for a in op.profile.amplitudes)
            assert all(0.0 <= p < 6.2832 for p in op.profile.phases)


def test_every_op_type_selector_and_group_scope_appears() -> None:
    ops = [op for config in CONFIGS for op in config.ops[:-1]]
    assert {op.op_type for op in ops} == {AugmentationOpType.NOISE, *vcst.AUGMENTATION_OP_WEIGHTS}
    assert {op.selector for op in ops if op.op_type == AugmentationOpType.SHUFFLE} == set(ShuffleSelector)
    assert any(op.layer_groups == [] for op in ops)
    assert {group for op in ops for group in op.layer_groups} == set(AugmentationLayerGroup)


def test_mixed_config_round_trips() -> None:
    for config in CONFIGS[:50]:
        assert AugmentationConfig.model_validate(config.model_dump()) == config
        assert AugmentationConfig.model_validate(config.model_dump_json()) == config


@pytest.fixture
def coin_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(aug._SYSTEM_RANDOM, "random", lambda: 0.0)
    monkeypatch.setattr(aug, "draw_augmentation_seed", lambda: 1234)


@pytest.mark.parametrize("task_type", TEXT_TASK_TYPES)
def test_flag_off_returns_version_1(monkeypatch: pytest.MonkeyPatch, coin_passes: None, task_type: TaskType) -> None:
    monkeypatch.setattr(vcst, "AUGMENTATION_MIXED_ENABLED", False)
    config = aug.maybe_get_augmentation_config(task_type)
    assert config is not None and config.version == AUGMENTATION_VERSION_SINGLE and config.seed == 1234


@pytest.mark.parametrize("task_type", TEXT_TASK_TYPES)
def test_flag_on_returns_version_2_for_text(monkeypatch: pytest.MonkeyPatch, coin_passes: None, task_type: TaskType) -> None:
    monkeypatch.setattr(vcst, "AUGMENTATION_MIXED_ENABLED", True)
    assert aug.maybe_get_augmentation_config(task_type) == aug.draw_mixed_config(1234)


def test_flag_on_keeps_image_and_env_gating(monkeypatch: pytest.MonkeyPatch, coin_passes: None) -> None:
    monkeypatch.setattr(vcst, "AUGMENTATION_MIXED_ENABLED", True)
    assert aug.maybe_get_augmentation_config(TaskType.IMAGETASK) is None
    assert aug.maybe_get_augmentation_config(TaskType.ENVIRONMENTTASK) is None
    monkeypatch.setattr(vcst, "AUGMENTATION_ENABLED_IMAGE", True)
    monkeypatch.setattr(vcst, "AUGMENTATION_ENABLED_ENV", True)
    for task_type in (TaskType.IMAGETASK, TaskType.ENVIRONMENTTASK):
        config = aug.maybe_get_augmentation_config(task_type)
        assert config is not None and config.version == AUGMENTATION_VERSION_SINGLE


def test_mixed_augmentation_is_enabled_by_default() -> None:
    assert vcst.AUGMENTATION_MIXED_ENABLED is True


def test_coin_flip_can_skip(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(aug._SYSTEM_RANDOM, "random", lambda: 0.99)
    assert aug.maybe_get_augmentation_config(TaskType.INSTRUCTTEXTTASK) is None


@pytest.mark.parametrize(
    ("seed", "aug_type", "scope", "intensity"),
    [
        (0, AugmentationType.MAGNITUDE_PRUNING, AugmentationScope.ALL_LAYERS, 0.35514289520771125),
        (1, AugmentationType.GAUSSIAN_NOISE, AugmentationScope.ALL_LAYERS, 0.23149463950321805),
        (12345, AugmentationType.WEIGHT_SCALING, AugmentationScope.MULTI_LAYER, 1.3252065092537433),
        (2**32 - 1, AugmentationType.MAGNITUDE_PRUNING, AugmentationScope.LAYER_TYPE_GROUP, 0.4018416507586797),
    ],
)
def test_version_1_draw_is_pinned(
    monkeypatch: pytest.MonkeyPatch, seed: int, aug_type: AugmentationType, scope: AugmentationScope, intensity: float
) -> None:
    monkeypatch.setattr(vcst, "AUGMENTATION_MIXED_ENABLED", False)
    monkeypatch.setattr(aug._SYSTEM_RANDOM, "random", lambda: 0.0)
    monkeypatch.setattr(aug, "draw_augmentation_seed", lambda: seed)
    config = aug.maybe_get_augmentation_config(TaskType.INSTRUCTTEXTTASK)
    assert config == AugmentationConfig(aug_type=aug_type, scope=scope, seed=seed, intensity=intensity)


def test_augmentation_seed_is_wide_and_fresh() -> None:
    seeds = [aug.draw_augmentation_seed() for _ in range(64)]
    assert all(0 <= seed < 2**aug.AUGMENTATION_SEED_BITS for seed in seeds)
    assert any(seed >= 2**32 for seed in seeds)
    assert len(set(seeds)) == len(seeds)


def test_global_random_state_does_not_fix_the_seed() -> None:
    random.seed(0)
    first = aug.draw_augmentation_seed()
    random.seed(0)
    assert aug.draw_augmentation_seed() != first


def test_wide_seed_drives_both_versions(monkeypatch: pytest.MonkeyPatch) -> None:
    seed = 2**63 - 1
    assert aug.draw_mixed_config(seed) == aug.draw_mixed_config(seed)
    monkeypatch.setattr(vcst, "AUGMENTATION_MIXED_ENABLED", False)
    monkeypatch.setattr(aug._SYSTEM_RANDOM, "random", lambda: 0.0)
    monkeypatch.setattr(aug, "draw_augmentation_seed", lambda: seed)
    config = aug.maybe_get_augmentation_config(TaskType.INSTRUCTTEXTTASK)
    assert config is not None and config.seed == seed
    assert AugmentationConfig.model_validate(config.model_dump()).seed == seed


def test_weighted_choice_covers_all_members() -> None:
    rng = random.Random(0)
    seen = {aug.weighted_choice(vcst.AUGMENTATION_OP_WEIGHTS, rng) for _ in range(200)}
    assert seen == set(vcst.AUGMENTATION_OP_WEIGHTS)


@pytest.mark.parametrize(
    ("num_params", "expected"),
    [(None, False), (0, False), (34_999_999_999, False), (35_000_000_000, True), (70_000_000_000, True)],
)
def test_skip_augmentation_for_params(num_params: int | None, expected: bool) -> None:
    assert aug.skip_augmentation_for_params(num_params) is expected

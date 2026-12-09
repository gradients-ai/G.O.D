"""Tests for model prep data surviving serialization round-trips.

Augmentation configs and baseline stats cross the boundary between
model prep container output → DB → task objects. If the discriminated
union or enum serialization breaks, training gets wrong parameters.
"""

import json

import pytest
from pydantic import TypeAdapter
from pydantic import ValidationError

from core.constants.environments import EnvironmentName
from core.models.model_prep_models import AugmentationCalibration
from core.models.model_prep_models import AugmentationConfig
from core.models.model_prep_models import AugmentationLayerGroup
from core.models.model_prep_models import AugmentationOp
from core.models.model_prep_models import AugmentationOpType
from core.models.model_prep_models import AugmentationScope
from core.models.model_prep_models import AugmentationType
from core.models.model_prep_models import BaselineStats
from core.models.model_prep_models import DepthProfile
from core.models.model_prep_models import DpoBaselineStats
from core.models.model_prep_models import DpoDatasetStats
from core.models.model_prep_models import DpoTrainingDynamics
from core.models.model_prep_models import EnvBaselineStats
from core.models.model_prep_models import EnvStats
from core.models.model_prep_models import GrpoBaselineStats
from core.models.model_prep_models import GrpoDatasetStats
from core.models.model_prep_models import GrpoTrainingDynamics
from core.models.model_prep_models import InstructBaselineStats
from core.models.model_prep_models import InstructDatasetStats
from core.models.model_prep_models import InstructTrainingDynamics
from core.models.model_prep_models import LayerGroupWeightStats
from core.models.model_prep_models import SeqLengthDistribution
from core.models.model_prep_models import ShuffleSelector
from core.models.model_prep_models import WeightStats
from core.models.payload_models import ModelPrepResponse


def _seq_dist():
    return SeqLengthDistribution(mean=100.0, p50=95, p95=200, p99=250, max=300)


def _weight_stats():
    return WeightStats(by_group={"ffn_up": LayerGroupWeightStats(weight_rms=0.01, weight_norm=1.0, max_abs=0.05)})


def _base_training_kwargs():
    return dict(
        init_loss=2.5,
        activation_rms={"layer_0": 1.0},
        output_entropy=3.0,
    )


# --- 6a: AugmentationConfig round-trip ---


class TestAugmentationConfigRoundtrip:
    def test_all_enum_values_survive_json(self):
        for aug_type in AugmentationType:
            for scope in AugmentationScope:
                config = AugmentationConfig(aug_type=aug_type, scope=scope, seed=42, intensity=0.01)
                json_str = config.model_dump_json()
                restored = AugmentationConfig.model_validate_json(json_str)
                assert restored.aug_type == aug_type
                assert restored.scope == scope
                assert restored.seed == 42
                assert restored.intensity == 0.01


STORED_VERSION_1 = {"aug_type": "magnitude_pruning", "scope": "multi_layer", "seed": 123, "intensity": 0.3}


def _version_2(damage_scale: float | None = None) -> AugmentationConfig:
    profile = DepthProfile(amplitudes=[0.4, 0.2], phases=[0.1, 1.3])
    return AugmentationConfig(
        version=2,
        seed=5,
        ops=[
            AugmentationOp(
                op_type=AugmentationOpType.SHUFFLE,
                intensity=0.5,
                layer_groups=[AugmentationLayerGroup.FFN_UP, AugmentationLayerGroup.FFN_DOWN],
                profile=profile,
                selector=ShuffleSelector.SMALL_MAGNITUDE,
            ),
            AugmentationOp(op_type=AugmentationOpType.GAIN, intensity=0.1, depth_gain=0.2),
            AugmentationOp(op_type=AugmentationOpType.LOWRANK, intensity=0.05, rank=4),
            AugmentationOp(op_type=AugmentationOpType.WASH, intensity=0.01),
        ],
        target_loss_ratio=1.4,
        min_loss_increase=0.25,
        damage_scale=damage_scale,
    )


class TestStoredVersion1Rows:
    @pytest.mark.parametrize("stored", [STORED_VERSION_1, json.dumps(STORED_VERSION_1)], ids=["dict", "json_string"])
    def test_a_row_without_a_version_is_version_1(self, stored):
        config = AugmentationConfig.model_validate(stored)

        assert config.version == 1
        assert config.aug_type == AugmentationType.MAGNITUDE_PRUNING
        assert config.scope == AugmentationScope.MULTI_LAYER
        assert (config.seed, config.intensity) == (123, 0.3)
        assert config.ops == []


class TestVersion2Roundtrip:
    @pytest.mark.parametrize("damage_scale", [None, 0.37])
    def test_dump_and_json_roundtrips(self, damage_scale):
        config = _version_2(damage_scale)

        assert AugmentationConfig.model_validate(config.model_dump()) == config
        assert AugmentationConfig.model_validate_json(config.model_dump_json()) == config
        assert AugmentationConfig.model_validate(config.model_dump_json()) == config
        assert config.damage_scale == damage_scale


class TestAugmentationValidation:
    def test_version_1_needs_aug_type(self):
        with pytest.raises(ValidationError):
            AugmentationConfig.model_validate({"scope": "multi_layer", "seed": 1, "intensity": 0.3})

    def test_version_2_needs_ops(self):
        with pytest.raises(ValidationError):
            AugmentationConfig(version=2, seed=1, ops=[], target_loss_ratio=1.4, min_loss_increase=0.2)

    def test_a_shuffle_op_needs_a_selector(self):
        with pytest.raises(ValidationError):
            AugmentationOp(op_type=AugmentationOpType.SHUFFLE, intensity=0.5)

    def test_a_lowrank_op_needs_a_rank(self):
        with pytest.raises(ValidationError):
            AugmentationOp(op_type=AugmentationOpType.LOWRANK, intensity=0.5)

    def test_a_depth_profile_needs_matching_lengths(self):
        with pytest.raises(ValidationError):
            DepthProfile(amplitudes=[0.1, 0.2], phases=[0.0])

    def test_an_unknown_version_is_rejected(self):
        with pytest.raises(ValidationError):
            AugmentationConfig(version=3, seed=1, aug_type="gaussian_noise", scope="all_layers", intensity=0.1)


class TestTargetLoss:
    def test_the_ratio_target_when_it_is_larger(self):
        assert _version_2().target_loss(2.0) == pytest.approx(2.8)

    def test_base_plus_floor_when_the_floor_binds(self):
        assert _version_2().target_loss(0.1) == pytest.approx(0.35)


# --- 6b: InstructBaselineStats discriminated union ---


class TestInstructBaselineStatsRoundtrip:
    def test_roundtrip(self):
        stats = InstructBaselineStats(
            dataset=InstructDatasetStats(
                total_tokens=1000, seq_length_distribution=_seq_dist(),
                near_duplicate_rate=0.1, bits_per_byte=1.5, vocab_size=32000,
                prompt_tokens=500, completion_tokens=500,
                completion_length_distribution=_seq_dist(),
            ),
            weights=_weight_stats(),
            training=InstructTrainingDynamics(masked_completion_loss=1.8, **_base_training_kwargs()),
        )
        json_str = stats.model_dump_json()

        adapter = TypeAdapter(BaselineStats)
        restored = adapter.validate_json(json_str)
        assert isinstance(restored, InstructBaselineStats)
        assert restored.task_type == "instruct"
        assert restored.training.masked_completion_loss == 1.8


# --- 6c: EnvBaselineStats with EnvironmentName keys ---


class TestEnvBaselineStatsRoundtrip:
    def test_roundtrip_preserves_env_keys(self):
        stats = EnvBaselineStats(
            weights=_weight_stats(),
            env_stats={
                EnvironmentName.LIARS_DICE: EnvStats(num_episodes=50, mean_score=0.6),
                EnvironmentName.GIN_RUMMY: EnvStats(num_episodes=25, mean_score=0.3),
            },
        )
        json_str = stats.model_dump_json()

        adapter = TypeAdapter(BaselineStats)
        restored = adapter.validate_json(json_str)
        assert isinstance(restored, EnvBaselineStats)
        assert restored.task_type == "env"
        assert EnvironmentName.LIARS_DICE in restored.env_stats
        assert restored.env_stats[EnvironmentName.LIARS_DICE].mean_score == 0.6


# --- 6d: DpoBaselineStats and GrpoBaselineStats ---


class TestDpoGrpoRoundtrip:
    def test_dpo_roundtrip(self):
        stats = DpoBaselineStats(
            dataset=DpoDatasetStats(
                total_tokens=2000, seq_length_distribution=_seq_dist(),
                near_duplicate_rate=0.05, bits_per_byte=1.2, vocab_size=32000,
                prompt_tokens=500, chosen_tokens=700, rejected_tokens=800,
                chosen_length_distribution=_seq_dist(),
                rejected_length_distribution=_seq_dist(),
                chosen_rejected_length_ratio=0.875,
            ),
            weights=_weight_stats(),
            training=DpoTrainingDynamics(
                ref_log_prob_chosen=-1.0, ref_log_prob_rejected=-2.0,
                implicit_reward_gap=1.0, **_base_training_kwargs(),
            ),
        )
        json_str = stats.model_dump_json()
        adapter = TypeAdapter(BaselineStats)
        restored = adapter.validate_json(json_str)
        assert isinstance(restored, DpoBaselineStats)
        assert restored.task_type == "dpo"

    def test_grpo_roundtrip(self):
        stats = GrpoBaselineStats(
            dataset=GrpoDatasetStats(
                total_tokens=1500, seq_length_distribution=_seq_dist(),
                near_duplicate_rate=0.02, bits_per_byte=1.3, vocab_size=32000,
                prompt_tokens=1500, prompt_length_distribution=_seq_dist(),
            ),
            weights=_weight_stats(),
            training=GrpoTrainingDynamics(
                baseline_reward_scores={"reward_fn_0": 0.7},
                **_base_training_kwargs(),
            ),
        )
        json_str = stats.model_dump_json()
        adapter = TypeAdapter(BaselineStats)
        restored = adapter.validate_json(json_str)
        assert isinstance(restored, GrpoBaselineStats)
        assert restored.task_type == "grpo"


# --- 6e: ModelPrepResponse with both fields ---


class TestModelPrepResponseRoundtrip:
    def test_full_response(self):
        instruct_stats = InstructBaselineStats(
            dataset=InstructDatasetStats(
                total_tokens=1000, seq_length_distribution=_seq_dist(),
                near_duplicate_rate=0.1, bits_per_byte=1.5, vocab_size=32000,
                prompt_tokens=500, completion_tokens=500,
                completion_length_distribution=_seq_dist(),
            ),
            weights=_weight_stats(),
            training=InstructTrainingDynamics(masked_completion_loss=1.8, **_base_training_kwargs()),
        )
        response = ModelPrepResponse(
            augmented_model_id="gradients-io/augmented-abc123",
            baseline_stats=instruct_stats,
        )
        json_str = response.model_dump_json()
        restored = ModelPrepResponse.model_validate_json(json_str)
        assert restored.augmented_model_id == "gradients-io/augmented-abc123"
        assert isinstance(restored.baseline_stats, InstructBaselineStats)

    def test_with_and_without_calibration(self):
        calibration = AugmentationCalibration(
            damage_scale=0.4, base_loss=2.0, augmented_loss=2.9, target_loss=2.8, in_band=True, steps=6
        )
        for value in (calibration, None):
            restored = ModelPrepResponse.model_validate_json(ModelPrepResponse(augmentation_calibration=value).model_dump_json())
            assert restored.augmentation_calibration == value

    def test_none_fields(self):
        response = ModelPrepResponse()
        json_str = response.model_dump_json()
        restored = ModelPrepResponse.model_validate_json(json_str)
        assert restored.augmented_model_id is None
        assert restored.baseline_stats is None

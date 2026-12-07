"""Model-prep container arguments for an augmentation config."""

from core.models.model_prep_models import AugmentationConfig
from core.models.model_prep_models import AugmentationOp
from core.models.model_prep_models import AugmentationOpType
from core.models.model_prep_models import AugmentationScope
from core.models.model_prep_models import AugmentationType
from trainer.runtime import _augmentation_command


def test_version_1_config_is_sent_as_separate_flags():
    config = AugmentationConfig(
        aug_type=AugmentationType.MAGNITUDE_PRUNING, scope=AugmentationScope.MULTI_LAYER, seed=7, intensity=0.3
    )

    assert _augmentation_command(config) == [
        "--aug-type", "magnitude_pruning", "--scope", "multi_layer", "--seed", "7", "--intensity", "0.3",
    ]


def test_version_2_config_is_sent_as_json():
    config = AugmentationConfig(
        version=2,
        seed=7,
        ops=[AugmentationOp(op_type=AugmentationOpType.NOISE, intensity=0.05)],
        target_loss_ratio=1.5,
        min_loss_increase=0.3,
    )

    flag, payload = _augmentation_command(config)

    assert flag == "--augmentation-config"
    assert AugmentationConfig.model_validate_json(payload) == config

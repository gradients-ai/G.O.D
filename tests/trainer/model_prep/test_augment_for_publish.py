"""An augmented model that is already published is still augmented in memory before the baseline stats."""

import pytest

from core.models.model_prep_models import AugmentationConfig
from core.models.model_prep_models import AugmentationScope
from core.models.model_prep_models import AugmentationType


torch = pytest.importorskip("torch", reason="augmentation requires torch")

from trainer.model_prep.augmentation import augment_for_publish  # noqa: E402


CONFIG = AugmentationConfig(
    aug_type=AugmentationType.GAUSSIAN_NOISE, scope=AugmentationScope.ALL_LAYERS, seed=11, intensity=0.1
)


def _model():
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 4))


def _weights(model) -> list:
    return [p.detach().clone() for p in model.parameters()]


def test_already_published_model_is_augmented_but_not_uploaded():
    model, published = _model(), []
    before = _weights(model)

    augment_for_publish(model, CONFIG, already_published=True, publish=lambda: published.append(True))

    assert published == []
    assert any(not torch.equal(a, b) for a, b in zip(before, _weights(model)))


def test_retry_reproduces_the_published_weights():
    first, retry, published = _model(), _model(), []

    augment_for_publish(first, CONFIG, already_published=False, publish=lambda: published.append(True))
    augment_for_publish(retry, CONFIG, already_published=True, publish=lambda: published.append(True))

    assert published == [True]
    assert all(torch.equal(a, b) for a, b in zip(_weights(first), _weights(retry)))

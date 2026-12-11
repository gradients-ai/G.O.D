"""Version 1 augmentation configs reproduce fixed reference weights bit for bit."""

import hashlib

import pytest

from core.models.model_prep_models import AugmentationConfig
from core.models.model_prep_models import AugmentationScope
from core.models.model_prep_models import AugmentationType


torch = pytest.importorskip("torch", reason="augmentation requires torch")

from trainer.model_prep.augmentation import augment_model  # noqa: E402


INTENSITIES = {
    AugmentationType.GAUSSIAN_NOISE: 0.1,
    AugmentationType.WEIGHT_SCALING: 1.5,
    AugmentationType.MAGNITUDE_PRUNING: 0.3,
    AugmentationType.LAYER_REINIT: 0.2,
}

GOLDEN_SHA256 = {
    ("gaussian_noise", "single_layer"): "fc9c6018e218c6e89ecfc67eca6bd6ac1c3961e90f6494d1aa52b4057c4c5801",
    ("gaussian_noise", "layer_type_group"): "ea644c7a4a04d4288ad480e18b3f8a1bc6d3638d414c1150f7d094fc191cbf9b",
    ("gaussian_noise", "multi_layer"): "0fd39eecce1a1ffa385cacb5c299330004d654051ff107845027a69e57769706",
    ("gaussian_noise", "all_layers"): "2c8a524d449046abc2cf9dad206fa69e0fcdf84ab0650785caef5ad1f8b226c5",
    ("weight_scaling", "single_layer"): "39a93188b6ae4533b91ca34573abbc0c5deb376318d18092c6136ea1f09aead6",
    ("weight_scaling", "layer_type_group"): "2c714028f1c2936b2d47cdea809390699e47a11df91867d56a170aaab8558f13",
    ("weight_scaling", "multi_layer"): "891a4ad46235eb3a24ee3f0498872bf9da03db606594ee1ccda8465fd10cde65",
    ("weight_scaling", "all_layers"): "8b178d532d9710c46e8d61654f756c3f1ea938ef9d230811d63b128fc718ee4f",
    ("magnitude_pruning", "single_layer"): "53d47387905f8a8933f204127a05bb888433917a814ae5288d83f3bf427390f3",
    ("magnitude_pruning", "layer_type_group"): "e5c4f3736c904f3659bb359f30d6c65816f158edc1fcf7c6680dd028b05bd9d3",
    ("magnitude_pruning", "multi_layer"): "bb1906fe7397e098e70cb8445ed19740c181d6923fd1ebd820412f8e219bbca2",
    ("magnitude_pruning", "all_layers"): "cdf4841e6268ffea325ca2b3992f08a5f3fe02cc764022b8ec8e29195acb4c9e",
    ("layer_reinit", "single_layer"): "f27bcf902e4fca98171f1b02e74386504e5f6d32a6e4fd12eeec5e7532dcb5fa",
    ("layer_reinit", "layer_type_group"): "6674fef21d677eb2ea6e907c9b518169bac1fc291f6db22c50202bd71f1d1c0b",
    ("layer_reinit", "multi_layer"): "711ac8a036bbb41f13ef0b5a53c3d29a375b4a4d1064cef2569a63fa60cb8f32",
    ("layer_reinit", "all_layers"): "de424df7dfeec9f9f1a0253cbbc742a5175435985fafa57373581cd3f203f48b",
}


class _Block(torch.nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.self_attn = torch.nn.Module()
        self.self_attn.q_proj = torch.nn.Linear(hidden, hidden, bias=False)
        self.mlp = torch.nn.Module()
        self.mlp.down_proj = torch.nn.Linear(2 * hidden, hidden, bias=False)
        self.input_layernorm = torch.nn.LayerNorm(hidden)


class _Inner(torch.nn.Module):
    def __init__(self, hidden: int, n_layers: int, vocab: int):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(vocab, hidden)
        self.layers = torch.nn.ModuleList(_Block(hidden) for _ in range(n_layers))


class _ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = _Inner(hidden=8, n_layers=3, vocab=16)


def _toy_model() -> torch.nn.Module:
    torch.manual_seed(0)
    return _ToyModel()


def _weights_sha256(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, param in model.named_parameters():
        digest.update(name.encode())
        digest.update(param.detach().contiguous().numpy().tobytes())
    return digest.hexdigest()


@pytest.mark.parametrize("scope", list(AugmentationScope))
@pytest.mark.parametrize("aug_type", list(AugmentationType))
def test_version_1_weights_match_reference(aug_type: AugmentationType, scope: AugmentationScope):
    model = _toy_model()
    config = AugmentationConfig(aug_type=aug_type, scope=scope, seed=1234, intensity=INTENSITIES[aug_type])

    augment_model(model, config)

    assert _weights_sha256(model) == GOLDEN_SHA256[(aug_type.value, scope.value)]

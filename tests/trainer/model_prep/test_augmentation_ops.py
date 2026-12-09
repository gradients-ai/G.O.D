"""Version 2 augmentation ops: determinism, monotone damage in the scale, exact shuffle invariants and targeting."""

import math

import pytest

from core.models.model_prep_models import AUGMENTATION_VERSION_MIXED
from core.models.model_prep_models import AugmentationConfig
from core.models.model_prep_models import AugmentationLayerGroup
from core.models.model_prep_models import AugmentationOp
from core.models.model_prep_models import AugmentationOpType
from core.models.model_prep_models import AugmentationScope
from core.models.model_prep_models import AugmentationType
from core.models.model_prep_models import DepthProfile
from core.models.model_prep_models import ShuffleSelector


torch = pytest.importorskip("torch", reason="augmentation requires torch")
np = pytest.importorskip("numpy")

from trainer.model_prep import augmentation_v1  # noqa: E402
from trainer.model_prep.augmentation import GAIN_RAMP  # noqa: E402
from trainer.model_prep.augmentation import MAX_DEPTH_GAIN_SCALE  # noqa: E402
from trainer.model_prep.augmentation import add_noise  # noqa: E402
from trainer.model_prep.augmentation import apply_gain  # noqa: E402
from trainer.model_prep.augmentation import apply_op  # noqa: E402
from trainer.model_prep.augmentation import augment_model  # noqa: E402
from trainer.model_prep.augmentation import block_positions  # noqa: E402
from trainer.model_prep.augmentation import exchange_norms  # noqa: E402
from trainer.model_prep.augmentation import magnitude_threshold  # noqa: E402
from trainer.model_prep.augmentation import op_rng  # noqa: E402
from trainer.model_prep.augmentation import profile_value  # noqa: E402
from trainer.model_prep.augmentation import shuffle_entries  # noqa: E402
from trainer.model_prep.augmentation import shuffle_rows  # noqa: E402
from trainer.model_prep.augmentation import targeted_parameter_names  # noqa: E402
from trainer.model_prep.augmentation import uniform_keys  # noqa: E402


HIDDEN = 16
N_LAYERS = 4
VOCAB = 32
PROJECTIONS = {
    "self_attn": {"q_proj": (HIDDEN, HIDDEN), "k_proj": (HIDDEN, HIDDEN), "v_proj": (HIDDEN, HIDDEN), "o_proj": (HIDDEN, HIDDEN)},
    "mlp": {"gate_proj": (2 * HIDDEN, HIDDEN), "up_proj": (2 * HIDDEN, HIDDEN), "down_proj": (HIDDEN, 2 * HIDDEN)},
}
PROFILE = DepthProfile(amplitudes=[0.5, 0.2], phases=[0.3, 1.1])
SCALES = [0.5, 1.0, 2.0, 4.0, 16.0, 100.0]
SATURATED_SCALES = [100.0, 1000.0]

DAMAGING_OPS = {
    "noise": AugmentationOp(op_type=AugmentationOpType.NOISE, intensity=0.05, profile=PROFILE),
    "shuffle_small": AugmentationOp(
        op_type=AugmentationOpType.SHUFFLE, intensity=0.1, selector=ShuffleSelector.SMALL_MAGNITUDE, profile=PROFILE
    ),
    "shuffle_random": AugmentationOp(op_type=AugmentationOpType.SHUFFLE, intensity=0.05, selector=ShuffleSelector.RANDOM),
    "shuffle_rows": AugmentationOp(op_type=AugmentationOpType.SHUFFLE, intensity=0.03, selector=ShuffleSelector.ROWS),
    "gain": AugmentationOp(op_type=AugmentationOpType.GAIN, intensity=0.05, depth_gain=0.1, profile=PROFILE),
    "lowrank": AugmentationOp(op_type=AugmentationOpType.LOWRANK, intensity=0.05, rank=2, profile=PROFILE),
}
WASH = AugmentationOp(op_type=AugmentationOpType.WASH, intensity=0.01)


def _config(ops: list[AugmentationOp], seed: int = 7) -> AugmentationConfig:
    return AugmentationConfig(
        version=AUGMENTATION_VERSION_MIXED, seed=seed, ops=ops, target_loss_ratio=1.2, min_loss_increase=0.1
    )


def _reference_tensors() -> dict[str, "torch.Tensor"]:
    generator = torch.Generator().manual_seed(0)
    tensors = {"model.embed_tokens.weight": torch.randn(VOCAB, HIDDEN, generator=generator)}
    for i in range(N_LAYERS):
        for module, projections in PROJECTIONS.items():
            for proj, shape in projections.items():
                tensors[f"model.layers.{i}.{module}.{proj}.weight"] = torch.randn(*shape, generator=generator) * 0.05
        tensors[f"model.layers.{i}.input_layernorm.weight"] = 1 + 0.1 * torch.randn(HIDDEN, generator=generator)
        tensors[f"model.layers.{i}.input_layernorm.bias"] = 0.1 * torch.randn(HIDDEN, generator=generator)
    tensors["model.norm.weight"] = torch.ones(HIDDEN)
    tensors["lm_head.weight"] = torch.randn(VOCAB, HIDDEN, generator=generator)
    return tensors


def _toy_model(reverse: bool = False) -> "torch.nn.Module":
    """Module tree holding the reference tensors; reverse registers every level in the opposite order."""
    root = torch.nn.Module()
    items = list(_reference_tensors().items())
    for name, tensor in reversed(items) if reverse else items:
        *path, leaf = name.split(".")
        module = root
        for part in path:
            if not hasattr(module, part):
                module.add_module(part, torch.nn.Module())
            module = getattr(module, part)
        module.register_parameter(leaf, torch.nn.Parameter(tensor.clone()))
    return root


def _params(model) -> dict[str, "torch.Tensor"]:
    return {name: param.detach().clone() for name, param in model.named_parameters()}


def _changed(before: dict, after: dict) -> set[str]:
    return {name for name in before if not torch.equal(before[name], after[name])}


def _relative_change(before: dict, after: dict, names: set[str]) -> float:
    diff = sum((after[n] - before[n]).pow(2).sum().item() for n in names)
    base = sum(before[n].pow(2).sum().item() for n in names)
    return math.sqrt(diff / base)


def _augmented(config: AugmentationConfig, damage_scale: float | None = None, reverse: bool = False) -> dict:
    model = _toy_model(reverse)
    augment_model(model, config, damage_scale)
    return _params(model)


def test_same_config_is_deterministic_and_seed_changes_result():
    config = _config(list(DAMAGING_OPS.values()) + [WASH])
    first, second = _augmented(config), _augmented(config)
    other = _augmented(_config(config.ops, seed=8))

    assert all(torch.equal(first[n], second[n]) for n in first)
    assert all(not torch.equal(first[n], other[n]) for n in first)


def test_result_does_not_depend_on_parameter_order():
    config = _config(list(DAMAGING_OPS.values()) + [WASH])
    forward, backward = _augmented(config), _augmented(config, reverse=True)

    assert set(forward) == set(backward)
    assert all(torch.equal(forward[n], backward[n]) for n in forward)


def test_reapplying_to_restored_weights_reproduces_the_result():
    config = _config(list(DAMAGING_OPS.values()) + [WASH])
    model = _toy_model()
    original = _params(model)
    results = []
    for scale in (2.0, 0.5, 2.0):
        with torch.no_grad():
            for name, param in model.named_parameters():
                param.copy_(original[name])
        augment_model(model, config, scale)
        results.append(_params(model))

    assert all(torch.equal(results[0][n], results[2][n]) for n in original)
    assert not all(torch.equal(results[0][n], results[1][n]) for n in original)


def test_damage_scale_defaults_to_config_then_one():
    op = DAMAGING_OPS["noise"]
    calibrated = _config([op]).model_copy(update={"damage_scale": 3.0})

    assert all(torch.equal(a, b) for a, b in zip(_augmented(calibrated).values(), _augmented(_config([op]), 3.0).values()))
    assert all(torch.equal(a, b) for a, b in zip(_augmented(_config([op])).values(), _augmented(_config([op]), 1.0).values()))


@pytest.mark.parametrize("op_name", list(DAMAGING_OPS))
def test_relative_change_is_monotone_in_damage_scale(op_name: str):
    config = _config([DAMAGING_OPS[op_name]])
    names = set(targeted_parameter_names(_toy_model(), config))
    before = _params(_toy_model())
    changes = [_relative_change(before, _augmented(config, scale), names) for scale in SCALES]

    assert changes[0] > 0
    assert all(a <= b for a, b in zip(changes, changes[1:])), changes


@pytest.mark.parametrize("selector", list(ShuffleSelector))
def test_shuffle_keeps_magnitudes_and_signs(selector: ShuffleSelector):
    op = AugmentationOp(op_type=AugmentationOpType.SHUFFLE, intensity=0.2, selector=selector)
    before = _params(_toy_model())
    after = _augmented(_config([op]), 1.0)

    changed = _changed(before, after)
    assert changed
    for name in changed:
        assert torch.equal(torch.sort(before[name].abs().flatten()).values, torch.sort(after[name].abs().flatten()).values)
        assert torch.equal(torch.sign(before[name]), torch.sign(after[name]))
        assert not (after[name] == 0).any()


def test_wash_changes_every_float_parameter_independently_of_scale():
    config = _config([WASH])
    before = _params(_toy_model())
    low, high = _augmented(config, 0.5), _augmented(config, 4.0)

    assert _changed(before, low) == set(before)
    assert all(torch.equal(low[n], high[n]) for n in low)



@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_wash_changes_every_low_precision_parameter(dtype):
    """A wash far below the dtype's spacing still changes every tensor, norm weights included."""
    config = _config([AugmentationOp(op_type=AugmentationOpType.WASH, intensity=1e-3)])
    model = _toy_model().to(dtype)
    before = _params(model)
    augment_model(model, config)
    after = _params(model)

    assert _changed(before, after) == set(before)
    assert not any((after[n] == before[n]).any() for n in before)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_mix_leaves_no_low_precision_entry_equal_to_the_base(dtype):
    model = _toy_model().to(dtype)
    before = _params(model)
    augment_model(model, _config(list(DAMAGING_OPS.values()) + [AugmentationOp(op_type=AugmentationOpType.WASH, intensity=1e-3)]))
    after = _params(model)

    assert not any((after[n] == before[n]).any() for n in before)

def _gaussian(rows: int = 256, cols: int = 192) -> "torch.Tensor":
    return torch.randn(rows, cols, generator=torch.Generator().manual_seed(3))


def test_noise_relative_change_matches_strength():
    w = _gaussian()
    out = add_noise(w, 0.1, op_rng(1, 0, "w"))

    assert (out - w).norm().item() / w.norm().item() == pytest.approx(0.1, rel=0.03)


def test_gain_exchanges_row_norms_then_column_norms():
    w = _gaussian() * torch.linspace(0.5, 2.0, _gaussian().shape[0])[:, None]
    keys = torch.linspace(0.0, 0.99, w.shape[0])

    rows = exchange_norms(w, 0.5, keys, 0)

    selected = keys < 0.5
    angle = ((0.5 - keys) / GAIN_RAMP).clamp(0.0, 1.0) * (math.pi / 2)
    deviations = w.norm(dim=1).log() - w.norm(dim=1).log().median()
    expected = w.norm(dim=1).log().median() + torch.cos(angle) * deviations + torch.sin(angle) * torch.roll(deviations, 1)
    assert torch.equal(rows[~selected], w[~selected])
    assert not torch.equal(rows[selected], w[selected])
    assert torch.allclose(rows.norm(dim=1).log(), expected, atol=1e-5)
    assert torch.allclose(rows / rows.norm(dim=1, keepdim=True), w / w.norm(dim=1, keepdim=True), atol=1e-6)

    out = apply_gain(w, 0.5, op_rng(1, 0, "w"))

    assert out.norm().item() == pytest.approx(w.norm().item(), rel=1e-5)
    assert torch.equal(apply_gain(w, 0.0, op_rng(1, 0, "w")), w)


def test_gain_changes_continuously_with_the_fraction():
    w = _gaussian()
    keys = uniform_keys(op_rng(2, 0, "w"), w.shape[0], w.device)
    steps = [exchange_norms(w, fraction, keys, 0) for fraction in torch.linspace(0.0, 0.25, 101).tolist()]

    jumps = [(b - a).norm().item() / w.norm().item() for a, b in zip(steps, steps[1:])]
    assert max(jumps) < 0.02


def test_gain_keeps_the_norm_of_outlier_slices():
    w = _gaussian()
    w[:, 5] *= 0.05
    w[7] *= 20.0
    keys = torch.zeros(w.shape[1])

    columns = exchange_norms(w, 1.0, keys, 1)
    rows = exchange_norms(w, 1.0, torch.zeros(w.shape[0]), 0)

    assert torch.equal(columns[:, 5], w[:, 5])
    assert torch.equal(rows[7], w[7])
    assert not torch.equal(columns, w) and not torch.equal(rows, w)
    assert torch.allclose(columns.norm(dim=0).sort().values, w.norm(dim=0).sort().values, rtol=1e-5)


def test_noise_op_relative_change_matches_closed_form_after_norm_rescale():
    w, strength = _gaussian(), 0.3
    op = AugmentationOp(op_type=AugmentationOpType.NOISE, intensity=strength)
    out = apply_op(w, op, 1.0, 1.0, lambda stream: op_rng(1, 0, "w", stream))
    expected = math.sqrt(2 - 2 / math.sqrt(1 + strength**2))

    assert (out - w).norm().item() / w.norm().item() == pytest.approx(expected, rel=0.03)


NORM_KEEPING_OPS = {
    **{name: op for name, op in DAMAGING_OPS.items() if name != "gain"},
    "gain_flat": AugmentationOp(op_type=AugmentationOpType.GAIN, intensity=0.05, depth_gain=0.1),
    "gain_no_offset": AugmentationOp(op_type=AugmentationOpType.GAIN, intensity=0.05, depth_gain=0.0, profile=PROFILE),
}


@pytest.mark.parametrize("op_name", list(NORM_KEEPING_OPS))
@pytest.mark.parametrize("scale", [0.5, 4.0])
def test_ops_keep_each_tensor_frobenius_norm(op_name: str, scale: float):
    before = _params(_toy_model())
    after = _augmented(_config([NORM_KEEPING_OPS[op_name]]), scale)

    changed = _changed(before, after)
    assert changed
    for name in changed:
        assert after[name].norm().item() == pytest.approx(before[name].norm().item(), rel=1e-5)


@pytest.mark.parametrize("scale", [0.5, 4.0])
def test_gain_norm_changes_only_by_the_depth_offset(scale: float):
    op = DAMAGING_OPS["gain"]
    model = _toy_model()
    before = _params(model)
    positions = block_positions(list(before))
    after = _augmented(_config([op]), scale)

    for name in targeted_parameter_names(model, _config([op])):
        offset = op.depth_gain * min(scale, MAX_DEPTH_GAIN_SCALE) * (profile_value(op.profile, positions[name]) - 1)
        assert after[name].norm().item() / before[name].norm().item() == pytest.approx(math.exp(offset), rel=1e-5)


@pytest.mark.parametrize("op_name", [name for name in DAMAGING_OPS if name != "noise"])
def test_capped_ops_saturate(op_name: str):
    config = _config([DAMAGING_OPS[op_name]])
    first, second = (_augmented(config, scale) for scale in SATURATED_SCALES)

    assert all(torch.equal(first[n], second[n]) for n in first)


def test_targeted_names_are_exactly_the_changed_parameters():
    model = _toy_model()
    for ops in (list(DAMAGING_OPS.values()), list(DAMAGING_OPS.values()) + [WASH]):
        config = _config(ops)
        before = _params(model)

        assert set(targeted_parameter_names(model, config)) == _changed(before, _augmented(config))


def test_damaging_ops_skip_embeddings_norms_and_head():
    names = targeted_parameter_names(_toy_model(), _config(list(DAMAGING_OPS.values())))

    assert len(names) == N_LAYERS * 7
    assert all(".layers." in n and n.endswith("_proj.weight") for n in names)


def test_layer_groups_restrict_damaging_ops():
    op = DAMAGING_OPS["noise"].model_copy(update={"layer_groups": [AugmentationLayerGroup.FFN_DOWN]})
    before = _params(_toy_model())

    assert _changed(before, _augmented(_config([op]))) == {f"model.layers.{i}.mlp.down_proj.weight" for i in range(N_LAYERS)}


def test_block_positions_and_profile():
    positions = block_positions(["model.layers.0.a.weight", "model.layers.3.a.weight", "lm_head.weight"])

    assert positions == {"model.layers.0.a.weight": 0.0, "model.layers.3.a.weight": 1.0, "lm_head.weight": 0.5}
    assert block_positions(["a.weight", "b.weight"]) == {"a.weight": 0.5, "b.weight": 0.5}
    assert profile_value(None, 0.2) == 1.0
    assert profile_value(DepthProfile(amplitudes=[5.0], phases=[0.0]), 0.0) == 2.0
    assert profile_value(DepthProfile(amplitudes=[5.0], phases=[0.0]), 1.0) == 0.3


def test_magnitude_threshold_from_a_subsample():
    magnitudes = torch.rand(10_000, generator=torch.Generator().manual_seed(0))

    exact = magnitude_threshold(magnitudes, 0.3, op_rng(1, 0, "w"), sample_limit=20_000)
    sampled = magnitude_threshold(magnitudes, 0.3, op_rng(1, 0, "w"), sample_limit=2_000)

    assert exact == torch.sort(magnitudes).values[3_000].item()
    assert sampled == pytest.approx(0.3, abs=0.05)


@pytest.mark.parametrize("selector", [ShuffleSelector.SMALL_MAGNITUDE, ShuffleSelector.RANDOM])
def test_chunked_shuffle_permutes_within_chunks(selector: ShuffleSelector):
    w, chunk = _gaussian(64, 50), 700

    out = shuffle_entries(w, selector, 0.4, lambda stream: op_rng(1, 0, "w", stream), chunk=chunk, sample_limit=500)

    flat_in, flat_out = w.flatten(), out.flatten()
    assert not torch.equal(flat_in, flat_out)
    for start in range(0, flat_in.numel(), chunk):
        piece_in, piece_out = flat_in[start:start + chunk], flat_out[start:start + chunk]
        assert torch.equal(torch.sort(piece_in.abs()).values, torch.sort(piece_out.abs()).values)
    assert torch.equal(torch.sign(flat_in), torch.sign(flat_out))


def test_chunked_row_shuffle_matches_unchunked():
    w = _gaussian(64, 50)

    def streams(stream):
        return op_rng(1, 0, "w", stream)

    chunked = shuffle_rows(w, 0.25, streams, chunk=120)
    whole = shuffle_rows(w, 0.25, streams, chunk=1 << 22)
    changed_rows = (chunked != w).any(dim=1)

    assert torch.equal(chunked, whole)
    assert 0 < changed_rows.sum().item() <= 0.4 * w.shape[0]
    assert torch.equal(torch.sort(chunked.abs(), dim=1).values, torch.sort(w.abs(), dim=1).values)


def test_version_1_config_runs_the_version_1_code():
    config = AugmentationConfig(
        aug_type=AugmentationType.GAUSSIAN_NOISE, scope=AugmentationScope.MULTI_LAYER, seed=5, intensity=0.1
    )
    dispatched, direct = _toy_model(), _toy_model()

    augment_model(dispatched, config)
    augmentation_v1.augment_model(direct, config)

    assert all(torch.equal(a, b) for a, b in zip(_params(dispatched).values(), _params(direct).values()))
    assert _changed(_params(_toy_model()), _params(direct))

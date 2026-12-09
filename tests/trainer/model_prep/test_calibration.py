"""Damage calibration lands the augmented init loss in its target band, and the weights match a single augmentation at the
returned scale."""

import importlib.util
import math
import sys
import types
from types import SimpleNamespace

import pytest

from core.models.model_prep_models import AugmentationConfig
from core.models.model_prep_models import AugmentationOp
from core.models.model_prep_models import AugmentationOpType
from core.models.task_models import TaskType


torch = pytest.importorskip("torch", reason="calibration requires torch")
pytest.importorskip("transformers", reason="calibration imports the model-prep stats")
# The stats module imports datasketch for its near-duplicate rate, which calibration does not use.
if importlib.util.find_spec("datasketch") is None:
    sys.modules["datasketch"] = types.SimpleNamespace(MinHash=None, MinHashLSH=None)

from trainer.model_prep import calibration  # noqa: E402
from trainer.model_prep.augmentation import augment_model  # noqa: E402
from trainer.model_prep.calibration import CALIBRATION_MAX_SCALE  # noqa: E402
from trainer.model_prep.calibration import CALIBRATION_MAX_TRIALS  # noqa: E402
from trainer.model_prep.calibration import CALIBRATION_MIN_SCALE  # noqa: E402
from trainer.model_prep.calibration import CALIBRATION_TOLERANCE  # noqa: E402
from trainer.model_prep.calibration import calibrate_damage  # noqa: E402
from trainer.model_prep.calibration import calibration_texts  # noqa: E402
from trainer.model_prep.calibration import measure_init_loss  # noqa: E402
from validator.tasks.prep.augmentation import draw_mixed_config  # noqa: E402


VOCAB, HIDDEN, LAYERS = 32, 16, 4
BASE_LOSS = 2.0
LOGIT_CHANGE_WEIGHT = 10.0
CONFIG_SEED = 7
TOKENS = torch.arange(24).remainder(VOCAB).reshape(2, 12)


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = torch.nn.Module()
        self.self_attn.q_proj = torch.nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.self_attn.o_proj = torch.nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.mlp = torch.nn.Module()
        self.mlp.up_proj = torch.nn.Linear(HIDDEN, 2 * HIDDEN, bias=False)
        self.mlp.down_proj = torch.nn.Linear(2 * HIDDEN, HIDDEN, bias=False)

    def forward(self, h):
        h = h + self.self_attn.o_proj(torch.tanh(self.self_attn.q_proj(h)))
        return h + self.mlp.down_proj(torch.relu(self.mlp.up_proj(h)))


class _ToyLM(torch.nn.Module):
    """Decoder-shaped toy with Hugging Face parameter names and a causal-LM loss."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.model = torch.nn.Module()
        self.model.embed_tokens = torch.nn.Embedding(VOCAB, HIDDEN)
        self.model.layers = torch.nn.ModuleList(_Block() for _ in range(LAYERS))
        self.model.norm = torch.nn.Module()
        self.model.norm.weight = torch.nn.Parameter(torch.ones(HIDDEN))
        self.lm_head = torch.nn.Linear(HIDDEN, VOCAB, bias=False)

    def logits(self, input_ids):
        h = self.model.embed_tokens(input_ids)
        for block in self.model.layers:
            h = block(h)
        return self.lm_head(h * self.model.norm.weight)

    def forward(self, input_ids, attention_mask, labels):
        logits = self.logits(input_ids)
        loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, VOCAB), labels[:, 1:].reshape(-1))
        return SimpleNamespace(loss=loss, logits=logits)


def _measure(model):
    """BASE_LOSS plus a multiple of the mean squared change of the toy's logits: BASE_LOSS when undamaged, growing with the
    damage until the norm-preserving ops saturate well above the targets used here."""
    with torch.no_grad():
        reference = _ToyLM().logits(TOKENS)
    return lambda: BASE_LOSS + LOGIT_CHANGE_WEIGHT * torch.mean((model.logits(TOKENS) - reference) ** 2).item()


def _config(target_loss_ratio=1.2, min_loss_increase=0.0, wash=True, **overrides) -> AugmentationConfig:
    """A mix as the validator draws it (a noise op first, a wash op last), with the given loss target."""
    drawn = draw_mixed_config(CONFIG_SEED)
    ops = drawn.ops if wash else [op for op in drawn.ops if op.op_type != AugmentationOpType.WASH]
    return drawn.model_copy(
        update={"ops": ops, "target_loss_ratio": target_loss_ratio, "min_loss_increase": min_loss_increase, **overrides}
    )


def _weights(model) -> dict:
    return {name: param.detach().clone() for name, param in model.named_parameters()}


def _augmented_once(config, scale) -> dict:
    model = _ToyLM()
    augment_model(model, config, damage_scale=scale)
    return _weights(model)


def _assert_bitwise_equal(left: dict, right: dict) -> None:
    assert left.keys() == right.keys()
    for name in left:
        assert torch.equal(left[name], right[name]), name


@pytest.mark.parametrize(
    "target_loss_ratio, min_loss_increase",
    [(1.02, 0.0), (1.2, 0.0), (1.6, 0.0), (1.01, 0.3)],
    ids=["small", "medium", "large", "floor-binds"],
)
def test_lands_in_band_with_the_weights_of_one_augmentation(target_loss_ratio, min_loss_increase):
    config = _config(target_loss_ratio, min_loss_increase)
    model = _ToyLM()

    result = calibrate_damage(model, config, _measure(model))

    target = max(BASE_LOSS * target_loss_ratio, BASE_LOSS + min_loss_increase)
    assert result.in_band
    assert result.base_loss == BASE_LOSS
    assert result.target_loss == pytest.approx(target)
    assert abs(result.augmented_loss - target) <= CALIBRATION_TOLERANCE * (target - BASE_LOSS)
    assert result.augmented_loss == pytest.approx(_measure(model)())
    assert 1 <= result.steps <= CALIBRATION_MAX_TRIALS
    assert CALIBRATION_MIN_SCALE <= result.damage_scale <= CALIBRATION_MAX_SCALE
    _assert_bitwise_equal(_weights(model), _augmented_once(config, result.damage_scale))


def test_untargeted_parameters_never_change():
    config = _config(wash=False)
    model = _ToyLM()
    before = _weights(model)

    calibrate_damage(model, config, _measure(model))

    after = _weights(model)
    untouched = ["model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"]
    for name in untouched:
        assert torch.equal(before[name], after[name])
    assert not torch.equal(before["model.layers.0.mlp.up_proj.weight"], after["model.layers.0.mlp.up_proj.weight"])


def test_non_finite_loss_counts_as_too_much_damage():
    first_trial = _ToyLM()
    augment_model(first_trial, _config(), damage_scale=1.0)
    first_increase = _measure(first_trial)() - BASE_LOSS
    config = _config((BASE_LOSS + 0.5 * first_increase) / BASE_LOSS)
    model = _ToyLM()
    measure = _measure(model)
    overflow_at = BASE_LOSS + 0.75 * first_increase
    calls = []

    def measure_with_overflow():
        loss = measure()
        calls.append(loss)
        return math.nan if loss > overflow_at else loss

    result = calibrate_damage(model, config, measure_with_overflow)

    assert result.in_band
    assert any(loss > overflow_at for loss in calls)
    _assert_bitwise_equal(_weights(model), _augmented_once(config, result.damage_scale))


def test_unreachable_target_applies_the_closest_trial_at_the_bound():
    weak_noise = [AugmentationOp(op_type=AugmentationOpType.NOISE, intensity=1e-3)]
    config = _config(1000.0).model_copy(update={"ops": weak_noise})
    model = _ToyLM()

    result = calibrate_damage(model, config, _measure(model))

    assert not result.in_band
    assert result.damage_scale == CALIBRATION_MAX_SCALE
    assert result.steps <= CALIBRATION_MAX_TRIALS
    _assert_bitwise_equal(_weights(model), _augmented_once(config, CALIBRATION_MAX_SCALE))


def test_target_below_the_smallest_damage_stops_at_the_lower_bound():
    config = _config(1.0, 1e-9)
    model = _ToyLM()

    result = calibrate_damage(model, config, _measure(model))

    assert not result.in_band
    assert result.damage_scale == CALIBRATION_MIN_SCALE
    _assert_bitwise_equal(_weights(model), _augmented_once(config, CALIBRATION_MIN_SCALE))


def test_preset_damage_scale_skips_the_search():
    config = _config(damage_scale=0.7)
    model = _ToyLM()

    def no_measure():
        raise AssertionError("a preset damage scale needs no loss measurement")

    assert calibrate_damage(model, config, no_measure) is None
    _assert_bitwise_equal(_weights(model), _augmented_once(config, 0.7))


class _CharTokenizer:
    def __call__(self, text, truncation, max_length, return_tensors):
        ids = torch.tensor([[ord(c) % VOCAB for c in text][:max_length]])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


def test_init_loss_is_deterministic_and_skips_single_token_texts():
    model = _ToyLM()
    texts = ["hello world", "a", "the quick brown fox"]

    first = measure_init_loss(model, _CharTokenizer(), texts, max_length=8)

    assert first == measure_init_loss(model, _CharTokenizer(), texts, max_length=8)
    assert first == pytest.approx(measure_init_loss(model, _CharTokenizer(), [texts[0], texts[2]], max_length=8))
    assert not model.training


RECORDS = [{"instruct": f"question {i}", "output": f"answer {i}"} for i in range(50)]


def test_calibration_texts_are_a_seeded_sample():
    first = calibration_texts(RECORDS, TaskType.INSTRUCTTEXTTASK, seed=3, n=5)

    assert first == calibration_texts(RECORDS, TaskType.INSTRUCTTEXTTASK, seed=3, n=5)
    assert first != calibration_texts(RECORDS, TaskType.INSTRUCTTEXTTASK, seed=4, n=5)
    assert len(first) == 5 and all(text.startswith("question ") and " answer " in text for text in first)
    assert len(calibration_texts(RECORDS[:3], TaskType.INSTRUCTTEXTTASK, seed=3, n=5)) == 3


@pytest.mark.parametrize(
    "task_type, record, text",
    [
        (TaskType.DPOTASK, {"prompt": "p", "chosen": "c", "rejected": "r"}, "p c"),
        (TaskType.GRPOTASK, {"prompt": "p"}, "p"),
        (TaskType.CHATTASK, {"conversations": [{"from": "human", "value": "u"}, {"from": "gpt", "value": "a"}]}, "u a"),
    ],
)
def test_calibration_texts_follow_the_task_type(task_type, record, text):
    assert calibration_texts([record], task_type, seed=0, n=1) == [text]


def test_overshooting_upper_trial_bisects_the_bracket():
    base, target = 2.0, 3.0
    lower, upper = (0.5, 2.1), (1.0, 9.0)

    assert calibration._next_scale(lower, upper, base, target, bisect=False) == pytest.approx(math.sqrt(0.5))
    fitted = calibration._next_scale(lower, (1.0, 3.5), base, target, bisect=False)
    assert fitted != pytest.approx(math.sqrt(0.5))


def test_trial_scales_stay_within_the_bounds(monkeypatch):
    scales = []
    real_augment = calibration.augment_model

    def recording_augment(model, config, damage_scale=None):
        scales.append(damage_scale)
        real_augment(model, config, damage_scale=damage_scale)

    monkeypatch.setattr(calibration, "augment_model", recording_augment)
    model = _ToyLM()

    calibrate_damage(model, _config(1.6), _measure(model))

    assert scales[0] == 1.0
    assert all(CALIBRATION_MIN_SCALE <= scale <= CALIBRATION_MAX_SCALE for scale in scales)

"""
Damage calibration for version 2 augmentation configs.

The ops' random directions are the same at every damage scale, so the augmented init loss grows with the
scale. The search finds the scale whose init loss on a small fixed sample of the task's training data lands
near the config's target, restoring the targeted weights from CPU copies between trials.
"""

import math
import random
from collections.abc import Callable

import torch

from core.models.model_prep_models import AugmentationCalibration
from core.models.model_prep_models import AugmentationConfig
from core.models.task_models import TaskType
from trainer.model_prep.augmentation import augment_model
from trainer.model_prep.augmentation import targeted_parameter_names
from trainer.model_prep.stats import SimpleTextDataset
from trainer.model_prep.stats import _extract_dpo_texts
from trainer.model_prep.stats import _extract_grpo_texts
from trainer.model_prep.stats import _get_model_device
from trainer.model_prep.stats import text_extractor_for


# Search bounds on the damage scale and trial budget (to confirm on GPU).
CALIBRATION_MIN_SCALE = 0.05
CALIBRATION_MAX_SCALE = 16.0
CALIBRATION_MAX_TRIALS = 8
# A trial lands when |loss - target| <= tolerance * (target - base loss) (to confirm on GPU).
CALIBRATION_TOLERANCE = 0.15
# Fixed sample the init loss is measured on (to confirm on GPU).
CALIBRATION_SAMPLE_SIZE = 32
CALIBRATION_MAX_LENGTH = 512
# Bounds on the interpolation point inside the bracket, so each step shrinks it.
INTERPOLATION_MIN = 0.1
INTERPOLATION_MAX = 0.9
# Consecutive trials on the same side of the target after which the next trial bisects the bracket.
BISECT_AFTER_SAME_SIDE = 2
# An upper trial whose loss increase is this many times the target's is past a steep rise: the power fit through
# it says little about the target, so the next trial bisects the bracket.
OVERSHOOT_FACTOR = 4.0


def calibration_texts(data_records: list[dict], task_type: TaskType, seed: int, n: int) -> list[str]:
    """A seeded sample of n training texts, extracted as the baseline stats extract them for the task type."""
    sample = random.Random(seed).sample(data_records, min(n, len(data_records)))
    if task_type == TaskType.DPOTASK:
        return [prompt + " " + chosen for prompt, chosen, _ in _extract_dpo_texts(sample)]
    if task_type == TaskType.GRPOTASK:
        return _extract_grpo_texts(sample)
    extractor = text_extractor_for(task_type, data_records)
    return [prompt + " " + completion for prompt, completion in extractor(sample)]


def measure_init_loss(model, tokenizer, texts: list[str], max_length: int) -> float:
    """Mean causal-LM loss over the texts, one at a time, in eval mode. Texts shorter than two tokens are skipped."""
    encodings = [enc for enc in SimpleTextDataset(texts, tokenizer, max_length=max_length) if enc["input_ids"].numel() > 1]
    if not encodings:
        raise ValueError("no calibration text has at least two tokens")
    device = _get_model_device(model)
    model.eval()
    total = 0.0
    with torch.no_grad():
        for enc in encodings:
            input_ids = enc["input_ids"].unsqueeze(0).to(device)
            attention_mask = enc["attention_mask"].unsqueeze(0).to(device)
            total += model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids).loss.float().item()
    return total / len(encodings)


def _restore(model, originals: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in originals:
                param.data.copy_(originals[name])


def _next_scale(
    lower: tuple[float, float] | None,
    upper: tuple[float, float] | None,
    base_loss: float,
    target: float,
    bisect: bool,
) -> float:
    """Next trial scale from the (scale, loss) trials bracketing the target.

    Doubles or halves until the target is bracketed. Inside the bracket the loss increase over the base is
    fitted as a power of the scale through both ends (a straight line in log-log), kept inside the bracket;
    the geometric midpoint is used when bisect is set, the upper end overshoots the target increase OVERSHOOT_FACTOR
    times or more, or the fit is undefined (a non-finite or non-positive end).
    """
    if upper is None:
        return min(lower[0] * 2.0, CALIBRATION_MAX_SCALE)
    if lower is None:
        return max(upper[0] / 2.0, CALIBRATION_MIN_SCALE)
    (low_scale, low_loss), (high_scale, high_loss) = lower, upper
    fraction = 0.5
    low_increase, high_increase = low_loss - base_loss, high_loss - base_loss
    overshoot = high_increase > OVERSHOOT_FACTOR * (target - base_loss)
    if not bisect and not overshoot and math.isfinite(high_loss) and 0.0 < low_increase < high_increase:
        fraction = math.log((target - base_loss) / low_increase) / math.log(high_increase / low_increase)
        fraction = min(max(fraction, INTERPOLATION_MIN), INTERPOLATION_MAX)
    return math.exp(math.log(low_scale) + fraction * (math.log(high_scale) - math.log(low_scale)))


def calibrate_damage(
    model, config: AugmentationConfig, measure_loss: Callable[[], float]
) -> AugmentationCalibration | None:
    """Augment the model in place with a version 2 config at the damage scale that meets its loss target.

    A config that already carries a damage scale is applied at that scale without a search, and None is returned.
    Otherwise the model ends augmented at the in-band scale, or, when no trial lands in band, at the finite trial
    closest to the target.
    """
    if config.damage_scale is not None:
        augment_model(model, config)
        return None

    base_loss = measure_loss()
    if not math.isfinite(base_loss):
        raise ValueError(f"base init loss is not finite: {base_loss}")
    target = config.target_loss(base_loss)
    band = CALIBRATION_TOLERANCE * (target - base_loss)
    print(f"[calibration] base loss {base_loss:.4f}, target {target:.4f} (band +/-{band:.4f})", flush=True)

    targeted = set(targeted_parameter_names(model, config))
    originals = {
        name: param.detach().to("cpu", copy=True) for name, param in model.named_parameters() if name in targeted
    }
    trials: list[tuple[float, float]] = []
    lower: tuple[float, float] | None = None
    upper: tuple[float, float] | None = None
    scale = 1.0
    previous_too_little: bool | None = None
    same_side = 0
    while True:
        if trials:
            _restore(model, originals)
        augment_model(model, config, damage_scale=scale)
        loss = measure_loss()
        trials.append((scale, loss))
        print(f"[calibration] trial {len(trials)}: damage_scale={scale:.4f} loss={loss:.4f}", flush=True)
        if math.isfinite(loss) and abs(loss - target) <= band:
            break
        too_little = math.isfinite(loss) and loss < target
        same_side = same_side + 1 if too_little == previous_too_little else 1
        previous_too_little = too_little
        if too_little:
            lower = (scale, loss)
            if scale >= CALIBRATION_MAX_SCALE:
                break
        else:
            upper = (scale, loss)
            if scale <= CALIBRATION_MIN_SCALE:
                break
        if len(trials) >= CALIBRATION_MAX_TRIALS:
            break
        scale = _next_scale(lower, upper, base_loss, target, bisect=same_side >= BISECT_AFTER_SAME_SIDE)

    finite = [index for index, (_, trial_loss) in enumerate(trials) if math.isfinite(trial_loss)]
    if not finite:
        raise ValueError("every calibration trial gave a non-finite loss")
    best = min(finite, key=lambda index: abs(trials[index][1] - target))
    best_scale, best_loss = trials[best]
    if best != len(trials) - 1:
        _restore(model, originals)
        augment_model(model, config, damage_scale=best_scale)
    del originals

    calibration = AugmentationCalibration(
        damage_scale=best_scale,
        base_loss=base_loss,
        augmented_loss=best_loss,
        target_loss=target,
        in_band=abs(best_loss - target) <= band,
        steps=len(trials),
    )
    print(f"[calibration] {calibration.model_dump_json()}", flush=True)
    return calibration

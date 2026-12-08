"""GRPO absolute scoring: from graded samples to the result, and the eval-set fingerprint. No torch or vLLM.

A sample's score is the weighted mean of the task's reward functions' rewards, each reward first clipped to [0, 1]:
sum over functions of (weight / sum of weights) x clip(raw reward). The scalar (eval_loss) is the mean sample score,
higher is better, as every GRPO score is. The per-prompt vector is 1 - each prompt's mean sample score, lower is better,
as the paired comparison reads every vector. Sample scores are therefore always in [0, 1], the scale the crown rule's
absolute-point thresholds assume, and the vector is always emitted.

Why rescale rather than refuse. The weights and the reward functions belong to the task, not to the submission, so
nothing about them may become a miner's failed evaluation, and an evaluation error would never resolve: the function
returns the same values on every retry.

- Weights are divided by their sum. That is an order-preserving rescale by one constant per task, identical for every
  repo on the task, so no comparison changes; it only puts the score on the [0, 1] scale. Weights that cannot be
  normalised (non-finite, any negative, or a sum <= 0) are refused by the self-test before any model is loaded.
- Raw rewards are clipped to [0, 1] before weighting, and the clipped share is reported (grpo.clipped_reward_rate).
  Clipping is deterministic and model-independent, so every repo on the task is treated identically. It is a lossy
  map: a function whose rewards mostly fall outside [0, 1] (the synthetic templates' -abs(target - metric) and
  sign x metric rewards) loses its signal, and its tasks need bounded rewards before they are scored this way.

A sample the loop rule stopped (GrpoSample.looped) or still unfinished at the generation time limit
(GrpoSample.unfinished) scores 0: it is not graded, and every one of its rewards is taken as 0 (zero_unscored_rewards),
so it counts as 0 in eval_loss, in the vector and in both reward breakdowns. It keeps its place, so the vector always has
one entry per prompt in row order.

final_raw_rewards are the means of the unclipped raw rewards (a diagnostic); final_weighted_rewards are the means of
normalised weight x clipped reward, so they sum to eval_loss. The results keys format each function's weight as the
task gives it, as the within-batch evaluator writes them.
"""

import json
import math
from collections.abc import Iterator

from pydantic import BaseModel

import validator.evaluation.constants as vcst
from core.models.grpo_eval_models import GrpoEvalReport
from core.models.grpo_eval_models import GrpoGenerationSettings
from core.models.reward_models import RewardFunction
from validator.evaluation.fingerprint import eval_set_fingerprint
from validator.evaluation.grpo_generation import GrpoEvalRow
from validator.evaluation.grpo_generation import reward_function_hash


class GrpoScore(BaseModel):
    eval_loss: float
    per_example_losses: list[float]
    final_raw_rewards: dict[str, float]
    final_weighted_rewards: dict[str, float]
    # Raw rewards outside [0, 1], clipped before weighting, out of every (sample, function) reward.
    clipped_rewards: int
    clipped_reward_rate: float


class GrpoEvalSuccess(BaseModel):
    """A repo's entry in the results file."""

    is_finetune: bool
    eval_loss: float
    per_example_losses: list[float]
    eval_set_fingerprint: str
    final_raw_rewards: dict[str, float]
    final_weighted_rewards: dict[str, float]
    weights: dict[str, float]
    grpo: GrpoEvalReport


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def normalised_weights(weights: list[float]) -> list[float]:
    """The task's weights divided by their sum. ValueError when they cannot be: none, non-finite, negative, or a sum <= 0."""
    if not weights:
        raise ValueError("the task has no reward weights")
    if any(not math.isfinite(weight) for weight in weights):
        raise ValueError(f"reward weights must be finite, got {weights}")
    if any(weight < 0 for weight in weights):
        raise ValueError(f"reward weights must not be negative, got {weights}")
    total = sum(weights)
    if total <= 0:
        raise ValueError(f"reward weights must sum to more than 0, got {weights}")
    return [weight / total for weight in weights]


def clip_reward(reward: float) -> float:
    return min(1.0, max(0.0, reward))


def aggregate(raw_rewards: list[list[list[float]]], names: list[str], weights: list[float]) -> GrpoScore:
    """raw_rewards[row][sample][function] to the score. Every row must have at least one sample.

    weights are the task's weights as given; they are normalised here (ValueError when they cannot be).
    """
    if not raw_rewards or any(not samples for samples in raw_rewards):
        raise ValueError("every prompt needs at least one graded sample")
    if any(len(rewards) != len(weights) for samples in raw_rewards for rewards in samples):
        raise ValueError("every sample needs one reward per reward function")
    applied = normalised_weights(weights)

    sample_scores = [
        [sum(w * clip_reward(r) for w, r in zip(applied, rewards)) for rewards in samples] for samples in raw_rewards
    ]
    all_scores = [score for row in sample_scores for score in row]
    all_rewards = [reward for samples in raw_rewards for rewards in samples for reward in rewards]
    clipped = sum(1 for reward in all_rewards if reward != clip_reward(reward))

    final_raw_rewards = {}
    final_weighted_rewards = {}
    for index, (name, weight) in enumerate(zip(names, applied)):
        function_rewards = [rewards[index] for samples in raw_rewards for rewards in samples]
        final_raw_rewards[name] = _mean(function_rewards)
        final_weighted_rewards[name] = _mean([weight * clip_reward(reward) for reward in function_rewards])

    return GrpoScore(
        eval_loss=_mean(all_scores),
        per_example_losses=[1.0 - _mean(row) for row in sample_scores],
        final_raw_rewards=final_raw_rewards,
        final_weighted_rewards=final_weighted_rewards,
        clipped_rewards=clipped,
        clipped_reward_rate=clipped / len(all_rewards),
    )


def zero_unscored_rewards(raw_rewards: list[list[list[float]]], unscored: list[list[bool]]) -> list[list[list[float]]]:
    """raw_rewards[row][sample][function] with every reward of an unscored sample (looped or unfinished) replaced by 0."""
    if len(raw_rewards) != len(unscored) or any(len(samples) != len(flags) for samples, flags in zip(raw_rewards, unscored)):
        raise ValueError("the unscored flags must have one entry per graded sample")
    return [
        [[0.0] * len(rewards) if is_unscored else rewards for rewards, is_unscored in zip(samples, row_unscored)]
        for samples, row_unscored in zip(raw_rewards, unscored)
    ]


def canonical_settings_json(settings: GrpoGenerationSettings) -> str:
    return json.dumps(settings.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))


def grpo_eval_set_fingerprint(
    reward_functions: list[RewardFunction],
    settings: GrpoGenerationSettings,
    system_prompt: str | None,
    chat_template_sha256: str,
    rows: list[GrpoEvalRow],
) -> str:
    """The identity of a GRPO evaluation: two results pair only when this matches.

    Parts, in order: each reward function's source hash and weight, in task order; the canonical generation settings
    (with the thinking flag, the seed rule and the loop rule); the system prompt; the original model's chat template hash
    or "none"; then per row the prompt and the raw extra-data string. Image, vLLM version and GPU are not parts.
    """

    def parts() -> Iterator[bytes]:
        for reward_function in reward_functions:
            yield f"reward_function={reward_function_hash(reward_function)}".encode()
            yield f"weight={float(reward_function.reward_weight)!r}".encode()
        yield f"generation={canonical_settings_json(settings)}".encode()
        yield f"system_prompt={system_prompt or ''}".encode("utf-8")
        yield f"chat_template={chat_template_sha256}".encode()
        for row in rows:
            yield row.prompt.encode("utf-8")
            yield (row.extra_raw or "").encode("utf-8")

    return eval_set_fingerprint(parts())


def build_report(
    n_prompts: int,
    settings: GrpoGenerationSettings,
    capped: list[bool],
    looped: list[bool],
    texts: list[str],
    clipped_reward_rate: float,
    unfinished: list[bool] | None = None,
) -> GrpoEvalReport:
    """capped, looped, unfinished and texts (the raw completions) are flat over every sample."""
    n_samples = len(capped)
    return GrpoEvalReport(
        n_prompts=n_prompts,
        samples_per_prompt=settings.samples_per_prompt,
        capped_rate=sum(capped) / n_samples if n_samples else 0.0,
        loop_rate=sum(looped) / n_samples if n_samples else 0.0,
        unfinished_rate=sum(unfinished or []) / n_samples if n_samples else 0.0,
        capped_while_thinking_rate=(
            sum(1 for c, text in zip(capped, texts) if c and vcst.GRPO_REASONING_CLOSE_TAG not in text) / n_samples
            if n_samples
            else 0.0
        ),
        clipped_reward_rate=clipped_reward_rate,
        generation=settings,
    )

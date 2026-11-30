"""GRPO absolute scoring: from graded samples to the result, and the eval-set fingerprint. No torch or vLLM.

A sample's score is the sum over the task's reward functions of weight x raw reward. The scalar (eval_loss) is the mean
sample score, higher is better, as every GRPO score is. The per-prompt vector is 1 - each prompt's mean sample score,
lower is better, as the paired comparison reads every vector. It is emitted only when the weights sum to 1 and every
sample score is in [0, 1], the range the paired comparison's thresholds assume.
"""

import json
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
    per_example_losses: list[float] | None
    vector_withheld_reason: str | None
    final_raw_rewards: dict[str, float]
    final_weighted_rewards: dict[str, float]


class GrpoEvalSuccess(BaseModel):
    """A repo's entry in the results file."""

    is_finetune: bool
    eval_loss: float
    per_example_losses: list[float] | None
    eval_set_fingerprint: str
    final_raw_rewards: dict[str, float]
    final_weighted_rewards: dict[str, float]
    weights: dict[str, float]
    grpo: GrpoEvalReport


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def vector_withheld_reason(weights: list[float], sample_scores: list[list[float]]) -> str | None:
    """Why the per-prompt vector cannot be emitted, or None when it can."""
    weight_sum = sum(weights)
    if abs(weight_sum - 1.0) > vcst.GRPO_EVAL_WEIGHT_SUM_TOLERANCE:
        return f"reward weights sum to {weight_sum:.6g}, not 1"
    tolerance = vcst.GRPO_EVAL_SCORE_RANGE_TOLERANCE
    outside = [score for row in sample_scores for score in row if score < -tolerance or score > 1.0 + tolerance]
    if outside:
        return f"{len(outside)} sample scores outside [0, 1] (first {outside[0]:.6g})"
    return None


def aggregate(raw_rewards: list[list[list[float]]], names: list[str], weights: list[float]) -> GrpoScore:
    """raw_rewards[row][sample][function] to the score. Every row must have at least one sample."""
    if not raw_rewards or any(not samples for samples in raw_rewards):
        raise ValueError("every prompt needs at least one graded sample")
    if any(len(rewards) != len(weights) for samples in raw_rewards for rewards in samples):
        raise ValueError("every sample needs one reward per reward function")

    sample_scores = [[sum(w * r for w, r in zip(weights, rewards)) for rewards in samples] for samples in raw_rewards]
    all_scores = [score for row in sample_scores for score in row]
    reason = vector_withheld_reason(weights, sample_scores)
    per_example_losses = None if reason is not None else [1.0 - _mean(row) for row in sample_scores]

    final_raw_rewards = {}
    final_weighted_rewards = {}
    for index, (name, weight) in enumerate(zip(names, weights)):
        function_rewards = [rewards[index] for samples in raw_rewards for rewards in samples]
        final_raw_rewards[name] = _mean(function_rewards)
        final_weighted_rewards[name] = _mean([weight * reward for reward in function_rewards])

    return GrpoScore(
        eval_loss=_mean(all_scores),
        per_example_losses=per_example_losses,
        vector_withheld_reason=reason,
        final_raw_rewards=final_raw_rewards,
        final_weighted_rewards=final_weighted_rewards,
    )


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
    (with the thinking flag and the seed rule); the system prompt; the original model's chat template hash or "none";
    then per row the prompt and the raw extra-data string. Image, vLLM version and GPU are not parts.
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
    n_prompts: int, settings: GrpoGenerationSettings, capped: list[bool], answers: list[str], withheld: str | None
) -> GrpoEvalReport:
    """capped and answers are flat over every sample."""
    n_samples = len(capped)
    return GrpoEvalReport(
        n_prompts=n_prompts,
        samples_per_prompt=settings.samples_per_prompt,
        capped_rate=sum(capped) / n_samples if n_samples else 0.0,
        empty_answer_rate=sum(1 for answer in answers if not answer.strip()) / n_samples if n_samples else 0.0,
        generation=settings,
        vector_withheld_reason=withheld,
    )

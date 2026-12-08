"""The report block of a GRPO absolute-scoring result. Pydantic only, so the GRPO evaluator image can import it."""

from pydantic import BaseModel
from pydantic import Field


class GrpoLoopRule(BaseModel):
    """A sample is stopped, and scores 0, as soon as the same ngram_tokens-token sequence has appeared `repeats` times in
    its output (occurrences may overlap). Applied to the generated token ids as they are produced."""

    ngram_tokens: int = Field(..., ge=1)
    repeats: int = Field(..., ge=2)


class GrpoTokenBudget(BaseModel):
    """The new tokens a model may spend on the test set. The rows are split into `groups` groups by row index modulo
    `groups`; within a group the samples are taken in request order (row, then sample) and may spend tokens_per_sample
    times the group's sample count between them. The first sample whose running total passes that, and every sample after
    it in the group, is over budget and scores 0. Counted in tokens, so which samples are over budget depends on the
    samples alone, never on the GPU, the batch or the wall clock."""

    tokens_per_sample: int = Field(..., ge=1)
    groups: int = Field(..., ge=1)


class GrpoGenerationSettings(BaseModel):
    """How every sample was generated. Its canonical JSON is part of the eval-set fingerprint."""

    samples_per_prompt: int = Field(..., ge=1)
    temperature: float
    top_p: float
    top_k: int
    max_new_tokens: int = Field(..., ge=1)
    enable_thinking: bool
    skip_special_tokens: bool
    seed_rule: str
    # None: no sample is stopped for looping; generation_settings sets the rule (GRPO_EVAL_LOOP_*).
    loop_stop: GrpoLoopRule | None = None
    # None: no sample is over budget; generation_settings sets the budget (GRPO_EVAL_TOKEN_BUDGET_*).
    token_budget: GrpoTokenBudget | None = None


class GrpoEvalReport(BaseModel):
    """What a GRPO absolute-scoring evaluation measured besides the score and the per-prompt vector."""

    n_prompts: int = Field(..., ge=0)
    samples_per_prompt: int = Field(..., ge=1)
    capped_rate: float = Field(..., ge=0, le=1, description="Share of samples that stopped at the token cap")
    loop_rate: float = Field(
        default=0.0,
        ge=0,
        le=1,
        description="Share of samples stopped by the loop rule (generation.loop_stop), each scored 0",
    )
    over_budget_rate: float = Field(
        default=0.0,
        ge=0,
        le=1,
        description="Share of samples past the token budget (generation.token_budget), each scored 0",
    )
    capped_while_thinking_rate: float = Field(
        default=0.0,
        ge=0,
        le=1,
        description="Share of samples that hit the token cap still reasoning: no reasoning close tag in the completion",
    )
    clipped_reward_rate: float = Field(
        default=0.0,
        ge=0,
        le=1,
        description="Share of raw rewards (one per sample and reward function) outside [0, 1], clipped before weighting",
    )
    generation: GrpoGenerationSettings

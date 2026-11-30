"""The report block of a GRPO absolute-scoring result. Pydantic only, so the GRPO evaluator image can import it."""

from pydantic import BaseModel
from pydantic import Field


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


class GrpoEvalReport(BaseModel):
    """What a GRPO absolute-scoring evaluation measured besides the score and the per-prompt vector."""

    n_prompts: int = Field(..., ge=0)
    samples_per_prompt: int = Field(..., ge=1)
    capped_rate: float = Field(..., ge=0, le=1, description="Share of samples that stopped at the token cap")
    empty_answer_rate: float = Field(
        ..., ge=0, le=1, description="Share of samples whose text after the reasoning block is empty"
    )
    generation: GrpoGenerationSettings
    vector_withheld_reason: str | None = Field(
        default=None,
        description="Why per_example_losses is absent: weights not summing to 1, or a sample score outside [0, 1]",
    )

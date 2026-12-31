"""The report block of a GRPO absolute-scoring result. Pydantic only, so the GRPO evaluator image can import it."""

from pydantic import BaseModel
from pydantic import Field
from pydantic import SerializerFunctionWrapHandler
from pydantic import model_serializer


class GrpoLoopRule(BaseModel):
    """A sample is stopped, and scores 0, as soon as the same ngram_tokens-token sequence has appeared `repeats` times in
    its output (occurrences may overlap). Applied to the generated token ids as they are produced."""

    ngram_tokens: int = Field(..., ge=1)
    repeats: int = Field(..., ge=2)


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


class GrpoIfevalReport(BaseModel):
    """The Affine task's IFEval part (GrpoDatasetType.ifeval_weight set): each part's own score, what IFEval added to the
    score, the rule's parameters and the IFEval samples' rates. The part scores are in [0, 1], higher is better;
    eval_loss is affine_score + ifeval_adjustment = affine_score + ifeval_weight x ifeval_prompt_strict."""

    affine_score: float = Field(..., description="Mean sample score on the task's own prompts")
    ifeval_prompt_strict: float = Field(..., description="Prompt-level strict accuracy, the IFEval part's score")
    ifeval_prompt_loose: float
    ifeval_instruction_strict: float
    ifeval_instruction_loose: float
    ifeval_adjustment: float = Field(..., description="What IFEval added to the score")
    ifeval_weight: float
    n_prompts: int = Field(..., ge=0, description="IFEval prompts, each generated samples_per_prompt times")
    capped_rate: float = Field(default=0.0, ge=0, le=1)
    loop_rate: float = Field(default=0.0, ge=0, le=1)
    unfinished_rate: float = Field(default=0.0, ge=0, le=1)
    data_sha256: str
    grader_version: str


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
    unfinished_rate: float = Field(
        default=0.0,
        ge=0,
        le=1,
        description="Share of samples not finished when the generation time limit was reached, each scored 0",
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
    # Set only on an Affine task; the other fields then describe the task's own prompts alone.
    ifeval: GrpoIfevalReport | None = None

    @model_serializer(mode="wrap")
    def _omit_absent_ifeval(self, handler: SerializerFunctionWrapHandler):
        # Without IFEval the report serialises exactly as it did before the field existed. No return annotation, so the
        # serialisation schema stays the model's own.
        data = handler(self)
        if self.ifeval is None:
            data.pop("ifeval", None)
        return data

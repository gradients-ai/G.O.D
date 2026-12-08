"""What GRPO absolute scoring generates from, and what generation returns. No torch or vLLM.

Covers the test rows, the prompt as the model sees it, the per-request seed, the split of a completion into reasoning
and answer, the contract between the evaluator and its generation subprocess (evaluators/single_grpo_absolute.py), and
the split of the requests between data-parallel engines, one per GPU (evaluators/grpo_engine_shard.py).
The tokenizer is duck-typed: anything with chat_template, apply_chat_template and encode, as a transformers tokenizer has.
"""

import hashlib
import json
from enum import Enum
from pathlib import Path
from typing import Any
from typing import Protocol

from pydantic import BaseModel
from pydantic import Field

import validator.evaluation.constants as vcst
from core.models.dataset_models import GrpoDatasetType
from core.models.grpo_eval_models import GrpoGenerationSettings
from core.models.grpo_eval_models import GrpoLoopRule
from core.models.grpo_eval_models import GrpoTokenBudget
from core.models.reward_models import RewardFunction
from validator.tasks.datasets.constants import STANDARD_GRPO_EXTRA_COLUMN
from validator.tasks.datasets.constants import STANDARD_GRPO_PROMPT_COLUMN


class ChatTokenizer(Protocol):
    chat_template: Any

    def apply_chat_template(self, conversation: list[dict], **kwargs) -> str: ...

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]: ...


class GrpoEvalRow(BaseModel):
    """One test row. extra is the extra column's cell as read; extra_raw its string form, which the fingerprint hashes."""

    prompt: str
    extra: Any = None
    extra_raw: str | None = None


class RenderedPrompt(BaseModel):
    text: str
    token_ids: list[int]
    # The rendered prompt ends inside an open reasoning block (a template that appends <think> to the generation prompt).
    # Reported only: it does not change what is graded (answer_text).
    opens_reasoning: bool


class GrpoGenerationRequest(BaseModel):
    row_index: int
    sample_index: int
    prompt_token_ids: list[int]
    seed: int


class GrpoSample(BaseModel):
    """One generated completion, raw (reasoning included), whether it stopped at the token cap, whether the loop rule
    stopped it (its text then ends where the rule fired, and it scores 0), and whether it is past the token budget
    (apply_token_budget: it scores 0, and its text is whatever was generated before it was stopped, possibly nothing).
    n_tokens counts the generated tokens kept."""

    text: str
    capped: bool
    looped: bool = False
    over_budget: bool = False
    n_tokens: int = 0

    @property
    def scores_zero(self) -> bool:
        """Not graded: the loop rule stopped it or it is past the token budget."""
        return self.looped or self.over_budget


class GrpoGenerationJob(BaseModel):
    """What the generation subprocess is asked to do for one repo."""

    repo: str
    original_model: str
    prompts: list[str]
    system_prompt: str | None = None
    seed_key: str
    settings: GrpoGenerationSettings


class GrpoGenerationOutput(BaseModel):
    """samples[i][j] is sample j of row i, in row order. prompt_opens_reasoning is per row and informational only: what is
    graded does not depend on it (answer_text)."""

    is_finetune: bool
    chat_template_sha256: str
    prompt_opens_reasoning: list[bool]
    samples: list[list[GrpoSample]]


class GrpoShardJob(BaseModel):
    """What one engine generates: its share of the requests, each with the seed it has in the whole evaluation."""

    served_path: str
    tokenizer: str
    max_model_len: int
    settings: GrpoGenerationSettings
    stop_token_ids: list[int]
    requests: list[GrpoGenerationRequest]


class GrpoShardOutput(BaseModel):
    """One sample per request of the shard's job, in its request order."""

    samples: list[GrpoSample]


class GrpoShardStage(str, Enum):
    ENGINE_START = "engine_start"
    GENERATION = "generation"
    # Killed because another engine of the same evaluation failed first.
    STOPPED = "stopped"


class GrpoShardFailure(BaseModel):
    """An engine did not start or did not finish. infra_error: the failure looks like an outage (errors.is_infra_error)."""

    stage: GrpoShardStage
    error: str
    infra_error: bool


class GrpoGenerationFailure(BaseModel):
    """Generation did not run for the repo. evaluation_error: not the miner's fault (re-queued), else the repo's fail."""

    error: str
    evaluation_error: bool = Field(..., description="True for an outage or our own fault, False for the submission's")


def generation_settings() -> GrpoGenerationSettings:
    return GrpoGenerationSettings(
        samples_per_prompt=vcst.GRPO_EVAL_SAMPLES_PER_PROMPT,
        temperature=vcst.GRPO_EVAL_TEMPERATURE,
        top_p=vcst.GRPO_EVAL_TOP_P,
        top_k=vcst.GRPO_EVAL_TOP_K,
        max_new_tokens=vcst.GRPO_EVAL_MAX_NEW_TOKENS,
        enable_thinking=vcst.GRPO_EVAL_ENABLE_THINKING,
        skip_special_tokens=vcst.GRPO_EVAL_SKIP_SPECIAL_TOKENS,
        seed_rule=vcst.GRPO_EVAL_SEED_RULE,
        loop_stop=GrpoLoopRule(ngram_tokens=vcst.GRPO_EVAL_LOOP_NGRAM_TOKENS, repeats=vcst.GRPO_EVAL_LOOP_REPEATS),
        token_budget=GrpoTokenBudget(
            tokens_per_sample=vcst.GRPO_EVAL_TOKEN_BUDGET_PER_SAMPLE, groups=vcst.GRPO_EVAL_TOKEN_BUDGET_GROUPS
        ),
    )


def _extra_raw(cell: Any) -> str | None:
    if cell is None:
        return None
    if isinstance(cell, str):
        return cell
    return json.dumps(cell, sort_keys=True, ensure_ascii=False)


def rows_from_records(records: list[dict], dataset_type: GrpoDatasetType) -> list[GrpoEvalRow]:
    """Test rows from the test file's records, with the task's columns mapped as the within-batch evaluator maps them:
    field_prompt to prompt, extra_column to extra_data. The extra column is read only when the task names one."""
    rows = []
    for index, record in enumerate(records):
        prompt_column = dataset_type.field_prompt if dataset_type.field_prompt in record else STANDARD_GRPO_PROMPT_COLUMN
        if prompt_column not in record or not isinstance(record[prompt_column], str):
            raise ValueError(f"test row {index} has no text prompt in column {dataset_type.field_prompt!r}")
        extra = None
        if dataset_type.extra_column:
            extra_column = dataset_type.extra_column if dataset_type.extra_column in record else STANDARD_GRPO_EXTRA_COLUMN
            if extra_column not in record:
                # A reward function reading a missing column would grade every sample 0 without any error.
                raise ValueError(f"test row {index} has no extra column {dataset_type.extra_column!r}")
            extra = record[extra_column]
        rows.append(GrpoEvalRow(prompt=record[prompt_column], extra=extra, extra_raw=_extra_raw(extra)))
    return rows


def load_rows(path: Path, dataset_type: GrpoDatasetType) -> list[GrpoEvalRow]:
    """Test rows from a JSON array or a JSONL file, in file order."""
    text = path.read_text()
    stripped = text.lstrip()
    if stripped.startswith("["):
        records = json.loads(stripped)
    else:
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
    return rows_from_records(records, dataset_type)


def self_test_rows(rows: list[GrpoEvalRow]) -> list[dict]:
    """The first rows as validate_reward_function reads them: the prompt and, when present, the raw extra data."""
    sample = []
    for row in rows[: vcst.GRPO_EVAL_SELF_TEST_ROWS]:
        record = {STANDARD_GRPO_PROMPT_COLUMN: row.prompt}
        if row.extra is not None:
            record[STANDARD_GRPO_EXTRA_COLUMN] = row.extra
        sample.append(record)
    return sample


def chat_template_sha256(tokenizer: ChatTokenizer) -> str:
    """sha256 of the tokenizer's chat template, or "none" when it has none."""
    template = getattr(tokenizer, "chat_template", None)
    if not template:
        return "none"
    if not isinstance(template, str):
        template = json.dumps(template, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(template.encode("utf-8")).hexdigest()


def render_prompt(tokenizer: ChatTokenizer, prompt: str, system_prompt: str | None) -> RenderedPrompt:
    """The prompt as generated from: the chat template on [system, user] (system omitted when the task has none), with a
    generation prompt and thinking on. Without a chat template: the system prompt, a blank line and the prompt.

    A templated prompt is tokenised without special tokens (the template carries them), as apply_chat_template does.
    """
    if getattr(tokenizer, "chat_template", None):
        messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
        messages.append({"role": "user", "content": prompt})
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=vcst.GRPO_EVAL_ENABLE_THINKING
        )
        token_ids = tokenizer.encode(text, add_special_tokens=False)
    else:
        text = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
        token_ids = tokenizer.encode(text, add_special_tokens=True)
    return RenderedPrompt(
        text=text,
        token_ids=list(token_ids),
        opens_reasoning=text.rstrip().endswith(vcst.GRPO_REASONING_OPEN_TAG),
    )


def sample_seed(seed_key: str, row_index: int, sample_index: int) -> int:
    """The sampling seed of sample sample_index of row row_index (GRPO_EVAL_SEED_RULE)."""
    digest = hashlib.sha256(f"{seed_key}:{row_index}:{sample_index}".encode("utf-8")).hexdigest()
    return int(digest[: vcst.GRPO_EVAL_SEED_HEX_CHARS], 16)


def generation_requests(prompts: list[RenderedPrompt], seed_key: str, samples_per_prompt: int) -> list[GrpoGenerationRequest]:
    """One request per sample, row-major: row 0's samples, then row 1's."""
    return [
        GrpoGenerationRequest(
            row_index=row_index,
            sample_index=sample_index,
            prompt_token_ids=prompt.token_ids,
            seed=sample_seed(seed_key, row_index, sample_index),
        )
        for row_index, prompt in enumerate(prompts)
        for sample_index in range(samples_per_prompt)
    ]


def shard_requests(
    requests: list[GrpoGenerationRequest], n_shards: int, budget: GrpoTokenBudget | None = None
) -> list[list[GrpoGenerationRequest]]:
    """The requests split between n_shards engines, all of a row's samples on one engine, in request order. Without a
    budget the rows are dealt round-robin (shard s gets every row r with r % n_shards == s); with one, the budget groups
    are (shard s gets group g when g % n_shards == s), so every group is whole on one engine, which applies its budget
    alone. More engines than groups leaves the extra ones without work. Each request keeps its seed, so a sample is
    generated from the same seed however many engines there are."""
    if n_shards < 1:
        raise ValueError(f"need at least one shard, got {n_shards}")
    shards: list[list[GrpoGenerationRequest]] = [[] for _ in range(n_shards)]
    for request in requests:
        unit = request.row_index if budget is None else budget_group(request.row_index, budget)
        shards[unit % n_shards].append(request)
    return [shard for shard in shards if shard]


def budget_group(row_index: int, budget: GrpoTokenBudget) -> int:
    return row_index % budget.groups


def budget_group_positions(requests: list[GrpoGenerationRequest], budget: GrpoTokenBudget) -> list[list[int]]:
    """Per budget group present, the positions in requests of its requests, in request order (the order the budget
    is spent in)."""
    groups: dict[int, list[int]] = {}
    for position, request in enumerate(requests):
        groups.setdefault(budget_group(request.row_index, budget), []).append(position)
    return [groups[group] for group in sorted(groups)]


def first_past_budget(token_counts: list[int], budget_tokens: int) -> int | None:
    """The first position whose running total of token_counts passes budget_tokens, or None when the total stays within.

    Given lower bounds (the tokens a sample has so far), every position from the answer on is past the budget whatever
    the samples' final lengths, since a running total can only grow."""
    total = 0
    for position, count in enumerate(token_counts):
        total += count
        if total > budget_tokens:
            return position
    return None


def apply_token_budget(
    requests: list[GrpoGenerationRequest], samples: list[GrpoSample], budget: GrpoTokenBudget | None
) -> list[GrpoSample]:
    """samples (one per request, in request order) with every sample past its group's budget marked over_budget.

    requests must hold whole budget groups (a shard of shard_requests, or all of them). In each group the cut is the
    first sample, in request order, whose running total of n_tokens passes tokens_per_sample x the group's sample count,
    or the first sample already marked over_budget, whichever comes first; it and every later sample of the group are
    over budget. An engine marks a sample over_budget only once the running total of lower bounds passes the budget at
    it, so the cut is the one the samples' full lengths give: which samples score 0 depends on the token counts alone,
    not on when the engine checked."""
    if len(requests) != len(samples):
        raise ValueError(f"{len(requests)} requests but {len(samples)} samples")
    if budget is None:
        return samples
    marked = list(samples)
    for positions in budget_group_positions(requests, budget):
        group_samples = [samples[position] for position in positions]
        cut = first_past_budget([sample.n_tokens for sample in group_samples], budget.tokens_per_sample * len(positions))
        flagged = next((index for index, sample in enumerate(group_samples) if sample.over_budget), None)
        cuts = [index for index in (cut, flagged) if index is not None]
        if not cuts:
            continue
        for position in positions[min(cuts) :]:
            marked[position] = samples[position].model_copy(update={"over_budget": True})
    return marked


def merge_shards(
    requests: list[GrpoGenerationRequest], shards: list[list[GrpoGenerationRequest]], outputs: list[list[GrpoSample]]
) -> list[GrpoSample]:
    """Each shard's samples put back in the order of requests (shard_requests' input). ValueError when a shard returned
    the wrong number of samples or the shards do not cover every request exactly once."""
    if len(shards) != len(outputs):
        raise ValueError(f"{len(shards)} shards but {len(outputs)} outputs")
    by_key: dict[tuple[int, int], GrpoSample] = {}
    for shard, samples in zip(shards, outputs):
        if len(shard) != len(samples):
            raise ValueError(f"a shard of {len(shard)} requests returned {len(samples)} samples")
        for request, sample in zip(shard, samples):
            key = (request.row_index, request.sample_index)
            if key in by_key:
                raise ValueError(f"request {key} is in more than one shard")
            by_key[key] = sample
    if len(by_key) != len(requests):
        raise ValueError(f"the shards cover {len(by_key)} of {len(requests)} requests")
    try:
        return [by_key[(request.row_index, request.sample_index)] for request in requests]
    except KeyError as e:
        raise ValueError(f"no sample for request {e.args[0]}") from e


def group_samples(samples: list[GrpoSample], n_rows: int, samples_per_prompt: int) -> list[list[GrpoSample]]:
    """Row-major samples, as generation_requests orders them, grouped per row."""
    if len(samples) != n_rows * samples_per_prompt:
        raise ValueError(f"expected {n_rows * samples_per_prompt} samples, got {len(samples)}")
    return [samples[i * samples_per_prompt : (i + 1) * samples_per_prompt] for i in range(n_rows)]


def answer_text(completion: str) -> str:
    """What a reward function grades: the text after the LAST </think>, or the whole completion when it has none.

    The same rule as the content service's final_answer_text, which labels and checks the training rollouts, and as the
    math reward function applies to its own input, so applying it twice changes nothing. A completion cut off while
    still reasoning (no close tag) is graded on its whole text, reasoning included: a \\boxed{} written inside unfinished
    reasoning counts. Whether the prompt opened the reasoning block makes no difference.
    """
    _, close, after = completion.rpartition(vcst.GRPO_REASONING_CLOSE_TAG)
    return after if close else completion


def reward_function_hash(reward_function: RewardFunction) -> str:
    """sha256 of the function's source: its identity, as GrpoRawTask computes func_hash."""
    return hashlib.sha256(reward_function.reward_func.encode()).hexdigest()

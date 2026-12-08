"""The GRPO token budget: which samples are over it, and that this depends on the token counts alone."""

import pytest

import validator.evaluation.constants as vcst
from core.models.grpo_eval_models import GrpoTokenBudget
from validator.evaluation.grpo_generation import GrpoSample
from validator.evaluation.grpo_generation import RenderedPrompt
from validator.evaluation.grpo_generation import apply_token_budget
from validator.evaluation.grpo_generation import first_past_budget
from validator.evaluation.grpo_generation import generation_requests
from validator.evaluation.grpo_generation import generation_settings
from validator.evaluation.grpo_generation import merge_shards
from validator.evaluation.grpo_generation import shard_requests


def _requests(n_rows: int, samples_per_prompt: int = 2):
    prompts = [RenderedPrompt(text=f"p{row}", token_ids=[row], opens_reasoning=False) for row in range(n_rows)]
    return generation_requests(prompts, "task-1", samples_per_prompt)


def _samples(lengths: list[int]) -> list[GrpoSample]:
    return [GrpoSample(text=f"s{index}", capped=False, n_tokens=length) for index, length in enumerate(lengths)]


def test_first_past_budget_is_where_the_running_total_passes_it():
    assert first_past_budget([5, 5, 5], 10) == 2
    assert first_past_budget([5, 5], 10) is None
    assert first_past_budget([11], 10) == 0
    assert first_past_budget([], 10) is None


def test_a_sample_past_its_groups_budget_and_every_later_one_in_the_group_are_over_budget():
    # Two groups: rows 0 and 2 (positions 0, 1, 4, 5) and row 1 (positions 2, 3); 10 tokens per sample.
    requests = _requests(3)
    budget = GrpoTokenBudget(tokens_per_sample=10, groups=2)
    # Group 0 budget 40: totals 30, 35, 45 (passes at position 4), so 4 and 5 are over. Group 1 budget 20: 5, 10.
    lengths = [30, 5, 5, 5, 10, 1]

    marked = apply_token_budget(requests, _samples(lengths), budget)

    assert [s.over_budget for s in marked] == [False, False, False, False, True, True]
    assert [s.n_tokens for s in marked] == lengths
    assert [s.text for s in marked] == [f"s{index}" for index in range(6)]


def test_a_sample_the_engine_stopped_as_over_budget_cuts_its_group_there():
    requests = _requests(2)
    budget = GrpoTokenBudget(tokens_per_sample=100, groups=1)
    samples = _samples([1, 1, 1, 1])
    samples[2] = samples[2].model_copy(update={"over_budget": True})

    marked = apply_token_budget(requests, samples, budget)

    assert [s.over_budget for s in marked] == [False, False, True, True]


def test_without_a_budget_nothing_is_over_budget():
    samples = _samples([10**6, 10**6])

    assert apply_token_budget(_requests(1), samples, None) == samples


def test_a_wrong_sample_count_is_refused():
    with pytest.raises(ValueError):
        apply_token_budget(_requests(1), _samples([1]), GrpoTokenBudget(tokens_per_sample=1, groups=1))


@pytest.mark.parametrize("n_shards", [1, 2, 3])
def test_over_budget_samples_do_not_depend_on_the_number_of_engines(n_shards):
    requests = _requests(9, samples_per_prompt=4)
    budget = GrpoTokenBudget(tokens_per_sample=100, groups=2)
    # A pure function of the request, as a seeded sample's length is.
    length = {(r.row_index, r.sample_index): (r.seed % 250) for r in requests}

    def run(shard):
        samples = [GrpoSample(text="", capped=False, n_tokens=length[(r.row_index, r.sample_index)]) for r in shard]
        return apply_token_budget(shard, samples, budget)

    shards = shard_requests(requests, n_shards, budget)
    merged = merge_shards(requests, shards, [run(shard) for shard in shards])

    assert merged == run(requests)
    assert any(s.over_budget for s in merged) and not all(s.over_budget for s in merged)


def test_with_a_budget_every_group_is_whole_on_one_engine():
    budget = GrpoTokenBudget(tokens_per_sample=1, groups=2)

    shards = shard_requests(_requests(5, samples_per_prompt=1), 3, budget)

    assert [[r.row_index for r in shard] for shard in shards] == [[0, 2, 4], [1, 3]]


def test_the_same_token_counts_give_the_same_cut_on_either_side_of_a_paired_comparison():
    # Boss and challenger are scored on the same requests and the same rule: equal lengths, equal cut; unequal lengths
    # cut only the side that spent more, and both vectors keep one entry per request in request order.
    requests = _requests(4)
    budget = GrpoTokenBudget(tokens_per_sample=10, groups=1)
    boss = apply_token_budget(requests, _samples([5] * 8), budget)
    challenger = apply_token_budget(requests, _samples([30] * 8), budget)

    assert not any(s.over_budget for s in boss)
    assert [s.over_budget for s in challenger] == [False, False, True, True, True, True, True, True]
    assert len(boss) == len(challenger) == len(requests)


def test_the_budget_is_in_the_generation_settings_with_one_group_per_gpu():
    budget = generation_settings().token_budget

    assert budget == GrpoTokenBudget(
        tokens_per_sample=vcst.GRPO_EVAL_TOKEN_BUDGET_PER_SAMPLE, groups=vcst.GRPO_EVAL_TOKEN_BUDGET_GROUPS
    )
    assert vcst.GRPO_EVAL_TOKEN_BUDGET_GROUPS == vcst.GRPO_EVAL_GPU_COUNT
    assert vcst.GRPO_EVAL_TOKEN_BUDGET_PER_SAMPLE <= vcst.GRPO_EVAL_MAX_NEW_TOKENS

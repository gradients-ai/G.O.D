"""The loop rule on token ids, and the split of a generation between data-parallel engines."""

import pytest

from core.models.grpo_eval_models import GrpoLoopRule
from validator.evaluation.grpo_generation import GrpoSample
from validator.evaluation.grpo_generation import RenderedPrompt
from validator.evaluation.grpo_generation import generation_requests
from validator.evaluation.grpo_generation import generation_settings
from validator.evaluation.grpo_generation import merge_shards
from validator.evaluation.grpo_generation import sample_seed
from validator.evaluation.grpo_generation import shard_requests
from validator.evaluation.grpo_loops import LoopDetector
from validator.evaluation.grpo_loops import loop_stop_length


RULE = GrpoLoopRule(ngram_tokens=3, repeats=3)


def test_a_verbatim_loop_is_stopped_on_the_token_that_completes_the_kth_occurrence():
    # [1, 2, 3] occurs at 0, 3 and 6: the third occurrence ends on the 9th token.
    tokens = [1, 2, 3] * 5

    assert loop_stop_length(tokens, RULE) == 9


def test_occurrences_may_overlap():
    # A run of one token: [7, 7, 7] occurs at 0, 1 and 2.
    assert loop_stop_length([7] * 10, RULE) == 5


def test_fewer_than_k_occurrences_or_shorter_sequences_never_fire():
    assert loop_stop_length([1, 2, 3, 9, 1, 2, 3, 8, 1, 2], RULE) is None
    assert loop_stop_length([1, 2, 3, 1, 2], GrpoLoopRule(ngram_tokens=3, repeats=2)) is None
    assert loop_stop_length([], RULE) is None


def test_occurrences_count_anywhere_in_the_output_not_only_in_a_row():
    tokens = [1, 2, 3, 10, 11, 1, 2, 3, 12, 13, 14, 1, 2, 3, 15]

    assert loop_stop_length(tokens, RULE) == 14


def test_feeding_in_pieces_fires_where_the_whole_sequence_does():
    tokens = [5, 6] + [1, 2, 3, 4] * 6
    whole = loop_stop_length(tokens, GrpoLoopRule(ngram_tokens=4, repeats=4))

    detector = LoopDetector(GrpoLoopRule(ngram_tokens=4, repeats=4))
    fired = None
    position = 0
    for size in [1, 3, 2, 5, 1, 7, 4, 3]:
        fired = detector.feed(tokens[position : position + size])
        position += size
        if fired is not None:
            break

    assert whole == 18
    assert fired == whole


def test_the_rule_rejects_degenerate_parameters():
    with pytest.raises(ValueError):
        GrpoLoopRule(ngram_tokens=0, repeats=3)
    with pytest.raises(ValueError):
        GrpoLoopRule(ngram_tokens=8, repeats=1)


def test_the_evaluations_settings_carry_the_loop_rule():
    rule = generation_settings().loop_stop

    assert rule is not None
    assert rule.ngram_tokens >= 1 and rule.repeats >= 2


def _requests(n_rows: int, samples_per_prompt: int = 4):
    prompts = [RenderedPrompt(text=f"p{row}", token_ids=[row, row + 1], opens_reasoning=False) for row in range(n_rows)]
    return generation_requests(prompts, "task-1", samples_per_prompt)


@pytest.mark.parametrize("n_shards", [1, 2, 3])
def test_every_request_keeps_its_seed_whatever_the_number_of_engines(n_shards):
    requests = _requests(5)

    shards = shard_requests(requests, n_shards)

    seen = {(r.row_index, r.sample_index): r.seed for shard in shards for r in shard}
    assert seen == {(r.row_index, r.sample_index): sample_seed("task-1", r.row_index, r.sample_index) for r in requests}
    assert sum(len(shard) for shard in shards) == len(requests)


def test_rows_are_dealt_round_robin_with_all_their_samples_on_one_engine():
    shards = shard_requests(_requests(5, samples_per_prompt=2), 2)

    assert [[(r.row_index, r.sample_index) for r in shard] for shard in shards] == [
        [(0, 0), (0, 1), (2, 0), (2, 1), (4, 0), (4, 1)],
        [(1, 0), (1, 1), (3, 0), (3, 1)],
    ]


def test_more_engines_than_rows_leaves_none_idle_with_an_empty_job():
    assert len(shard_requests(_requests(1), 2)) == 1


def _generate(shard):
    """A stand-in engine: a sample is a pure function of its request (its prompt and seed), as seeded sampling is."""
    return [GrpoSample(text=f"{r.prompt_token_ids}:{r.seed}", capped=r.seed % 2 == 0, looped=r.seed % 3 == 0) for r in shard]


def test_one_and_two_engines_give_identical_samples_in_request_order():
    requests = _requests(7)

    one = merge_shards(requests, shard_requests(requests, 1), [_generate(s) for s in shard_requests(requests, 1)])
    two_shards = shard_requests(requests, 2)
    two = merge_shards(requests, two_shards, [_generate(s) for s in two_shards])

    assert one == two == _generate(requests)


def test_a_shard_returning_the_wrong_number_of_samples_is_refused():
    requests = _requests(2)
    shards = shard_requests(requests, 2)
    outputs = [_generate(shards[0]), _generate(shards[1])[:-1]]

    with pytest.raises(ValueError):
        merge_shards(requests, shards, outputs)


def test_shards_that_do_not_cover_every_request_are_refused():
    requests = _requests(2)
    shards = shard_requests(requests, 2)

    with pytest.raises(ValueError):
        merge_shards(requests, shards[:1], [_generate(shards[0])])

import pytest

from validator.evaluation.grpo_generation import answer_text


def producer_final_answer_text(output: str) -> str:
    """A local copy of the content service's rule (src/common/affine_rollouts/text.py, final_answer_text), which labels
    and checks the training rollouts: text after the last </think>, or all of it."""
    head, sep, tail = output.rpartition("</think>")
    return tail if sep else output


CASES = [
    ("<think>2+2 is 4</think>\n\nThe answer is \\boxed{4}.", "\n\nThe answer is \\boxed{4}."),
    # Two close tags: the text after the last one.
    ("<think>a</think>first</think>second", "second"),
    # Cut off while reasoning: no close tag, so the whole text, reasoning included.
    ("<think>still thinking about \\boxed{4}", "<think>still thinking about \\boxed{4}"),
    # A template that opened the block leaves only the close in the completion.
    ("reasoning</think>answer", "answer"),
    ("cut off while thinking \\boxed{4}", "cut off while thinking \\boxed{4}"),
    # A box inside the reasoning and a different one after it: only the text after </think> is graded.
    ("<think>maybe \\boxed{3}</think>so \\boxed{4}", "so \\boxed{4}"),
    ("The answer is \\boxed{4}.", "The answer is \\boxed{4}."),
    ("<think>done</think>", ""),
    ("", ""),
]


@pytest.mark.parametrize("completion,expected", CASES)
def test_reward_functions_grade_the_text_after_the_last_close_tag_or_the_whole_completion(completion, expected):
    assert answer_text(completion) == expected


@pytest.mark.parametrize("completion", [completion for completion, _ in CASES])
def test_the_split_is_the_content_services_rule(completion):
    assert answer_text(completion) == producer_final_answer_text(completion)


@pytest.mark.parametrize("completion", [completion for completion, _ in CASES])
def test_applying_the_split_twice_changes_nothing(completion):
    assert answer_text(answer_text(completion)) == answer_text(completion)

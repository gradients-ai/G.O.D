import pytest

from validator.evaluation.grpo_generation import answer_text


@pytest.mark.parametrize(
    "completion,expected",
    [
        ("<think>2+2 is 4</think>\n\nThe answer is \\boxed{4}.", "\n\nThe answer is \\boxed{4}."),
        ("<think>a</think>first</think>second", "first</think>second"),
        ("<think>still thinking about \\boxed{4}", ""),
        ("The answer is \\boxed{4}.", "The answer is \\boxed{4}."),
        ("", ""),
        # A template that already opened the block leaves only the close in the completion.
        ("reasoning</think>answer", "answer"),
    ],
)
def test_reward_functions_grade_the_text_after_the_reasoning_block(completion, expected):
    assert answer_text(completion) == expected


def test_a_prompt_that_opened_the_reasoning_block_and_no_close_gives_no_answer():
    assert answer_text("cut off while thinking \\boxed{4}", prompt_opens_reasoning=True) == ""
    assert answer_text("done</think>\\boxed{4}", prompt_opens_reasoning=True) == "\\boxed{4}"

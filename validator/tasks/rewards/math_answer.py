"""Math answer reward function for GRPO tasks whose rows carry a gold answer.

The function is shipped to miners and evaluators as source and run on its own, so it is self-contained: every import and
helper lives inside its body. A module-level import would also be picked up as the task's reward function, which is the
first callable its source defines (validator/tasks/rewards/functions.py).
"""

import inspect

from core.models.reward_models import RewardFunction


def math_boxed_answer_reward(completions, extra_data=None, **kwargs):
    """
    1.0 when the last \\boxed{} of a completion's answer is mathematically equal to the row's gold answer, else 0.0.

    The answer is the text after the completion's last </think>, or the whole completion when it has none: the rule the
    evaluator and the content service apply too, so applying it again here changes nothing. A completion cut off while
    still reasoning is therefore graded on its whole text, and a \\boxed{} inside unfinished reasoning counts.
    The box is the last \\boxed{...} whose braces balance, backslash-escaped braces (\\{ and \\}) not counting.

    Expects extra_data with an 'answer' field per row: the bare content of the gold \\boxed{}.
    A completion without a closed \\boxed{}, an answer that cannot be parsed and a row without a gold answer score 0.0.
    """
    import json

    from math_verify import parse
    from math_verify import verify

    version = "2/math-verify-0.9.0"  # noqa: F841  part of the source, so the function's hash changes with its behaviour

    def final_answer(text):
        _, close, after = text.rpartition("</think>")
        return after if close else text

    def balanced_content(text, start):
        depth = 1
        index = start
        while index < len(text):
            if text[index] == "\\" and index + 1 < len(text):
                index += 2
                continue
            if text[index] == "{":
                depth += 1
            elif text[index] == "}":
                depth -= 1
                if depth == 0:
                    return text[start:index]
            index += 1
        return None

    def last_boxed(text):
        opening = "\\boxed{"
        start = text.rfind(opening)
        while start != -1:
            content = balanced_content(text, start + len(opening))
            if content is not None:
                return opening + content + "}"
            start = text.rfind(opening, 0, start)
        return None

    def as_text(completion):
        # A completion is text, or chat messages whose last one holds the text.
        if isinstance(completion, list) and completion:
            completion = completion[-1]
        if isinstance(completion, dict):
            completion = completion.get("content", "")
        return str(completion)

    extra_data_list = extra_data if extra_data is not None else kwargs.get("extra_data", [])

    if not extra_data_list:
        return [0.0] * len(completions)

    if isinstance(extra_data_list, (dict, str)):
        extra_data_list = [extra_data_list] * len(completions)
    elif len(extra_data_list) == 1 and len(completions) > 1:
        extra_data_list = list(extra_data_list) * len(completions)

    scores = []

    for completion, extra_data_item in zip(completions, extra_data_list):
        if isinstance(extra_data_item, str):
            try:
                extra_data_item = json.loads(extra_data_item)
            except json.JSONDecodeError:
                scores.append(0.0)
                continue

        if not isinstance(extra_data_item, dict) or extra_data_item.get("answer") is None:
            scores.append(0.0)
            continue

        try:
            predicted = last_boxed(final_answer(as_text(completion)))
            if predicted is None:
                scores.append(0.0)
                continue
            gold = parse("\\boxed{" + str(extra_data_item["answer"]) + "}")
            if not gold:
                scores.append(0.0)
                continue
            scores.append(1.0 if verify(gold, parse(predicted)) else 0.0)
        except Exception:
            scores.append(0.0)

    scores.extend([0.0] * (len(completions) - len(scores)))
    return scores


def math_answer_reward_function(reward_weight: float = 1.0) -> RewardFunction:
    """The math answer reward function as a task carries it: its source, hashed by the task model."""
    return RewardFunction(
        reward_func=inspect.getsource(math_boxed_answer_reward), reward_weight=reward_weight, is_generic=False, is_manual=True
    )

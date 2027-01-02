"""MMLU-Pro (round 1's score term, a crown benchmark): 10-option multiple choice, exact letter match.

The reward (mmlu_pro_reward) is self-contained and stdlib-only, so it ships as a GRPO task's reward function source and
grades on the evaluator pod like the stage rewards. The answer is read from the text after the last </think>, in this
order, last match wins within a rule: "the answer is (X)" (the official MMLU-Pro prompt's phrase), \\boxed{X}, "Answer: X".
The official scorer's last fallback (the last standalone capital letter anywhere) is left out: it reads the pronoun "I"
as option I. A letter outside the item's options or no letter at all scores 0 (the official scorer guesses at random).
"""

import inspect
from typing import Any

from core.models.reward_models import RewardFunction
from ops.tools.benchmarks import constants as cst
from ops.tools.benchmarks.common import BenchmarkConfig
from ops.tools.benchmarks.common import BenchmarkItem
from ops.tools.benchmarks.common import bounded_gather


LETTERS = "ABCDEFGHIJ"
PROMPT_SUFFIX = '\n\nThink step by step, then finish with "The answer is (X)" where X is the letter of the correct option.'


def mmlu_pro_reward(completions, extra_data=None, **kwargs):
    """
    1.0 when the option letter a completion's answer picks is the row's gold letter, else 0.0.

    The answer is the text after the completion's last </think>, or the whole completion when it has none. The letter is
    the last "the answer is (X)" / "answer is X", else the last \\boxed{X}, else the last "Answer: X" (X in A-J, the
    phrase in any case, the letter a capital). Expects extra_data with 'answer' (the gold letter) and optionally
    'n_options' per row; a letter past the row's options, no letter and a row without a gold letter score 0.0.
    """
    import json
    import re

    version = "1"  # noqa: F841  part of the source, so the function's hash changes with its behaviour
    # Linear: no two unbounded whitespace runs meet (an optional token between two \s* is written (?:token\s*)?), and
    # letter_end is "\s*\)?(?![A-Za-z])" split into its outcomes, so a long run cannot be retried at every split.
    letter_end = r"(?:\s*\)(?![A-Za-z])|\s*(?![A-Za-z\s])|\s*(?=\s)|(?![A-Za-z]))"
    rules = (
        re.compile(r"(?i:answer\s+is)\s*(?::\s*)?(?:\(\s*)?([A-J])" + letter_end),
        re.compile(r"\\boxed\{\s*(?:\\text\{\s*)?\(?([A-J])\)?\s*\}"),
        re.compile(r"(?i:answer)\s*:\s*(?:\(\s*)?([A-J])" + letter_end),
    )

    def final_answer(text):
        _, close, after = text.rpartition("</think>")
        return after if close else text

    def as_text(completion):
        if isinstance(completion, list) and completion:
            completion = completion[-1]
        if isinstance(completion, dict):
            completion = completion.get("content", "")
        return str(completion)

    def picked(text):
        for rule in rules:
            found = rule.findall(text)
            if found:
                return found[-1]
        return None

    extra_list = extra_data if extra_data is not None else kwargs.get("extra_data", [])
    if not extra_list:
        return [0.0] * len(completions)
    if isinstance(extra_list, (dict, str)):
        extra_list = [extra_list] * len(completions)
    elif len(extra_list) == 1 and len(completions) > 1:
        extra_list = list(extra_list) * len(completions)

    scores = []
    for completion, item in zip(completions, extra_list):
        if isinstance(item, str):
            try:
                item = json.loads(item)
            except json.JSONDecodeError:
                scores.append(0.0)
                continue
        gold = item.get("answer") if isinstance(item, dict) else None
        if not isinstance(gold, str) or len(gold.strip()) != 1:
            scores.append(0.0)
            continue
        try:
            n_options = int(item.get("n_options") or 10)
        except (TypeError, ValueError):
            n_options = 10
        letter = picked(final_answer(as_text(completion)))
        valid = letter is not None and "ABCDEFGHIJ".index(letter) < n_options
        scores.append(1.0 if valid and letter == gold.strip().upper() else 0.0)
    scores.extend([0.0] * (len(completions) - len(scores)))
    return scores


def mmlu_pro_reward_function(reward_weight: float = 1.0) -> RewardFunction:
    """The MMLU-Pro reward function as a GRPO task carries it: its source, hashed by the task model."""
    return RewardFunction(
        reward_func=inspect.getsource(mmlu_pro_reward), reward_weight=reward_weight, is_generic=False, is_manual=True
    )


def format_prompt(question: str, options: list[str], category: str | None = None) -> str:
    subject = f" about {category}" if category else ""
    lines = [f"The following is a multiple choice question{subject}.", "", f"Question: {question.strip()}", "Options:"]
    lines += [f"{LETTERS[i]}. {str(option).strip()}" for i, option in enumerate(options)]
    return "\n".join(lines) + PROMPT_SUFFIX


def item_from_row(row: dict[str, Any]) -> BenchmarkItem | None:
    """A gate item from an MMLU-Pro row (question_id, question, options, answer, category); None for a malformed row."""
    options = [str(option) for option in (row.get("options") or [])]
    answer = str(row.get("answer") or "").strip().upper()
    if not 2 <= len(options) <= len(LETTERS) or len(answer) != 1 or answer not in LETTERS[: len(options)]:
        return None
    question = str(row.get("question") or "").strip()
    if not question:
        return None
    category = row.get("category") or None
    return BenchmarkItem(
        id=str(row["question_id"]),
        prompt=format_prompt(question, options, category),
        data={"question": question, "options": options, "answer": answer, "n_options": len(options), "category": category},
    )


def score_completions(completions: list[str], answer: str, n_options: int = len(LETTERS)) -> float:
    """Fraction of completions that pick the gold letter (the reward the gate pod applies)."""
    if not completions:
        return 0.0
    scores = mmlu_pro_reward(completions, extra_data=[{"answer": answer, "n_options": n_options}])
    return sum(scores) / len(completions)


def load_items_from_parquet(path: str, batch_size: int = 1000) -> list[BenchmarkItem]:
    """Items from a local MMLU-Pro parquet file, read batch by batch (the file is never loaded whole)."""
    import pyarrow.parquet as pq

    columns = ["question_id", "question", "options", "answer", "category"]
    items = []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size, columns=columns):
        for row in batch.to_pylist():
            item = item_from_row(row)
            if item is not None:
                items.append(item)
    return items


def load_items(
    dataset_id: str = cst.MMLU_PRO_DATASET, split: str = cst.MMLU_PRO_SPLIT, revision: str | None = cst.MMLU_PRO_REVISION
) -> list[BenchmarkItem]:
    from datasets import load_dataset  # lazy: needs network and the datasets package

    rows: Any = load_dataset(dataset_id, split=split, revision=revision)
    items = [item_from_row(dict(row)) for row in rows]
    return [item for item in items if item is not None]


async def run(model_repo: str, items: list[BenchmarkItem], config: BenchmarkConfig) -> list[float]:
    assert config.client is not None, "mmlu_pro needs a generation client"
    client = config.client

    async def one(item: BenchmarkItem) -> float:
        (completion,) = await client.complete(model_repo, item.prompt, n=1, temperature=0.0, max_tokens=cst.MMLU_PRO_MAX_TOKENS)
        return score_completions([completion], item.data["answer"], item.data["n_options"])

    return await bounded_gather([one(i) for i in items], cst.GENERATION_CONCURRENCY)

"""IFEval gate: verifiable instruction checks, prompt-level strict (1.0 only if every instruction of the prompt holds).

The checks are the IF stage's own (validator/tasks/rewards/if_checks.py, one home), without its minimum-content check:
every IFEval instruction id it implements is in CHECKS (all but language:response_language, which needs a language
detector). Items using any other instruction id, or kwargs the checks cannot use, are dropped at load time, identically
for both models. The response is graded on its text after the last </think>. This is NOT the official checker (some
checks are stricter, e.g. keywords match as whole words): numbers are comparable between the two models, not with
published scores.
"""

from collections.abc import Callable
from typing import Any

from ops.tools.benchmarks import constants as cst
from ops.tools.benchmarks.common import BenchmarkConfig
from ops.tools.benchmarks.common import BenchmarkItem
from ops.tools.benchmarks.common import bounded_gather
from validator.tasks.rewards.if_checks import IMPLEMENTED_CONSTRAINTS
from validator.tasks.rewards.if_checks import constraints_hold
from validator.tasks.rewards.if_checks import validate_if_rows


# The instruction ids of IFEval (google/IFEval).
IFEVAL_INSTRUCTION_IDS = (
    "change_case:capital_word_frequency",
    "change_case:english_capital",
    "change_case:english_lowercase",
    "combination:repeat_prompt",
    "combination:two_responses",
    "detectable_content:number_placeholders",
    "detectable_content:postscript",
    "detectable_format:constrained_response",
    "detectable_format:json_format",
    "detectable_format:multiple_sections",
    "detectable_format:number_bullet_lists",
    "detectable_format:number_highlighted_sections",
    "detectable_format:title",
    "keywords:existence",
    "keywords:forbidden_words",
    "keywords:frequency",
    "keywords:letter_frequency",
    "language:response_language",
    "length_constraints:nth_paragraph_first_word",
    "length_constraints:number_paragraphs",
    "length_constraints:number_sentences",
    "length_constraints:number_words",
    "punctuation:no_comma",
    "startend:end_checker",
    "startend:quotation",
)


def _check(instruction_id: str) -> Callable[[str, dict[str, Any]], bool]:
    return lambda response, kwargs: constraints_hold(response, [instruction_id], [kwargs])


CHECKS: dict[str, Callable[[str, dict[str, Any]], bool]] = {
    i: _check(i) for i in IFEVAL_INSTRUCTION_IDS if i in IMPLEMENTED_CONSTRAINTS
}


def supported(item: BenchmarkItem) -> bool:
    ids = item.data["instruction_ids"]
    if not ids or not all(i in CHECKS for i in ids):
        return False
    try:
        validate_if_rows([{"instruction_ids": list(ids), "kwargs": list(item.data["kwargs"]), "content": False}])
    except ValueError:
        return False
    return True


def score_response(response: str, instruction_ids: list[str], kwargs_list: list[dict[str, Any]]) -> float:
    """1.0 if every instruction check holds, else 0.0 (malformed kwargs fail, never raise). Empty response fails.
    Raises KeyError for an instruction id outside CHECKS."""
    if len(instruction_ids) != len(kwargs_list):
        raise ValueError("one kwargs entry per instruction id")
    for instruction_id in instruction_ids:
        if instruction_id not in CHECKS:
            raise KeyError(f"Unsupported instruction {instruction_id}")
    if not response.strip():
        return 0.0
    return 1.0 if constraints_hold(response, instruction_ids, kwargs_list) else 0.0


def load_items(
    dataset_id: str = cst.IFEVAL_DATASET, split: str = "train", revision: str | None = cst.IFEVAL_REVISION
) -> list[BenchmarkItem]:
    from datasets import load_dataset  # lazy: needs network and the datasets package

    rows: Any = load_dataset(dataset_id, split=split, revision=revision)
    items = [
        BenchmarkItem(
            id=str(row["key"]),
            prompt=row["prompt"],
            data={"instruction_ids": list(row["instruction_id_list"]), "kwargs": list(row["kwargs"])},
        )
        for row in rows
    ]
    return [i for i in items if supported(i)]


async def run(model_repo: str, items: list[BenchmarkItem], config: BenchmarkConfig) -> list[float]:
    assert config.client is not None, "ifeval needs a generation client"
    client = config.client

    async def one(item: BenchmarkItem) -> float:
        (response,) = await client.complete(model_repo, item.prompt, n=1, temperature=0.0, max_tokens=cst.IFEVAL_MAX_TOKENS)
        return score_response(response, item.data["instruction_ids"], item.data["kwargs"])

    return await bounded_gather([one(i) for i in items], cst.GENERATION_CONCURRENCY)

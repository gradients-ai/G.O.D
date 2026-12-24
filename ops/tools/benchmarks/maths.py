"""Maths (AIME-style) gate: exact answer match, mean over samples per problem.

The scorer is the repo's own GRPO answer reward (validator.tasks.rewards.math_answer): last balanced \\boxed{} after the
final </think>, compared with math-verify, so the gate agrees with what the training reward calls correct.
"""

from typing import Any

from ops.tools.benchmarks import constants as cst
from ops.tools.benchmarks.common import BenchmarkConfig
from ops.tools.benchmarks.common import BenchmarkItem
from ops.tools.benchmarks.common import bounded_gather
from validator.tasks.rewards.math_answer import math_boxed_answer_reward


PROMPT_SUFFIX = "\n\nPut your final answer in \\boxed{}."


def score_completions(completions: list[str], gold_answer: str) -> float:
    """Fraction of completions whose boxed answer equals the gold answer."""
    if not completions:
        return 0.0
    scores = math_boxed_answer_reward(completions, extra_data=[{"answer": str(gold_answer)}])
    return sum(scores) / len(completions)


def load_items(dataset_id: str = cst.MATHS_DATASET, split: str = "train") -> list[BenchmarkItem]:
    from datasets import load_dataset  # lazy: needs network and the datasets package

    rows: Any = load_dataset(dataset_id, split=split)
    return [
        BenchmarkItem(id=str(row.get("id", i)), prompt=row["problem"] + PROMPT_SUFFIX, data={"answer": str(row["answer"])})
        for i, row in enumerate(rows)
    ]


async def run(model_repo: str, items: list[BenchmarkItem], config: BenchmarkConfig) -> list[float]:
    assert config.client is not None, "maths needs a generation client"
    client = config.client

    async def one(item: BenchmarkItem) -> float:
        completions = await client.complete(
            model_repo,
            item.prompt,
            n=config.maths_samples,
            temperature=cst.MATHS_TEMPERATURE,
            max_tokens=cst.MATHS_MAX_TOKENS,
        )
        return score_completions(completions, item.data["answer"])

    return await bounded_gather([one(i) for i in items], cst.GENERATION_CONCURRENCY)

"""Maths (AIME-style) gate: exact answer match, mean over samples per problem. The crown's maths pool is AIME 2026, HMMT
February 2026 and HMMT November 2025 (load_maths_items, constants.MATHS_SOURCES); BeyondAIME is its own benchmark.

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


def load_items(dataset_id: str, split: str = "train", revision: str | None = None, id_prefix: str = "") -> list[BenchmarkItem]:
    """Items of an AIME-style dataset (fields problem, answer). A row without an id column is keyed by its row index, so
    pin the revision (the row order) where the dataset has no ids. id_prefix (with a ":") keeps ids apart in a pooled
    benchmark."""
    from datasets import load_dataset  # lazy: needs network and the datasets package

    rows: Any = load_dataset(dataset_id, split=split, revision=revision)
    prefix = f"{id_prefix}:" if id_prefix else ""
    return [
        BenchmarkItem(
            id=f"{prefix}{row.get('id', i)}", prompt=row["problem"] + PROMPT_SUFFIX, data={"answer": str(row["answer"])}
        )
        for i, row in enumerate(rows)
    ]


def load_maths_items() -> list[BenchmarkItem]:
    """The crown's maths pool: every problem of cst.MATHS_SOURCES at its pinned revision, keyed "<prefix>:<row index>"
    (e.g. "aime26:0")."""
    return [
        item
        for prefix, dataset_id, split, revision in cst.MATHS_SOURCES
        for item in load_items(dataset_id, split=split, revision=revision, id_prefix=prefix)
    ]


def load_beyond_aime_items() -> list[BenchmarkItem]:
    """BeyondAIME (cst.BEYOND_AIME_DATASET at its pinned revision): 100 problems with integer answers, keyed by row index."""
    return load_items(cst.BEYOND_AIME_DATASET, split=cst.BEYOND_AIME_SPLIT, revision=cst.BEYOND_AIME_REVISION)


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

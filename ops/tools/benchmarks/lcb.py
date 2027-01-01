"""LiveCodeBench gate: run the extracted program on stdin/stdout tests with the code stage's own grader.

Programs run through validator.tasks.rewards.code_tests.code_tests_reward, the reward of the side tournament's code
stage: `python -I` in a temp dir, an empty environment, CPU, memory, file-size and output limits, and no network, pid or
user sharing where `unshare` works (set SIDE_CODE_REQUIRE_ISOLATION=1 to refuse to run without it).
Only stdin-style problems are used (functional-signature problems are dropped at load).
"""

import asyncio
import json
import re
from typing import Any

from ops.tools.benchmarks import constants as cst
from ops.tools.benchmarks.common import BenchmarkConfig
from ops.tools.benchmarks.common import BenchmarkItem
from ops.tools.benchmarks.common import bounded_gather
from validator.tasks.rewards.code_tests import code_tests_reward


_FENCE = re.compile(r"```(?:python|py|Python)?\s*\n(.*?)```", re.DOTALL)


def extract_code(completion: str) -> str | None:
    """Last fenced code block of the answer (after the final </think>): the rule code_tests_reward applies."""
    _, close, after = completion.rpartition("</think>")
    text = after if close else completion
    blocks = _FENCE.findall(text)
    return blocks[-1].strip() if blocks else None


def run_tests(code: str, tests: list[dict[str, str]], timeout_s: float = cst.LCB_TEST_TIMEOUT_S) -> bool:
    """True only if the program prints the expected output for every test (the code stage's comparison)."""
    if not tests:
        return False
    fence = "`" * 3
    completion = f"{fence}python\n{code}\n{fence}"
    return code_tests_reward([completion], extra_data=[{"tests": tests}], _test_timeout_s=timeout_s) == [1.0]


def score_completion(completion: str, tests: list[dict[str, str]]) -> float:
    code = extract_code(completion)
    return 1.0 if code is not None and run_tests(code, tests) else 0.0


def load_items(
    dataset_id: str = cst.LCB_DATASET, release: str = cst.LCB_RELEASE, min_date: str = cst.LCB_MIN_CONTEST_DATE
) -> list[BenchmarkItem]:
    from datasets import load_dataset  # lazy: needs network and the datasets package

    rows: Any = load_dataset(dataset_id, version_tag=release, split="test", trust_remote_code=True)
    items = []
    for row in rows:
        if str(row["contest_date"])[:10] < min_date:
            continue
        tests = [t for t in json.loads(row["public_test_cases"]) if t.get("testtype") == "stdin"]
        if not tests:
            continue
        items.append(
            BenchmarkItem(
                id=str(row["question_id"]),
                prompt=row["question_content"]
                + "\n\nWrite a Python program reading stdin and writing stdout, in one ```python block.",
                data={"tests": [{"input": t["input"], "output": t["output"]} for t in tests]},
            )
        )
    return items


async def run(model_repo: str, items: list[BenchmarkItem], config: BenchmarkConfig) -> list[float]:
    assert config.client is not None, "lcb needs a generation client"
    client = config.client

    async def one(item: BenchmarkItem) -> float:
        (completion,) = await client.complete(model_repo, item.prompt, n=1, temperature=0.0, max_tokens=cst.LCB_MAX_TOKENS)
        return await asyncio.to_thread(score_completion, completion, item.data["tests"])

    return await bounded_gather([one(i) for i in items], cst.GENERATION_CONCURRENCY)

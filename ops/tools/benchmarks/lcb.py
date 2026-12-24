"""LiveCodeBench gate: run the extracted program on stdin/stdout tests in a sandbox subprocess.

Sandbox here is a child `python -I` in a temp dir with CPU, memory and wall-clock limits and a stripped environment. It
does NOT block network or filesystem reads: on the real box run this inside a container with networking off.
Only stdin-style problems are used (functional-signature problems are dropped at load).
"""

import asyncio
import json
import os
import re
import resource
import subprocess
import sys
import tempfile
from typing import Any

from ops.tools.benchmarks import constants as cst
from ops.tools.benchmarks.common import BenchmarkConfig
from ops.tools.benchmarks.common import BenchmarkItem
from ops.tools.benchmarks.common import bounded_gather


_FENCE = re.compile(r"```(?:python|py|Python)?\s*\n(.*?)```", re.DOTALL)


def extract_code(completion: str) -> str | None:
    """Last fenced code block of the answer (after the final </think>)."""
    _, close, after = completion.rpartition("</think>")
    text = after if close else completion
    blocks = _FENCE.findall(text)
    return blocks[-1].strip() if blocks else None


def _limits(timeout_s: float) -> None:
    resource.setrlimit(resource.RLIMIT_AS, (cst.LCB_MEMORY_BYTES, cst.LCB_MEMORY_BYTES))
    cpu = int(timeout_s) + 1
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))


def _normalise_output(text: str) -> list[str]:
    return [line.rstrip() for line in text.strip().splitlines()]


def run_tests(code: str, tests: list[dict[str, str]], timeout_s: float = cst.LCB_TEST_TIMEOUT_S) -> bool:
    """True only if the program prints the expected output (whitespace-trimmed per line) for every test."""
    if not tests:
        return False
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "solution.py")
        with open(path, "w") as f:
            f.write(code)
        for test in tests:
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", path],
                    input=test["input"],
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    cwd=tmp,
                    env={"PATH": "/usr/bin:/bin"},
                    preexec_fn=lambda: _limits(timeout_s),
                )
            except (subprocess.TimeoutExpired, OSError):
                return False
            if proc.returncode != 0 or _normalise_output(proc.stdout) != _normalise_output(test["output"]):
                return False
    return True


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

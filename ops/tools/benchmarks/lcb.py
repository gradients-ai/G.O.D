"""LiveCodeBench gate: run the extracted program on stdin/stdout tests with the code stage's own grader.

Programs run through validator.tasks.rewards.code_tests.code_tests_reward, the reward of the side tournament's code
stage: `python -I` in a temp dir, an empty environment, CPU, memory, file-size and output limits, and no network, pid or
user sharing where `unshare` works (set SIDE_CODE_REQUIRE_ISOLATION=1 to refuse to run without it).
Only stdin-style problems are used (functional-signature problems are dropped at load). Each item is graded on the
hidden tests LiveCodeBench ships (private_test_cases) together with the sample tests of its statement; an item without a
hidden stdin test is dropped, so printing the statement's sample outputs never passes an item.
"""

import asyncio
import base64
import binascii
import io
import json
import pickle
import zlib
from collections.abc import Iterator
from typing import Any

from core.logging import get_logger
from ops.tools.benchmarks import constants as cst
from ops.tools.benchmarks.common import BenchmarkConfig
from ops.tools.benchmarks.common import BenchmarkItem
from ops.tools.benchmarks.common import bounded_gather
from validator.tasks.rewards.code_tests import code_tests_reward
from validator.tasks.rewards.code_tests import fenced_blocks


logger = get_logger(__name__)

# The most a row's compressed private tests may decompress to (the largest LiveCodeBench rows are tens of MB).
MAX_PRIVATE_TESTS_BYTES = 256 << 20
# An item keeps its first hidden tests, in the order shipped, up to MAX_HIDDEN_TESTS and MAX_ITEM_TEST_BYTES of input and
# output together (at least one): the gate records and the grading job carry them, and a sample has code_tests' total
# time budget for all of its tests. An item whose first hidden test alone is over the bytes is dropped.
MAX_HIDDEN_TESTS = 20
MAX_ITEM_TEST_BYTES = 4 << 20


class PrivateTestsError(ValueError):
    """A row's private_test_cases cannot be read as a list of tests."""


class _StrOnlyUnpickler(pickle.Unpickler):
    """Unpickles plain data only: any global (a class or function, as a malicious pickle would call) is refused."""

    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"global {module}.{name} refused")


def extract_code(completion: str) -> str | None:
    """Last fenced code block of the answer (after the final </think>): the rule code_tests_reward applies."""
    _, close, after = completion.rpartition("</think>")
    text = after if close else completion
    blocks = fenced_blocks(text)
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


def _rows(path: str) -> Iterator[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def decode_private_tests(value: str) -> list:
    """A row's private_test_cases: JSON text, or (newer releases) base64 of zlib of a pickle of that JSON text. The
    pickle is read by _StrOnlyUnpickler (no global, so nothing runs) and the decompression is capped at
    MAX_PRIVATE_TESTS_BYTES. PrivateTestsError when it is neither."""
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        tests = json.loads(value)
    except ValueError:
        try:
            packed = base64.b64decode(value.encode("ascii"), validate=True)
            inflater = zlib.decompressobj()
            raw = inflater.decompress(packed, MAX_PRIVATE_TESTS_BYTES)
            if inflater.unconsumed_tail or not inflater.eof:
                raise PrivateTestsError(f"private tests over {MAX_PRIVATE_TESTS_BYTES} bytes or truncated")
            text = _StrOnlyUnpickler(io.BytesIO(raw)).load()
            if isinstance(text, bytes):
                text = text.decode("utf-8")
            if not isinstance(text, str):
                raise PrivateTestsError(f"private tests unpickle to {type(text).__name__}, not text")
            tests = json.loads(text)
        except PrivateTestsError:
            raise
        except (ValueError, UnicodeError, binascii.Error, zlib.error, pickle.UnpicklingError, EOFError) as e:
            raise PrivateTestsError(f"private tests unreadable: {type(e).__name__}: {e}") from e
    if not isinstance(tests, list):
        raise PrivateTestsError("private tests are not a list")
    return tests


def _stdin_tests(tests: list) -> list[dict[str, str]]:
    return [
        {"input": t["input"], "output": t["output"]}
        for t in tests
        if isinstance(t, dict) and t.get("testtype") == "stdin" and "input" in t and "output" in t
    ]


def item_of(row: dict[str, Any], min_date: str) -> BenchmarkItem | None:
    """A stdin-style problem released on or after min_date, graded on its hidden (private) stdin tests and, alongside,
    its public ones; None otherwise, and None when it has no hidden stdin test (the public tests are in the prompt) or
    its hidden tests cannot be read."""
    if str(row["contest_date"])[:10] < min_date:
        return None
    try:
        hidden = _stdin_tests(decode_private_tests(row.get("private_test_cases") or ""))
    except PrivateTestsError as e:
        logger.warning(f"LiveCodeBench {row.get('question_id')}: dropped, {e}")
        return None
    kept, size = [], 0
    for test in hidden[:MAX_HIDDEN_TESTS]:
        size += len(str(test["input"]).encode("utf-8")) + len(str(test["output"]).encode("utf-8"))
        if size > MAX_ITEM_TEST_BYTES:
            break
        kept.append(test)
    if not kept:
        return None
    tests = kept + _stdin_tests(json.loads(row["public_test_cases"]))
    return BenchmarkItem(
        id=str(row["question_id"]),
        prompt=row["question_content"] + "\n\nWrite a Python program reading stdin and writing stdout, in one ```python block.",
        data={"tests": tests},
    )


def load_items(
    dataset_id: str = cst.LCB_DATASET,
    release: str = cst.LCB_RELEASE,
    min_date: str = cst.LCB_MIN_CONTEST_DATE,
    revision: str = cst.LCB_REVISION,
) -> list[BenchmarkItem]:
    """The release's jsonl files read directly at the pinned revision (the repo's loader script is never run), in the
    script's file and line order."""
    from huggingface_hub import hf_hub_download  # lazy: needs network

    files = cst.LCB_RELEASE_FILES[release]
    paths = [hf_hub_download(dataset_id, name, repo_type="dataset", revision=revision) for name in files]
    items, no_hidden = [], 0
    for path in paths:
        for row in _rows(path):
            item = item_of(row, min_date)
            if item is not None:
                items.append(item)
            elif str(row["contest_date"])[:10] >= min_date:
                no_hidden += 1
    if no_hidden:
        logger.info(f"LiveCodeBench {release}: {no_hidden} problems left out (functional, or no readable hidden stdin test)")
    return items


async def run(model_repo: str, items: list[BenchmarkItem], config: BenchmarkConfig) -> list[float]:
    assert config.client is not None, "lcb needs a generation client"
    client = config.client

    async def one(item: BenchmarkItem) -> float:
        (completion,) = await client.complete(model_repo, item.prompt, n=1, temperature=0.0, max_tokens=cst.LCB_MAX_TOKENS)
        return await asyncio.to_thread(score_completion, completion, item.data["tests"])

    return await bounded_gather([one(i) for i in items], cst.GENERATION_CONCURRENCY)

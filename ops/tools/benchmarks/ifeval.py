"""IFEval gate: verifiable instruction checks, prompt-level strict (1.0 only if every instruction of the prompt holds).

No IFEval/IFBench checker library is vendored in this repo, so this module implements a small built-in subset of the
IFEval instruction ids (CHECKS below). Items using any other instruction id are dropped at load time, identically for both
models. This is NOT the official checker: numbers are comparable between the two models, not with published scores.
"""

import json
import re
from collections.abc import Callable
from typing import Any

from ops.tools.benchmarks import constants as cst
from ops.tools.benchmarks.common import BenchmarkConfig
from ops.tools.benchmarks.common import BenchmarkItem
from ops.tools.benchmarks.common import bounded_gather


def _relation(count: int, target: int, relation: str) -> bool:
    return count >= target if relation == "at least" else count < target


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text)


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]


def _json_ok(text: str) -> bool:
    value = text.strip()
    value = re.sub(r"^```(?:json|JSON)?\s*", "", value)
    value = re.sub(r"\s*```$", "", value)
    try:
        json.loads(value)
        return True
    except ValueError:
        return False


CHECKS: dict[str, Callable[[str, dict[str, Any]], bool]] = {
    "keywords:existence": lambda r, k: all(re.search(re.escape(w), r, re.IGNORECASE) for w in k["keywords"]),
    "keywords:forbidden_words": lambda r, k: (
        not any(re.search(r"\b" + re.escape(w) + r"\b", r, re.IGNORECASE) for w in k["forbidden_words"])
    ),
    "keywords:frequency": lambda r, k: _relation(
        len(re.findall(re.escape(k["keyword"]), r, re.IGNORECASE)), k["frequency"], k["relation"]
    ),
    "length_constraints:number_words": lambda r, k: _relation(len(_words(r)), k["num_words"], k["relation"]),
    "length_constraints:number_sentences": lambda r, k: _relation(len(_sentences(r)), k["num_sentences"], k["relation"]),
    "detectable_format:number_bullet_lists": lambda r, k: (
        len(re.findall(r"^\s*\*[^\*].*$", r, re.MULTILINE)) + len(re.findall(r"^\s*-.*$", r, re.MULTILINE)) == k["num_bullets"]
    ),
    "detectable_format:title": lambda r, k: any(t.strip("<> \n") for t in re.findall(r"<<[^\n]+>>", r)),
    "detectable_format:number_highlighted_sections": lambda r, k: (
        len([h for h in re.findall(r"\*[^\n\*]*\*", r) if h.strip("*").strip()]) >= k["num_highlights"]
    ),
    "detectable_format:json_format": lambda r, k: _json_ok(r),
    "change_case:english_lowercase": lambda r, k: r == r.lower() and r != r.upper(),
    "change_case:english_capital": lambda r, k: r == r.upper() and r != r.lower(),
    "punctuation:no_comma": lambda r, k: "," not in r,
    "startend:end_checker": lambda r, k: r.strip().strip('"').lower().endswith(k["end_phrase"].strip().lower()),
    "startend:quotation": lambda r, k: len(r.strip()) > 1 and r.strip()[0] == '"' and r.strip()[-1] == '"',
    "detectable_content:postscript": lambda r, k: bool(
        re.search(r"^\s*" + re.escape(k["postscript_marker"]), r, re.MULTILINE | re.IGNORECASE)
    ),
    "combination:repeat_prompt": lambda r, k: r.strip().lower().startswith(k["prompt_to_repeat"].strip().lower()),
}


def supported(item: BenchmarkItem) -> bool:
    return bool(item.data["instruction_ids"]) and all(i in CHECKS for i in item.data["instruction_ids"])


def score_response(response: str, instruction_ids: list[str], kwargs_list: list[dict[str, Any]]) -> float:
    """1.0 if every instruction check holds (a check that raises counts as failed), else 0.0. Empty response fails."""
    if not response.strip():
        return 0.0
    for instruction_id, kwargs in zip(instruction_ids, kwargs_list, strict=True):
        check = CHECKS.get(instruction_id)
        if check is None:
            raise KeyError(f"Unsupported instruction {instruction_id}")
        clean = {k: v for k, v in kwargs.items() if v is not None}
        try:
            if not check(response, clean):
                return 0.0
        except (KeyError, TypeError, ValueError, re.error):
            return 0.0
    return 1.0


def load_items(dataset_id: str = cst.IFEVAL_DATASET, split: str = "train") -> list[BenchmarkItem]:
    from datasets import load_dataset  # lazy: needs network and the datasets package

    rows: Any = load_dataset(dataset_id, split=split)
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

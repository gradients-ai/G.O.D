"""IFBench (allenai/IFBench_test, the Cascade crown's 7th benchmark): out-of-distribution verifiable instruction checks,
prompt-level strict (1.0 only if every instruction of the prompt holds).

The checks are validator/tasks/rewards/ifbench_checks.py (a pure-Python port of IFBench's verifiers, its docstring lists
the changes). Items using an instruction id it does not implement (words:start_verb, which needs a part-of-speech tagger)
or kwargs a check cannot use are dropped at load time, identically for both models. The response is graded on its text
after the last </think>. Not the official scorer: numbers are comparable between two models graded here, not with
published IFBench scores.
"""

from typing import Any

from ops.tools.benchmarks import constants as cst
from ops.tools.benchmarks.common import BenchmarkItem
from validator.tasks.rewards.ifbench_checks import IMPLEMENTED_CONSTRAINTS
from validator.tasks.rewards.ifbench_checks import ifbench_constraints_hold
from validator.tasks.rewards.ifbench_checks import validate_ifbench_rows


def item_of(row: dict) -> BenchmarkItem:
    """One dataset row as an item: its key, prompt, instruction ids and kwargs (the row's None fields left out)."""
    kwargs = [{k: v for k, v in (kw or {}).items() if v is not None} for kw in row["kwargs"]]
    return BenchmarkItem(
        id=str(row["key"]), prompt=row["prompt"], data={"instruction_ids": list(row["instruction_id_list"]), "kwargs": kwargs}
    )


def supported(item: BenchmarkItem) -> bool:
    ids = item.data["instruction_ids"]
    if not ids or not all(i in IMPLEMENTED_CONSTRAINTS for i in ids):
        return False
    try:
        validate_ifbench_rows([{"instruction_ids": list(ids), "kwargs": list(item.data["kwargs"])}])
    except ValueError:
        return False
    return True


def score_response(response: str, instruction_ids: list[str], kwargs_list: list[dict[str, Any]]) -> float:
    """1.0 if every instruction check holds on the response (after its last </think>), else 0.0. Never raises."""
    return 1.0 if ifbench_constraints_hold(response, instruction_ids, kwargs_list) else 0.0


def load_items(
    dataset_id: str = cst.IFBENCH_DATASET, split: str = cst.IFBENCH_SPLIT, revision: str = cst.IFBENCH_REVISION
) -> list[BenchmarkItem]:
    """The IFBench test set at its pinned revision, only the items the checks support."""
    from datasets import load_dataset  # lazy: needs network and the datasets package

    rows: Any = load_dataset(dataset_id, split=split, revision=revision)
    return [item for item in (item_of(row) for row in rows) if supported(item)]

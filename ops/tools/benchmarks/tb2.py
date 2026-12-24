"""Terminal-Bench 2 gate. Real execution needs a rented box with Docker and network: it is behind the TB2Runner interface
and nothing here executes a task. The per-item score is the fraction of runs that resolved the task."""

from ops.tools.benchmarks import constants as cst
from ops.tools.benchmarks.common import BenchmarkConfig
from ops.tools.benchmarks.common import BenchmarkItem
from ops.tools.benchmarks.common import bounded_gather


def score_runs(results: list[float]) -> float:
    """Mean resolved rate over the runs of one task."""
    return sum(1.0 if r >= 1.0 else 0.0 for r in results) / len(results) if results else 0.0


def load_items(task_ids: list[str]) -> list[BenchmarkItem]:
    """TB2 tasks come from the terminal-bench-2 git repo (cst.TB2_DATASET); the caller lists the ids on the box."""
    return [BenchmarkItem(id=t, prompt="") for t in task_ids]


async def run(model_repo: str, items: list[BenchmarkItem], config: BenchmarkConfig) -> list[float]:
    runner = config.tb2_runner
    if runner is None:
        raise RuntimeError("TB2 needs a remote runner (rented box with Docker and network); none configured")

    async def one(item: BenchmarkItem, run_index: int) -> float:
        return await runner.run_task(model_repo, item.id, run_index)

    flat = await bounded_gather(
        [one(item, r) for item in items for r in range(config.tb2_runs)],
        cst.TB2_CONCURRENCY,
    )
    return [score_runs(flat[i * config.tb2_runs : (i + 1) * config.tb2_runs]) for i in range(len(items))]

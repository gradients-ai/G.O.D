"""The final's benchmark gates: the challenger must be "no worse" than the boss on each benchmark.

Same items for both models (one seeded draw per benchmark). Per item score vectors are compared with the repo's paired
99% bootstrap (validator.side_tournament.advance.accuracy_gap_lower_bound): the gate passes when the lower bound of
mean(challenger - boss) is above -margin.
"""

import asyncio
from collections.abc import Awaitable
from collections.abc import Callable

import numpy as np
from pydantic import BaseModel
from pydantic import Field

from ops.tools.benchmarks import ifeval
from ops.tools.benchmarks import lcb
from ops.tools.benchmarks import maths
from ops.tools.benchmarks import tb2
from ops.tools.benchmarks.common import BenchmarkConfig
from ops.tools.benchmarks.common import BenchmarkItem
from ops.tools.benchmarks.common import benchmark_seed
from ops.tools.benchmarks.common import items_digest
from ops.tools.benchmarks.common import select_items
from validator.side_tournament.advance import accuracy_gap_lower_bound


RunFn = Callable[[str, list[BenchmarkItem], BenchmarkConfig], Awaitable[list[float]]]
RUNNERS: dict[str, RunFn] = {"tb2": tb2.run, "lcb": lcb.run, "maths": maths.run, "ifeval": ifeval.run}


class GateResults(BaseModel):
    passed: bool
    # name -> {lower_bound, margin, n_items, passed, seed, items_sha256, challenger_mean, boss_mean, error}
    per_benchmark: dict[str, dict] = Field(default_factory=dict)


def gate_verdict(challenger: list[float], boss: list[float], margin: float) -> dict:
    """Pure gate math over two per-item vectors on the same items."""
    if len(challenger) != len(boss):
        raise ValueError(f"Vectors must cover the same items, got {len(challenger)} and {len(boss)}")
    if not challenger:
        return {"lower_bound": 0.0, "margin": margin, "n_items": 0, "passed": False}
    lower_bound = accuracy_gap_lower_bound(challenger, boss)
    return {
        "lower_bound": lower_bound,
        "margin": margin,
        "n_items": len(challenger),
        "passed": bool(lower_bound > -margin),
        "challenger_mean": float(np.mean(challenger)),
        "boss_mean": float(np.mean(boss)),
    }


async def _gate_one(name: str, challenger_repo: str, boss_repo: str, config: BenchmarkConfig) -> dict:
    margin = config.margins[name]
    seed = benchmark_seed(config.seed, name)
    base = {"lower_bound": None, "margin": margin, "n_items": 0, "passed": False, "seed": seed}
    try:
        loader = config.loaders.get(name)
        if loader is None:
            raise RuntimeError(f"no item loader configured for {name}")
        items = select_items(loader(), config.sizes[name], seed)
        if not items:
            raise RuntimeError("empty item pool")
        run = RUNNERS[name]
        challenger, boss = await asyncio.gather(run(challenger_repo, items, config), run(boss_repo, items, config))
        if len(challenger) != len(items) or len(boss) != len(items):
            raise RuntimeError("runner returned a vector that does not cover the selected items")
        return {**base, **gate_verdict(challenger, boss, margin), "items_sha256": items_digest(items)}
    except Exception as exc:  # fail closed: a gate that could not run does not pass
        return {**base, "error": f"{type(exc).__name__}: {exc}"}


async def run_benchmark_gates(challenger_repo: str, boss_repo: str, config: BenchmarkConfig) -> GateResults:
    """Run every enabled benchmark for both models. Fails closed on any error."""
    names = list(config.enabled)
    verdicts = await asyncio.gather(*(_gate_one(n, challenger_repo, boss_repo, config) for n in names))
    per_benchmark = dict(zip(names, verdicts, strict=True))
    return GateResults(
        passed=bool(per_benchmark) and all(v["passed"] for v in per_benchmark.values()), per_benchmark=per_benchmark
    )


def aa_noise(
    success_probs: list[float], samples_per_item: int, margin: float, trials: int = 200, seed: int = 0
) -> dict[str, float]:
    """Simulated A/A: two identical models with per-item success probability p, scored on the same items, `trials` times.

    Reports the spread of the 99% lower bound and how often the gate would wrongly fail an identical challenger.
    """
    rng = np.random.default_rng(seed)
    p = np.asarray(success_probs, dtype=np.float64)
    bounds = []
    for _ in range(trials):
        a = (rng.binomial(samples_per_item, p) / samples_per_item).tolist()
        b = (rng.binomial(samples_per_item, p) / samples_per_item).tolist()
        bounds.append(accuracy_gap_lower_bound(a, b))
    arr = np.asarray(bounds)
    return {
        "lb_mean": float(arr.mean()),
        "lb_std": float(arr.std()),
        "lb_p01": float(np.percentile(arr, 1)),
        "lb_min": float(arr.min()),
        "false_fail_rate": float((arr <= -margin).mean()),
    }

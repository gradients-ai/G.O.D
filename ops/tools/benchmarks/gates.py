"""The final's benchmark gates.

Same items for both models (one seeded draw per benchmark). Per benchmark, the per-item score vectors are compared with the
repo's paired 99% bootstrap (validator.side_tournament.advance.accuracy_gap_lower_bound) and the lower bound is recorded next
to its margin. Whether the challenger passes is uplift_rule (D6): average uplift above 0, at most one regression, within that
benchmark's allowance (constants.BENCHMARK_ALLOWANCES).

The side tournament's per-round gates (validator/side_tournament/gates.py, DP4) use no_regression_rule instead: no gate
benchmark may fall by more than its allowance against the round's start model. noise_allowance is the placeholder
allowance of a benchmark whose run-to-run noise is not measured yet (constants.GATE_ALLOWANCES).
"""

import asyncio
import math
from collections.abc import Awaitable
from collections.abc import Callable

import numpy as np
from pydantic import BaseModel
from pydantic import Field

from ops.tools.benchmarks import ifeval
from ops.tools.benchmarks import lcb
from ops.tools.benchmarks import maths
from ops.tools.benchmarks import mmlu_pro
from ops.tools.benchmarks import tb2
from ops.tools.benchmarks.common import BenchmarkConfig
from ops.tools.benchmarks.common import BenchmarkItem
from ops.tools.benchmarks.common import benchmark_seed
from ops.tools.benchmarks.common import items_digest
from ops.tools.benchmarks.common import select_items
from ops.tools.benchmarks.constants import BENCHMARK_ALLOWANCES
from ops.tools.benchmarks.constants import GATE_ALLOWANCE_STEP
from ops.tools.benchmarks.constants import GATE_NOISE_SDS
from validator.side_tournament.advance import accuracy_gap_lower_bound


RunFn = Callable[[str, list[BenchmarkItem], BenchmarkConfig], Awaitable[list[float]]]
RUNNERS: dict[str, RunFn] = {
    "tb2": tb2.run,
    "lcb": lcb.run,
    "maths": maths.run,
    "ifeval": ifeval.run,
    "mmlu_pro": mmlu_pro.run,
}
# Two allowances closer than this are equal: a drop of exactly the allowance is within it despite float rounding.
_ALLOWANCE_TOLERANCE = 1e-9


class GateResults(BaseModel):
    passed: bool  # uplift_rule over every enabled benchmark
    # name -> {lower_bound, margin, n_items, passed, seed, items_sha256, challenger_mean, boss_mean, error}; the per-benchmark
    # passed is the lower bound against its margin, for the record only
    per_benchmark: dict[str, dict] = Field(default_factory=dict)
    rule: dict = Field(default_factory=dict)  # uplift_rule(...).model_dump()


class UpliftVerdict(BaseModel):
    passed: bool
    reason: str
    average_uplift: float | None = None  # mean over the benchmarks of (challenger mean - boss mean), in score units
    uplifts: dict[str, float] = Field(default_factory=dict)
    allowances: dict[str, float] = Field(default_factory=dict)
    regressed: list[str] = Field(default_factory=list)  # benchmarks with an uplift below 0


def uplift_rule(
    per_benchmark: dict[str, dict],
    benchmarks: tuple[str, ...] | None = None,
    allowances: dict[str, float] | None = None,
) -> UpliftVerdict:
    """The final gate (D6), pure.

    per_benchmark[name] holds challenger_mean and boss_mean (scores in [0, 1]), as run_benchmark_gates or the gate pod reports
    them. Passes when the average uplift (challenger - boss) over `benchmarks` (default: every benchmark with an allowance) is
    above 0, at most one benchmark regresses, and that one by no more than its allowance. A benchmark that is missing, has an
    error or has no scores fails the gate (fail closed)."""
    allowances = BENCHMARK_ALLOWANCES if allowances is None else allowances
    names = tuple(allowances) if benchmarks is None else tuple(benchmarks)
    if not names:
        return UpliftVerdict(passed=False, reason="no benchmark")
    uplifts: dict[str, float] = {}
    for name in names:
        row = per_benchmark.get(name) or {}
        challenger, boss = row.get("challenger_mean"), row.get("boss_mean")
        if row.get("error") or challenger is None or boss is None:
            return UpliftVerdict(passed=False, reason=f"{name} has no result")
        if name not in allowances:
            return UpliftVerdict(passed=False, reason=f"{name} has no allowance")
        uplifts[name] = float(challenger) - float(boss)
    average = float(np.mean(list(uplifts.values())))
    regressed = sorted(name for name, uplift in uplifts.items() if uplift < 0)
    used = {name: allowances[name] for name in names}
    verdict = dict(average_uplift=average, uplifts=uplifts, allowances=used, regressed=regressed)
    if len(regressed) > 1:
        return UpliftVerdict(passed=False, reason=f"{len(regressed)} benchmarks regress", **verdict)
    if regressed and -uplifts[regressed[0]] > used[regressed[0]]:
        return UpliftVerdict(passed=False, reason=f"{regressed[0]} regresses beyond its allowance", **verdict)
    if not average > 0:
        return UpliftVerdict(passed=False, reason="the average uplift is not above 0", **verdict)
    return UpliftVerdict(passed=True, reason="passed", **verdict)


class RegressionVerdict(BaseModel):
    passed: bool
    reason: str
    uplifts: dict[str, float] = Field(default_factory=dict)  # challenger mean - boss mean, in score units
    allowances: dict[str, float] = Field(default_factory=dict)
    dropped: list[str] = Field(default_factory=list)  # benchmarks with an uplift below 0 (within or beyond the allowance)
    regressed: list[str] = Field(default_factory=list)  # benchmarks that fell by more than their allowance


def no_regression_rule(
    per_benchmark: dict[str, dict],
    allowances: dict[str, float | None],
    benchmarks: tuple[str, ...] | None = None,
) -> RegressionVerdict:
    """The per-round gate (DP4), pure: passes when no benchmark falls by more than its allowance.

    per_benchmark[name] holds challenger_mean (the round's candidate) and boss_mean (the round's start model), scores in
    [0, 1]. The benchmarks checked are `benchmarks` (default: every benchmark in allowances). A drop of exactly the
    allowance is within it. Fails closed: a benchmark that is missing, has an error or no scores, or has no allowance (None
    or absent), fails the gate, and so does an empty benchmark list. No average: a gain elsewhere never buys a regression."""
    names = tuple(allowances) if benchmarks is None else tuple(benchmarks)
    if not names:
        return RegressionVerdict(passed=False, reason="no benchmark")
    uplifts: dict[str, float] = {}
    used: dict[str, float] = {}
    for name in names:
        row = per_benchmark.get(name) or {}
        challenger, boss = row.get("challenger_mean"), row.get("boss_mean")
        if row.get("error") or challenger is None or boss is None:
            return RegressionVerdict(passed=False, reason=f"{name} has no result", uplifts=uplifts, allowances=used)
        allowance = allowances.get(name)
        if allowance is None:
            return RegressionVerdict(passed=False, reason=f"{name} has no allowance", uplifts=uplifts, allowances=used)
        uplifts[name] = float(challenger) - float(boss)
        used[name] = float(allowance)
    dropped = sorted(name for name, uplift in uplifts.items() if uplift < 0)
    regressed = [name for name in dropped if -uplifts[name] > used[name] + _ALLOWANCE_TOLERANCE]
    verdict = dict(uplifts=uplifts, allowances=used, dropped=dropped, regressed=regressed)
    if regressed:
        return RegressionVerdict(passed=False, reason=f"{', '.join(regressed)} regress beyond the allowance", **verdict)
    return RegressionVerdict(passed=True, reason="passed", **verdict)


def noise_allowance(n_items: int, samples_per_item: int, sds: float = GATE_NOISE_SDS, step: float = GATE_ALLOWANCE_STEP) -> float:
    """Placeholder allowance from worst-case binomial noise: sds x the sd of the difference of two means over n_items items
    with samples_per_item samples each at p = 0.5 (sqrt(0.5 / (n k))), rounded up to a multiple of step."""
    if n_items <= 0 or samples_per_item <= 0:
        raise ValueError(f"noise_allowance needs items and samples, got {n_items} and {samples_per_item}")
    noise = sds * math.sqrt(0.5 / (n_items * samples_per_item))
    return round(math.ceil(noise / step - 1e-9) * step, 10)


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
    """Run every enabled benchmark for both models; passed is uplift_rule over them. Fails closed on any error."""
    names = list(config.enabled)
    verdicts = await asyncio.gather(*(_gate_one(n, challenger_repo, boss_repo, config) for n in names))
    per_benchmark = dict(zip(names, verdicts, strict=True))
    rule = uplift_rule(per_benchmark, tuple(names))
    return GateResults(passed=rule.passed, per_benchmark=per_benchmark, rule=rule.model_dump())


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

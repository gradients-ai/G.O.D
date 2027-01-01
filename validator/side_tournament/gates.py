"""The side tournament's benchmark gates on the GRPO eval path (build plan C7).

After rounds 1 and 2 the round's winning candidate is gated against the round's start model (driver.ROUND_GATES:
driver_round_gates, ops.tools.benchmarks.gates.no_regression_rule, DP4: no benchmark falls by more than its allowance).
In the final the challenger is gated against the boss (final._run_gates, uplift_rule, D6). Both read run_round_gates.

Gate benchmarks per round: stages.StageSpec.gate_benchmarks (bot defaults, 2027-01-01): R1 (IF) maths, lcb, mmlu_pro;
R2 (maths) ifeval, lcb, mmlu_pro; the final (code) ifeval, maths, mmlu_pro, plus tb2 when GATE_TB2_ENABLED. tb2 has no
GRPO eval path (its runner is build plan C8): enabled, it fails the final's gate closed.

Gate sets (build_gate_set): one seeded draw per benchmark and tournament (tournament_gate_seed; benchmark_seed per
benchmark), so every round and every model of a tournament sees the same items of a benchmark. Items come from the
ops/tools/benchmarks loaders (GATE_LOADERS) and are written as GRPO eval records (prompt + extra_data JSON, extra_data
carrying the question id under task_id) with the reward function that grades them: if_checks (IFEval, without the
minimum-content check), code_tests (LiveCodeBench), math_answer (AIME), mmlu_pro_reward (MMLU-Pro).

Storage: a round's gate set of a benchmark is an eval set under stages.gate_eval_key(round, GATE_BENCHMARK_INDEX[name]) in
side_eval_sets / side_evals / side_eval_shards, one shard per set (each set is at most 500 items). Models are stored under
a label "gate:<repo>@<hub revision>" in the hotkey column, so a vector is always tied to one revision. A model's vector
on a set is reused from any gate key of the tournament holding the same benchmark's set with the same hash and the same
label: round n's winner is round n+1's start model, so its vectors on the benchmarks both rounds gate on (lcb, mmlu_pro)
are not evaluated again. Every gate eval of a benchmark uses one sampling seed key (tournament, benchmark, set hash), so a
reused vector is the one a new eval would give.

run_round_gates is idempotent and does one step per call (plan the missing sets and evaluate, all at once, the models
missing on any set), and returns None until every set holds both vectors. It FAILS CLOSED: a benchmark with no GRPO gate,
a set that cannot be built, or a model whose eval failed GATE_EVAL_ATTEMPTS times in this process gives that benchmark an
error row (the benchmarks not reached are marked not run), and both rules fail on an error row. A hub error resolving a
revision is retried.
"""

import asyncio
import hashlib
import json
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from datetime import timezone

from pydantic import BaseModel
from pydantic import Field

import validator.db.sql.side_tournament as side_sql
import validator.evaluation.constants as vcst
from core.logging import get_logger
from core.models.reward_models import RewardFunction
from ops.tools.benchmarks import constants as bcst
from ops.tools.benchmarks import ifeval
from ops.tools.benchmarks import lcb
from ops.tools.benchmarks import maths
from ops.tools.benchmarks import mmlu_pro
from ops.tools.benchmarks.common import BenchmarkItem
from ops.tools.benchmarks.common import benchmark_seed
from ops.tools.benchmarks.common import select_items
from ops.tools.benchmarks.gates import no_regression_rule
from ops.tools.benchmarks.gates import noise_allowance
from validator.side_tournament import evals
from validator.side_tournament import sharded_eval
from validator.side_tournament import stages
from validator.side_tournament.advance import accuracy_gap_lower_bound
from validator.tasks.datasets.constants import STANDARD_GRPO_EXTRA_COLUMN
from validator.tasks.datasets.constants import STANDARD_GRPO_PROMPT_COLUMN
from validator.tasks.models import GrpoRawTask
from validator.tasks.rewards.code_tests import code_tests_reward_function
from validator.tasks.rewards.if_checks import if_constraints_reward_function
from validator.tasks.rewards.math_answer import math_answer_reward_function


logger = get_logger(__name__)

# The fixed index of a benchmark in stages.gate_eval_key: one key per (round, benchmark) whatever the round's list holds.
GATE_BENCHMARK_INDEX = {"ifeval": 0, "maths": 1, "lcb": 2, "mmlu_pro": 3, "tb2": 4}
GATE_LABEL_PREFIX = "gate:"
GATE_SEED_KEY = "side-gates"
_SET_CACHE_SIZE = 8

ItemLoader = Callable[[], list[BenchmarkItem]]


def _load_ifeval() -> list[BenchmarkItem]:
    return ifeval.load_items(bcst.IF_GATE_DATASET)  # already only the items the checks support


# benchmark -> loader of its full item pool. Tests replace them (no download in tests).
GATE_LOADERS: dict[str, ItemLoader] = {
    "ifeval": _load_ifeval,
    "lcb": lcb.load_items,
    "maths": maths.load_items,
    "mmlu_pro": mmlu_pro.load_items,
}
GATE_SIZES = {
    "ifeval": bcst.IFEVAL_PROMPTS,
    "lcb": bcst.LCB_PROBLEMS,
    "maths": bcst.MATHS_PROBLEMS,
    "mmlu_pro": bcst.MMLU_PRO_QUESTIONS,
}
GATE_REWARDS: dict[str, Callable[[], RewardFunction]] = {
    "ifeval": if_constraints_reward_function,
    "lcb": code_tests_reward_function,
    "maths": math_answer_reward_function,
    "mmlu_pro": mmlu_pro.mmlu_pro_reward_function,
}


class GateSetError(RuntimeError):
    pass


def _extra(benchmark: str, item: BenchmarkItem) -> dict:
    """The extra_data of one gate record: the question id (task_id, the key sharded_eval reads) and what the reward needs."""
    base = {"task_id": item.id, "id": item.id, "benchmark": benchmark}
    data = item.data
    if benchmark == "ifeval":
        # content False: the IFEval gate grades the constraints only, not the IF stage's minimum-content check
        return {**base, "instruction_ids": list(data["instruction_ids"]), "kwargs": list(data["kwargs"]), "content": False}
    if benchmark == "lcb":
        return {**base, "tests": list(data["tests"])}
    if benchmark == "maths":
        return {**base, "answer": str(data["answer"])}
    if benchmark == "mmlu_pro":
        return {**base, "answer": data["answer"], "n_options": int(data["n_options"])}
    raise GateSetError(f"{benchmark} has no GRPO gate")


@dataclass(frozen=True)
class GateSet:
    benchmark: str
    seed: int  # the benchmark's draw seed (benchmark_seed of the tournament's gate seed)
    question_ids: list[str]
    records: list[dict]  # prepared GRPO eval records: prompt + extra_data (JSON text)
    reward_function: RewardFunction

    @property
    def plan(self) -> list[list[str]]:
        return evals.split_into_shards(self.question_ids)

    @property
    def set_hash(self) -> str:
        return evals.question_set_sha256(self.plan)


def build_gate_set(benchmark: str, seed: int, loaders: dict[str, ItemLoader] | None = None) -> GateSet:
    """The benchmark's gate set for a tournament seed: a seeded draw of GATE_SIZES[benchmark] items (select_items, pool
    order does not matter) as GRPO eval records with the matching reward function. Raises GateSetError for a benchmark
    without a GRPO gate (tb2), an empty pool or repeated item ids."""
    loaders = GATE_LOADERS if loaders is None else loaders
    if benchmark not in GATE_REWARDS or benchmark not in loaders:
        raise GateSetError(f"{benchmark} has no GRPO gate" + (" (the TB2 runner is build plan C8)" if benchmark == "tb2" else ""))
    pool = loaders[benchmark]()
    ids = [item.id for item in pool]
    if len(set(ids)) != len(ids):
        raise GateSetError(f"{benchmark}: the item pool repeats ids")
    draw_seed = benchmark_seed(seed, benchmark)
    items = select_items(pool, GATE_SIZES[benchmark], draw_seed)
    if not items:
        raise GateSetError(f"{benchmark}: empty item pool")
    records = [
        {
            STANDARD_GRPO_PROMPT_COLUMN: item.prompt,
            STANDARD_GRPO_EXTRA_COLUMN: json.dumps(_extra(benchmark, item), ensure_ascii=False),
        }
        for item in items
    ]
    return GateSet(benchmark, draw_seed, [item.id for item in items], records, GATE_REWARDS[benchmark]())


_SET_CACHE: dict[tuple[str, int], GateSet] = {}


def _gate_set(benchmark: str, seed: int) -> GateSet:
    """build_gate_set, kept in memory for the next calls (a cycle must not reload a dataset)."""
    key = (benchmark, seed)
    if key not in _SET_CACHE:
        while len(_SET_CACHE) >= _SET_CACHE_SIZE:
            _SET_CACHE.pop(next(iter(_SET_CACHE)))
        _SET_CACHE[key] = build_gate_set(benchmark, seed)
    return _SET_CACHE[key]


def tournament_gate_seed(tournament_id: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{GATE_SEED_KEY}:{tournament_id}".encode()).digest()[:8], "big")


def round_benchmarks(round_number: int) -> tuple[str, ...]:
    """The gate benchmarks of a cascade round: its stage's gate_benchmarks, plus tb2 in the final when GATE_TB2_ENABLED."""
    item = stages.spec(stages.stage_of_round(round_number))
    names = tuple(item.gate_benchmarks)
    if item.is_final and bcst.GATE_TB2_ENABLED and "tb2" not in names:
        names += ("tb2",)
    return names


def gate_allowance(benchmark: str, n_items: int) -> float | None:
    """The benchmark's allowance: its GATE_ALLOWANCES figure, or (None there: not measured yet) the placeholder binomial
    bound of its own set at the evaluator's samples per item. None for a benchmark without an entry (fails closed)."""
    if benchmark not in bcst.GATE_ALLOWANCES:
        return None
    figure = bcst.GATE_ALLOWANCES[benchmark]
    if figure is not None:
        return float(figure)
    return noise_allowance(n_items, vcst.GRPO_EVAL_SAMPLES_PER_PROMPT) if n_items > 0 else None


def model_label(repo: str, revision: str) -> str:
    return f"{GATE_LABEL_PREFIX}{repo}@{revision}"


class GateRun(BaseModel):
    """What run_round_gates returns once it is done: per benchmark {challenger_mean, boss_mean, ...} or {error}."""

    round_number: int
    benchmarks: list[str]
    per_benchmark: dict[str, dict] = Field(default_factory=dict)
    allowances: dict[str, float | None] = Field(default_factory=dict)
    failed: str | None = None  # the benchmark that failed the gate closed, if one did

    def closed_reason(self) -> str | None:
        """Why the gate failed closed (the benchmark and its error), or None."""
        if self.failed is None:
            return None
        return f"{self.failed} failed closed: {self.per_benchmark.get(self.failed, {}).get('error')}"


# (tournament, gate key, label) -> failed evals in this process. A restart forgets it: more retries, never a pass.
_FAILED_EVALS: dict[tuple[str, int, str], int] = {}


def _gate_task(tournament_id: str, benchmark: str, gate_set: GateSet, original_model: str) -> GrpoRawTask:
    """An in-memory GRPO task spec for the absolute evaluator: the gate's reward function and the standard columns."""
    return GrpoRawTask(
        task_id=uuid.uuid5(uuid.NAMESPACE_URL, f"{GATE_SEED_KEY}:{tournament_id}:{benchmark}"),
        is_organic=False,
        status="evaluating",
        model_id=original_model,
        ds=f"side-gate/{benchmark}",
        account_id=uuid.UUID(int=0),
        hours_to_complete=0,
        created_at=datetime.now(timezone.utc),
        field_prompt=STANDARD_GRPO_PROMPT_COLUMN,
        extra_column=STANDARD_GRPO_EXTRA_COLUMN,
        reward_functions=[gate_set.reward_function],
    )


def _stored_plan(sets: list[dict]) -> list[list[str]]:
    return [list(row["question_ids"]) for row in sets]


async def _label_vector(tournament_id: str, key: int, label: str, set_hash: str, db) -> tuple[list[float], list] | None:
    """(vector, per-shard eval-set fingerprints) of label on the gate set stored under key, when that set has set_hash."""
    sets = await side_sql.get_side_eval_sets(tournament_id, key, db)
    if not sets:
        return None
    plan = _stored_plan(sets)
    if evals.question_set_sha256(plan) != set_hash:
        return None
    rows = [row for row in await side_sql.get_side_evals(tournament_id, key, db) if row["hotkey"] == label]
    if not rows or any((row.get("test_set_sha256") or set_hash) != set_hash for row in rows):
        return None
    _, vectors = evals.combine_stored_evals(plan, rows)
    fingerprints = [row.get("eval_set_fingerprint") for row in sorted(rows, key=lambda row: row["shard"])]
    return vectors[label], fingerprints


async def _find_vector(tournament_id: str, round_number: int, benchmark: str, label: str, set_hash: str, db):
    """label's vector on this round's set, else on the same benchmark's set of another round with the same hash:
    (vector, fingerprints, key it came from) or None."""
    index = GATE_BENCHMARK_INDEX[benchmark]
    keys = [stages.gate_eval_key(round_number, index)]
    keys += [stages.gate_eval_key(n, index) for n in stages.CASCADE_ROUND_NUMBERS if n != round_number]
    for key in keys:
        found = await _label_vector(tournament_id, key, label, set_hash, db)
        if found is not None:
            return (*found, key)
    return None


def _pinned(revision: str):
    async def resolve(repo: str) -> str:
        current = await sharded_eval.hub_revision(repo)
        if current != revision:
            raise evals.SideEvalError(f"{repo} moved from {revision[:12]} to {current[:12]}")
        return current

    return resolve


async def _evaluate(
    tournament_id: str,
    key: int,
    gate_set: GateSet,
    plan: list[list[str]],
    models: dict[str, tuple[str, str]],
    start_repo: str,
    db,
) -> None:
    """Evaluate each label's model (label -> (repo, revision)) on the gate set, all at once, storing each that combines.
    A failure is counted (GATE_EVAL_ATTEMPTS) and retried on the next call."""
    task = _gate_task(tournament_id, gate_set.benchmark, gate_set, start_repo)
    set_hash = evals.question_set_sha256(plan)
    seed_key = f"{GATE_SEED_KEY}:{tournament_id}:{gate_set.benchmark}:{set_hash[:16]}"

    async def one(label: str, repo: str, revision: str) -> None:
        ledger = sharded_eval.ShardLedger(tournament_id, key, label, db)
        combined = await sharded_eval.run_sharded_grpo_eval(
            task, repo, plan, gate_set.records, seed_key=seed_key, resolve_revision=_pinned(revision), ledger=ledger
        )
        await sharded_eval.store_sharded_eval(tournament_id, key, label, combined, db)

    labels = list(models)
    results = await asyncio.gather(*(one(label, *models[label]) for label in labels), return_exceptions=True)
    for label, result in zip(labels, results):
        if isinstance(result, BaseException):
            count = _FAILED_EVALS[(tournament_id, key, label)] = _FAILED_EVALS.get((tournament_id, key, label), 0) + 1
            logger.warning(f"Side gates {tournament_id} key {key}: eval of {label} failed ({count}): {result}")


def _closed(run: GateRun, benchmark: str, error: str) -> GateRun:
    """The gate fails closed on benchmark: its error row, and the benchmarks not reached marked as not run."""
    logger.error(f"Side gates round {run.round_number}: {benchmark} fails the gate closed: {error}")
    run.per_benchmark[benchmark] = {"error": error}
    run.failed = benchmark
    for name in run.benchmarks:
        run.per_benchmark.setdefault(name, {"error": f"not run: {benchmark} failed"})
    return run


async def run_round_gates(tournament_id: str, round_number: int, start_repo: str, candidate_repo: str, config) -> GateRun | None:
    """One step of the gates of candidate_repo (the challenger) against start_repo (the boss: the round's start model, or
    the final's boss) on round_number's gate benchmarks. None while a step ran or is still needed (call again); the
    GateRun once every benchmark has both vectors or one failed closed. Idempotent: everything is read from the database."""
    db = config.psql_db
    names = list(round_benchmarks(round_number))
    run = GateRun(round_number=round_number, benchmarks=names)
    if not names:
        run.per_benchmark["-"] = {"error": "the round has no gate benchmark"}
        return run
    try:
        start_rev, candidate_rev = await asyncio.gather(
            sharded_eval.hub_revision(start_repo), sharded_eval.hub_revision(candidate_repo)
        )
    except Exception as error:  # noqa: BLE001 - hub error: retried next cycle
        logger.warning(f"Side gates {tournament_id} round {round_number}: cannot resolve the revisions yet: {error}")
        return None
    models = {
        "challenger": (model_label(candidate_repo, candidate_rev), candidate_repo, candidate_rev),
        "boss": (model_label(start_repo, start_rev), start_repo, start_rev),
    }
    seed = tournament_gate_seed(tournament_id)

    pending: list[tuple[int, GateSet, list[list[str]], dict[str, tuple[str, str]]]] = []
    for name in names:
        if name not in GATE_BENCHMARK_INDEX:
            return _closed(run, name, f"{name} is not a gate benchmark")
        key = stages.gate_eval_key(round_number, GATE_BENCHMARK_INDEX[name])
        try:
            gate_set = _gate_set(name, seed)
        except Exception as error:  # noqa: BLE001 - fail closed: a set that cannot be built does not pass
            return _closed(run, name, f"{type(error).__name__}: {error}")
        sets = await side_sql.get_side_eval_sets(tournament_id, key, db)
        plan = _stored_plan(sets)
        if not sets or (plan != gate_set.plan and not await side_sql.get_side_evals(tournament_id, key, db)):
            await sharded_eval.plan_sharded_eval(tournament_id, key, gate_set.question_ids, db)
            plan = gate_set.plan
        set_hash = evals.question_set_sha256(plan)

        found, missing = {}, {}
        for role, (label, repo, revision) in models.items():
            vector = await _find_vector(tournament_id, round_number, name, label, set_hash, db)
            if vector is not None:
                found[role] = vector
            elif label not in missing:
                if _FAILED_EVALS.get((tournament_id, key, label), 0) >= bcst.GATE_EVAL_ATTEMPTS:
                    return _closed(run, name, f"the eval of {label} failed {bcst.GATE_EVAL_ATTEMPTS} times")
                missing[label] = (repo, revision)
        if missing:
            pending.append((key, gate_set, plan, missing))
            continue

        (challenger, c_prints, c_key), (boss, b_prints, b_key) = found["challenger"], found["boss"]
        if c_prints != b_prints:
            return _closed(run, name, "the two models were evaluated on different eval-set fingerprints")
        n_items = len(challenger)
        run.allowances[name] = gate_allowance(name, n_items)
        run.per_benchmark[name] = {
            "challenger_mean": sum(challenger) / n_items,
            "boss_mean": sum(boss) / n_items,
            "lower_bound": accuracy_gap_lower_bound(challenger, boss),
            "n_items": n_items,
            "seed": gate_set.seed,
            "set_hash": set_hash,
            "eval_key": key,
            "challenger_model": models["challenger"][0],
            "boss_model": models["boss"][0],
            "boss_vector_from_key": b_key,
            "challenger_vector_from_key": c_key,
        }
    if pending:  # one step: every missing eval of every benchmark at once (each shard waits for eval GPU capacity)
        await asyncio.gather(*(_evaluate(tournament_id, *work, start_repo, db) for work in pending))
        return None
    return run


def gate_record(run: GateRun, verdict: dict) -> dict:
    """The gates as a round stores them: the rule's verdict and, per benchmark, the set and models, never a mean."""
    hidden = {"challenger_mean", "boss_mean"}
    per_benchmark = {name: {k: v for k, v in row.items() if k not in hidden} for name, row in run.per_benchmark.items()}
    return {**verdict, "benchmarks": run.benchmarks, "per_benchmark": per_benchmark}


async def driver_round_gates(
    tournament_id: str, round_number: int, start_model_repo: str, hotkey: str, candidate_repo: str, config
):
    """driver.ROUND_GATES: run_round_gates, then no_regression_rule (DP4). None while the gates are still running."""
    from validator.side_tournament.driver import GateOutcome  # the driver imports this module

    run = await run_round_gates(tournament_id, round_number, start_model_repo, candidate_repo, config)
    if run is None:
        return None
    verdict = no_regression_rule(run.per_benchmark, run.allowances, benchmarks=tuple(run.benchmarks))
    if run.failed is not None:
        verdict = verdict.model_copy(update={"passed": False, "reason": run.closed_reason()})
    logger.info(f"Side gates {tournament_id} round {round_number} of {hotkey[:8]}: {verdict.reason}")
    return GateOutcome(passed=verdict.passed, gates={"rule": "no_regression", **gate_record(run, verdict.model_dump())})

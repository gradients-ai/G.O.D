"""The side tournament's benchmark gates on the GRPO eval path (build plan C7).

Regression gates: after a round the round's winning candidate is gated against the round's start model (driver.ROUND_GATES:
driver_round_gates; in the final final._run_gates), ops.tools.benchmarks.gates.no_regression_rule (DP4: no benchmark falls
by more than its allowance), on stages.StageSpec.gate_benchmarks (round_benchmarks; WanderingWeights, 2027-01-01): R1
mmlu_pro; R2 heldout:if; the final heldout:if and maths (AIME).

Crown benchmarks (the final only): a finalist that passed its regression gates runs StageSpec.boss_benchmarks
(boss_benchmarks: ifeval, maths, beyond_aime, lcb, mmlu_pro, tb2 (GATE_TB2_ENABLED, on) and ifbench
(CROWN_SEVENTH_BENCHMARK): seven) against the boss reference model (final.boss_reference_repo), decided by crown_rule:
the main tournaments' crown rule (validator/tournament/crown.py), one absolutely scored head-to-head per benchmark. The
boss's vector on each is its first stored measurement on that set, from any tournament (see Storage), so it is not
evaluated again; only the finalist is. A week with no boss model (week 1) runs the challenger alone (start_repo None), so
its vectors are stored and found as the boss's once it holds the crown. Both kinds run through run_round_gates (the final
calls it twice: once per list).

Code grading: lcb is graded by code_tests like the code pool. A gate eval goes through the same path as the final's code
pool eval (sharded_eval.run_sharded_grpo_eval, run_evaluation_basilica_grpo_absolute), which splits any task graded by
code_tests: the GPU pod only generates, and the configured code grader (validator/evaluation/code_grader.py,
SIDE_CODE_GRADER_BACKEND, the rented CPU box) grades. No grader configured: the lcb eval is an evaluation error, retried and
then failed closed.

Held-out gates ("heldout:<stage>", WanderingWeights, 2027-01-01: "not on the actual benchmark, but from the test set",
"also not in R1"): the set is the stage's pool split for this round (stages.gate_split_name: gate_r2 in round 2,
gate_final in the final), drawn with the pool and, like every pool question, never in a train file, a round's test set or
a top-up. Its records are cut from the stage's pinned question set exactly as that stage's round task's test records are
(HELDOUT_RECORDS: driver.load_extension_records), graded by the stage's own reward function (StageSpec.reward_function)
and evaluated through the stage's round task (its prompt, extra and system prompt columns). A round can only be gated on
an earlier stage. Its allowance is the binomial placeholder (GATE_ALLOWANCES None) until a figure is set.

TB2 (build plan C8) has no GRPO eval path: it runs on a rented GPU box through tb2_runner (TB2_RUNNER when set, else the
validator's Lium TB2 runner, lium.LiumTB2Runner: one Lium rental per model; neither fails tb2 closed). Its set is a seeded draw of
TB2_TASKS tasks from tb2_box.load_pool (benchmark_seed of the tournament's gate seed, tournament_gate_seed: tb2's set stays
per tournament), each run TB2_RUNS_PER_TASK times per model. A model's runs are stored in side_benchmarks (round_number,
hotkey = the model label, one row per run, item_scores per task with None for an infra failure, details: set hash, task
ids, tooling) and reused from any round of the tournament with the same set hash and label (never from another
tournament: the box's tooling may differ week to week). Per task the score is the resolved rate over its scored runs; a
task not scored for either model is left out for both, and fewer than TB2_MIN_SCORED_FRACTION of the tasks scored, or two
models run on different tooling (box GPU type, pins, agent cap), fails closed.

Gate sets (build_gate_set): one seeded draw per public benchmark, the same in every tournament (public_gate_seed, a fixed
seed of GATE_SET_VERSION; benchmark_seed per benchmark), so every round, model and week sees the same items and set hash
of a benchmark. Items come from the ops/tools/benchmarks loaders (GATE_LOADERS) and are written as GRPO eval records
(prompt + extra_data JSON, extra_data carrying the question id under task_id) with the reward function that grades them:
if_checks (IFEval, without the minimum-content check), ifbench_checks (IFBench), code_tests (LiveCodeBench), math_answer
(AIME and BeyondAIME),
mmlu_pro_reward (MMLU-Pro).

Storage: a round's gate set of a benchmark is an eval set under stages.gate_eval_key(round, GATE_BENCHMARK_INDEX[name]) in
side_eval_sets / side_evals / side_eval_shards, one shard per set (each set is at most 500 items). Models are stored under
a label "gate:<repo>@<hub revision>" in the hotkey column, so a vector is always tied to one revision. A model's vector
on a set is reused from any gate key of the tournament holding the same benchmark's set with the same hash and the same
label: round n's winner is round n+1's start model, so its vectors on a public benchmark both rounds gate on
are not evaluated again (a held-out set is another split each round, so it is never reused across rounds). On a public
benchmark the boss role's vector is then looked up in other tournaments too (side_sql.get_first_side_eval_keys: its
earliest stored eval with that label and set hash, at most CROSS_TOURNAMENT_LOOKUPS tried). Every gate eval of a public
set uses one sampling seed key (benchmark, set hash), with no tournament in it, so a vector reused from any tournament is
the one a new eval would give; a held-out set's key is (tournament, benchmark, set hash). A reused vector whose eval-set
fingerprints differ from the challenger's (the fingerprint includes the original model's chat template) is not paired:
the boss is evaluated again in this tournament.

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
import validator.tournament.constants as t_cst
from core.logging import get_logger
from core.models.reward_models import RewardFunction
from ops.tools.benchmarks import constants as bcst
from ops.tools.benchmarks import ifbench
from ops.tools.benchmarks import ifeval
from ops.tools.benchmarks import lcb
from ops.tools.benchmarks import maths
from ops.tools.benchmarks import mmlu_pro
from ops.tools.benchmarks import tb2_box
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
from validator.tasks.rewards.ifbench_checks import ifbench_reward_function
from validator.tasks.rewards.math_answer import math_answer_reward_function
from validator.tournament.crown import CrownVerdict
from validator.tournament.crown import HeadToHead
from validator.tournament.crown import crown_verdict
from validator.tournament.crown import grpo_head_to_head
from validator.tournament.thresholds import PASS_RATE_RULE
from validator.tournament.thresholds import compare_paired_losses
from validator.tournament.thresholds import compare_paired_losses_swapped


logger = get_logger(__name__)

HELDOUT_PREFIX = "heldout:"
# The fixed index of a benchmark in stages.gate_eval_key: one key per (round, benchmark) whatever the round's list holds.
# The held-out gates' indexes live in stages.HELDOUT_GATE_INDEX (stages.stage_of_eval_key reads them).
GATE_BENCHMARK_INDEX = {
    "ifeval": 0,
    "maths": 1,
    "lcb": 2,
    "mmlu_pro": 3,
    "tb2": 4,
    "beyond_aime": 7,
    "ifbench": 8,
    **{f"{HELDOUT_PREFIX}{stage}": index for stage, index in stages.HELDOUT_GATE_INDEX.items()},
}
GATE_LABEL_PREFIX = "gate:"
GATE_SEED_KEY = "side-gates"
# The public benchmarks' draw: one fixed seed for every tournament, so a set (and its hash) is the same every week and a
# model's stored vector on it is reused from any tournament. Bump the version to draw new public sets.
GATE_SET_VERSION = 1
# At most this many earlier stored evals of a model on a set are tried when a vector is looked up in other tournaments.
CROSS_TOURNAMENT_LOOKUPS = 5
_SET_CACHE_SIZE = 8

ItemLoader = Callable[[], list[BenchmarkItem]]


def _load_ifeval() -> list[BenchmarkItem]:
    return ifeval.load_items(bcst.IF_GATE_DATASET)  # already only the items the checks support


# benchmark -> loader of its full item pool. Tests replace them (no download in tests).
GATE_LOADERS: dict[str, ItemLoader] = {
    "ifeval": _load_ifeval,
    "lcb": lcb.load_items,
    "maths": maths.load_items,
    "beyond_aime": maths.load_beyond_aime_items,
    "mmlu_pro": mmlu_pro.load_items,
    "ifbench": ifbench.load_items,
}
GATE_SIZES = {
    "ifeval": bcst.IFEVAL_PROMPTS,
    "lcb": bcst.LCB_PROBLEMS,
    "maths": bcst.MATHS_PROBLEMS,
    "beyond_aime": bcst.BEYOND_AIME_PROBLEMS,
    "mmlu_pro": bcst.MMLU_PRO_QUESTIONS,
    "ifbench": bcst.IFBENCH_PROMPTS,
}
GATE_REWARDS: dict[str, Callable[[], RewardFunction]] = {
    "ifeval": if_constraints_reward_function,
    "lcb": code_tests_reward_function,
    "maths": math_answer_reward_function,
    "beyond_aime": math_answer_reward_function,
    "mmlu_pro": mmlu_pro.mmlu_pro_reward_function,
    "ifbench": ifbench_reward_function,
}


# The TB2 box runner the gates use when GATE_TB2_ENABLED (tb2_box.TB2BoxRunner or anything with its evaluate). None: the
# validator's Lium TB2 runner (lium.tb2_runner_from_env), and without one tb2 fails closed. Tests replace it with a runner
# on a fake box.
TB2_RUNNER = None


def tb2_runner():
    """TB2_RUNNER, else the Lium TB2 runner of the validator's settings, else None (tb2 fails closed)."""
    if TB2_RUNNER is not None:
        return TB2_RUNNER
    from validator.side_tournament import lium  # lium imports this module

    return lium.tb2_runner_from_env()


TB2_POOL: ItemLoader = tb2_box.load_pool
TB2_BENCHMARK = "tb2"
# The stored crown outcome of a crown benchmark without a result (crown_rule: it rules the crown out).
CROWN_NOT_RUN = "not_run"


class GateSetError(RuntimeError):
    pass


def heldout_stage(benchmark: str) -> stages.Stage | None:
    """The stage of a held-out gate ("heldout:if" -> IF); None for a public benchmark."""
    if not benchmark.startswith(HELDOUT_PREFIX):
        return None
    try:
        return stages.as_stage(benchmark[len(HELDOUT_PREFIX) :])
    except stages.UnknownStageError:
        raise GateSetError(f"{benchmark}: no such stage") from None


def _extra(benchmark: str, item: BenchmarkItem) -> dict:
    """The extra_data of one gate record: the question id (task_id, the key sharded_eval reads) and what the reward needs."""
    base = {"task_id": item.id, "id": item.id, "benchmark": benchmark}
    data = item.data
    if benchmark == "ifeval":
        # content False: the IFEval gate grades the constraints only, not the IF stage's minimum-content check
        return {**base, "instruction_ids": list(data["instruction_ids"]), "kwargs": list(data["kwargs"]), "content": False}
    if benchmark == "ifbench":
        return {**base, "instruction_ids": list(data["instruction_ids"]), "kwargs": list(data["kwargs"])}
    if benchmark == "lcb":
        return {**base, "tests": list(data["tests"])}
    if benchmark in ("maths", "beyond_aime"):
        return {**base, "answer": str(data["answer"])}
    if benchmark == "mmlu_pro":
        return {**base, "answer": data["answer"], "n_options": int(data["n_options"])}
    raise GateSetError(f"{benchmark} has no GRPO gate")


@dataclass(frozen=True)
class GateSet:
    benchmark: str
    seed: int | None  # the benchmark's draw seed (benchmark_seed of the tournament's gate seed); None: a held-out set
    question_ids: list[str]
    records: list[dict]  # prepared GRPO eval records: prompt + extra_data (JSON text)
    reward_function: RewardFunction
    task: GrpoRawTask | None = None  # a held-out set's eval task (the stage's round task); None: _gate_task
    split: str | None = None  # a held-out set's pool split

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
        raise GateSetError(f"{benchmark} has no GRPO gate" + (" (it runs on the TB2 box runner)" if benchmark == "tb2" else ""))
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


# (config, the stage's round task, question ids, stage=...) -> the prepared test records of those questions, as
# the stage's round task's test file holds them. None: driver.load_extension_records. Tests replace it.
HELDOUT_RECORDS = None


async def _stage_round_task(tournament_id: str, round_number: int, db):
    """The round task of the tournament's round round_number, or None when it does not exist."""
    import validator.db.sql.tasks as task_sql
    import validator.db.sql.tournaments as tournament_sql
    from validator.tournament.models import generate_round_id

    tasks = await tournament_sql.get_tournament_tasks(generate_round_id(tournament_id, round_number), db)
    if len(tasks) != 1:
        return None
    return await task_sql.get_task(uuid.UUID(str(tasks[0].task_id)), db)


async def build_heldout_gate_set(tournament_id: str, round_number: int, benchmark: str, config) -> GateSet:
    """A held-out gate set: the questions of the stage's gate split for this round (stages.gate_split_name), in the
    pool's stored order (by question id), as the stage's round task's test records, graded by the stage's reward function.
    Raises GateSetError when the stage is not an earlier round's, its split is empty, its pool is not from one stage file
    set (side_pool.source_ref), its round task does not exist, or a question is missing from the records."""
    stage = heldout_stage(benchmark)
    if stage is None:
        raise GateSetError(f"{benchmark} is not a held-out gate")
    item = stages.spec(stage)
    if item.round_number >= round_number:
        raise GateSetError(f"{benchmark}: round {round_number} can only be gated on an earlier stage")
    db = config.psql_db
    split = stages.gate_split_name(round_number)
    rows = await side_sql.get_side_pool(tournament_id, db, split=split, stage=stage.value)
    ids = sorted({row["question_id"] for row in rows})
    if not ids:
        raise GateSetError(f"{benchmark}: the {stage.value} pool has no {split} questions")
    refs = {row.get("source_ref") for row in rows}
    if len(refs) != 1 or None in refs:
        raise GateSetError(f"{benchmark}: the {stage.value} pool's {split} split comes from {sorted(map(str, refs))}")
    round_task = await _stage_round_task(tournament_id, item.round_number, db)
    if round_task is None:
        raise GateSetError(f"{benchmark}: the {stage.value} round (round {item.round_number}) has no task")
    reward = stages.reward_function_factory(stage)(reward_weight=1.0)
    task = round_task.model_copy(update={"reward_functions": [reward]})
    loader = HELDOUT_RECORDS
    if loader is None:
        from validator.side_tournament.driver import load_extension_records as loader  # the driver imports this module
    records = await loader(config, task, ids, stage=stage.value)
    key = stages.gate_eval_key(round_number, GATE_BENCHMARK_INDEX[benchmark])
    try:
        sharded_eval.shard_records(records, evals.split_into_shards(ids), key)  # every question has exactly one record
    except evals.SideEvalError as error:
        raise GateSetError(f"{benchmark}: {error}") from error
    return GateSet(benchmark, None, ids, records, reward, task=task, split=split)


_SET_CACHE: dict[tuple, GateSet] = {}


def _cache(key: tuple, gate_set: GateSet) -> GateSet:
    while len(_SET_CACHE) >= _SET_CACHE_SIZE:
        _SET_CACHE.pop(next(iter(_SET_CACHE)))
    _SET_CACHE[key] = gate_set
    return gate_set


def _gate_set(benchmark: str, seed: int) -> GateSet:
    """build_gate_set, kept in memory for the next calls (a cycle must not reload a dataset)."""
    key = (benchmark, seed)
    return _SET_CACHE[key] if key in _SET_CACHE else _cache(key, build_gate_set(benchmark, seed))


async def _round_gate_set(tournament_id: str, round_number: int, benchmark: str, seed: int, config) -> GateSet:
    """The round's set of a benchmark: a held-out set (build_heldout_gate_set) or the public draw (_gate_set), kept in
    memory for the next calls."""
    if heldout_stage(benchmark) is None:
        return _gate_set(benchmark, seed)
    key = (tournament_id, round_number, benchmark)
    if key not in _SET_CACHE:
        _cache(key, await build_heldout_gate_set(tournament_id, round_number, benchmark, config))
    return _SET_CACHE[key]


def tournament_gate_seed(tournament_id: str) -> int:
    """The seed of a tournament's own draws: tb2's task set (the public GRPO sets use public_gate_seed)."""
    return int.from_bytes(hashlib.sha256(f"{GATE_SEED_KEY}:{tournament_id}".encode()).digest()[:8], "big")


def public_gate_seed() -> int:
    """The one seed of the public benchmarks' sets (ifeval, maths, beyond_aime, lcb, mmlu_pro), the same in every
    tournament."""
    return int.from_bytes(hashlib.sha256(f"{GATE_SEED_KEY}:public:v{GATE_SET_VERSION}".encode()).digest()[:8], "big")


def round_benchmarks(round_number: int) -> tuple[str, ...]:
    """The regression gates of a cascade round against its start model: its stage's gate_benchmarks."""
    return tuple(stages.spec(stages.stage_of_round(round_number)).gate_benchmarks)


def boss_benchmarks(round_number: int) -> tuple[str, ...]:
    """The crown benchmarks the final's challenger runs against the boss's stored scores: the stage's boss_benchmarks, plus
    in the final tb2 when GATE_TB2_ENABLED (on) and CROWN_SEVENTH_BENCHMARK (ifbench): the seven of the crown rule. Empty
    for a round without any."""
    item = stages.spec(stages.stage_of_round(round_number))
    names = tuple(item.boss_benchmarks)
    if item.is_final:
        extra = ("tb2",) if bcst.GATE_TB2_ENABLED else ()
        extra += (bcst.CROWN_SEVENTH_BENCHMARK,) if bcst.CROWN_SEVENTH_BENCHMARK else ()
        names += tuple(name for name in extra if name not in names)
    return names


def _seed_key(tournament_id: str, benchmark: str, set_hash: str) -> str:
    """The sampling seed key of every gate eval of a set: a public set's does not name the tournament, so a vector stored
    in any tournament is the one a new eval would give; a held-out set's does (its set is the tournament's own split)."""
    if heldout_stage(benchmark) is None:
        return f"{GATE_SEED_KEY}:{benchmark}:{set_hash[:16]}"
    return f"{GATE_SEED_KEY}:{tournament_id}:{benchmark}:{set_hash[:16]}"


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
    # per benchmark (challenger vector, boss vector) of per-item scores in [0, 1], paired item by item (the crown rule's
    # input); never stored or published (exclude)
    vectors: dict[str, tuple[list[float], list[float]]] = Field(default_factory=dict, exclude=True)

    def closed_reason(self) -> str | None:
        """Why the gate failed closed (the benchmark and its error), or None."""
        if self.failed is None:
            return None
        return f"{self.failed} failed closed: {self.per_benchmark.get(self.failed, {}).get('error')}"


# (tournament, gate key, label) -> failed evals in this process. A restart forgets it: more retries, never a pass.
_FAILED_EVALS: dict[tuple[str, int, str], int] = {}
# (tournament, gate key) -> failed gate-set builds in this process (an outage, not a GateSetError).
_FAILED_BUILDS: dict[tuple[str, int], int] = {}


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


async def _find_vector(
    tournament_id: str, round_number: int, benchmark: str, label: str, set_hash: str, db, other_tournaments: bool = False
):
    """label's vector on this round's set, else on the same benchmark's set of another round with the same hash, else
    (other_tournaments, public benchmarks only) its first stored vector on a set with that hash in another tournament
    (side_sql.get_first_side_eval_keys): (vector, fingerprints, key, tournament it came from) or None."""
    index = GATE_BENCHMARK_INDEX[benchmark]
    keys = [stages.gate_eval_key(round_number, index)]
    keys += [stages.gate_eval_key(n, index) for n in stages.CASCADE_ROUND_NUMBERS if n != round_number]
    for key in keys:
        found = await _label_vector(tournament_id, key, label, set_hash, db)
        if found is not None:
            return (*found, key, tournament_id)
    if not other_tournaments or heldout_stage(benchmark) is not None:
        return None
    stored = await side_sql.get_first_side_eval_keys(
        label, set_hash, keys, db, exclude_tournament_id=tournament_id, limit=CROSS_TOURNAMENT_LOOKUPS
    )
    for other, key in stored:
        found = await _label_vector(other, key, label, set_hash, db)
        if found is not None:
            return (*found, key, other)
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
    task = gate_set.task or _gate_task(tournament_id, gate_set.benchmark, gate_set, start_repo)
    set_hash = evals.question_set_sha256(plan)
    seed_key = _seed_key(tournament_id, gate_set.benchmark, set_hash)

    async def one(label: str, repo: str, revision: str) -> None:
        ledger = sharded_eval.ShardLedger(tournament_id, key, label, db)
        combined = await sharded_eval.run_sharded_grpo_eval(
            task,
            repo,
            plan,
            gate_set.records,
            seed_key=seed_key,
            resolve_revision=_pinned(revision),
            ledger=ledger,
            eval_key=key,  # a held-out IF gate's records carry extra.id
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


def tb2_task_set(seed: int) -> tuple[int, list[str], str]:
    """(draw seed, task ids, set hash) of the tournament's TB2 gate set."""
    pool = TB2_POOL()
    ids = [item.id for item in pool]
    if len(set(ids)) != len(ids):
        raise GateSetError("tb2: the task pool repeats ids")
    draw_seed = benchmark_seed(seed, TB2_BENCHMARK)
    tasks = [item.id for item in select_items(pool, bcst.TB2_TASKS, draw_seed)]
    if not tasks:
        raise GateSetError("tb2: empty task pool")
    digest = hashlib.sha256(json.dumps([tasks, bcst.TB2_RUNS_PER_TASK]).encode()).hexdigest()
    return draw_seed, tasks, digest


def _tb2_stored(rows: list[dict], label: str, set_hash: str, round_number: int) -> dict | None:
    """label's stored TB2 runs on the set: {runs, tooling, round} from this round if there, else another round's."""
    by_round: dict[int, dict[int, dict]] = {}
    for row in rows:
        details = row.get("details") or {}
        if row["hotkey"] == label and details.get("set_hash") == set_hash:
            by_round.setdefault(row["round_number"], {})[row["run_index"]] = row
    for number in sorted(by_round, key=lambda n: (n != round_number, n)):
        runs = by_round[number]
        if set(runs) >= set(range(bcst.TB2_RUNS_PER_TASK)):
            ordered = [runs[i] for i in range(bcst.TB2_RUNS_PER_TASK)]
            return {
                "runs": [list(row["item_scores"]) for row in ordered],
                "tooling": ordered[0]["details"].get("tooling"),
                "round": number,
            }
    return None


def _task_means(runs: list[list[float | None]]) -> list[float | None]:
    out = []
    for i in range(len(runs[0])):
        scored = [run[i] for run in runs if run[i] is not None]
        out.append(sum(scored) / len(scored) if scored else None)
    return out


def _tb2_row(challenger: dict, boss: dict, tasks: list[str], draw_seed: int, set_hash: str, labels: dict) -> dict | str:
    """The tb2 per-benchmark row from both models' stored runs, or the reason it fails closed."""
    if challenger["tooling"] != boss["tooling"]:
        return "the two models were run on different TB2 tooling (box, pins or agent cap)"
    c_means, b_means = _task_means(challenger["runs"]), _task_means(boss["runs"])
    kept = [i for i in range(len(tasks)) if c_means[i] is not None and b_means[i] is not None]
    if len(kept) < bcst.TB2_MIN_SCORED_FRACTION * len(tasks):
        return f"only {len(kept)} of {len(tasks)} TB2 tasks were scored for both models (infra failures)"
    c_vec, b_vec = [c_means[i] for i in kept], [b_means[i] for i in kept]
    return {
        "_vectors": (c_vec, b_vec),
        "challenger_mean": sum(c_vec) / len(kept),
        "boss_mean": sum(b_vec) / len(kept),
        "lower_bound": accuracy_gap_lower_bound(c_vec, b_vec),
        "n_items": len(kept),
        "n_tasks": len(tasks),
        "left_out": [tasks[i] for i in range(len(tasks)) if i not in set(kept)],
        "runs_per_task": bcst.TB2_RUNS_PER_TASK,
        "seed": draw_seed,
        "set_hash": set_hash,
        "tooling": challenger["tooling"],
        "challenger_model": labels["challenger"],
        "boss_model": labels["boss"],
        "boss_runs_from_round": boss["round"],
        "challenger_runs_from_round": challenger["round"],
    }


async def _tb2_evaluate(
    tournament_id: str,
    round_number: int,
    key: int,
    tasks: list[str],
    draw_seed: int,
    set_hash: str,
    models: dict[str, tuple[str, str]],
    db,
) -> None:
    """Run each missing model (label -> (repo, revision)) on the TB2 box, one after the other (the runner never shares its
    GPUs), storing one side_benchmarks row per run. A failure is counted (GATE_EVAL_ATTEMPTS) and retried next call."""
    for label, (repo, revision) in models.items():
        try:
            evaluation = await tb2_runner().evaluate(repo, revision, tasks, bcst.TB2_RUNS_PER_TASK)
            if evaluation.task_ids != tasks or len(evaluation.runs) != bcst.TB2_RUNS_PER_TASK:
                raise tb2_box.TB2BoxError("the runner returned another task list or run count")
            details = {
                "set_hash": set_hash,
                "seed": draw_seed,
                "task_ids": tasks,
                "repo": repo,
                "revision": revision,
                "tooling": evaluation.tooling,
                "median_output_tok_s": evaluation.median_tok_s(),
            }
            for run_index, scores in enumerate(evaluation.runs):
                await side_sql.insert_side_benchmark(
                    tournament_id,
                    label,
                    TB2_BENCHMARK,
                    evaluation.run_score(run_index),
                    db,
                    run_index=run_index,
                    item_scores=scores,
                    details=details,
                    round_number=round_number,
                )
        except Exception as error:  # noqa: BLE001 - counted; fails closed after GATE_EVAL_ATTEMPTS
            count = _FAILED_EVALS[(tournament_id, key, label)] = _FAILED_EVALS.get((tournament_id, key, label), 0) + 1
            logger.warning(f"Side gates {tournament_id} tb2: run of {label} failed ({count}): {error}")


async def _tb2_step(tournament_id: str, round_number: int, models: dict, seed: int, db):
    """tb2's part of one gate step: ("row", row), ("closed", reason) or ("pending", a function giving the run to await)."""
    if tb2_runner() is None:
        return "closed", (
            "no TB2 runner is configured (lium.tb2_runner_from_env: the Lium settings and CASCADE_TB2_SUITE_URL, a public "
            "URL of the TB2 task files)"
        )
    key = stages.gate_eval_key(round_number, GATE_BENCHMARK_INDEX[TB2_BENCHMARK])
    try:
        draw_seed, tasks, set_hash = tb2_task_set(seed)
    except Exception as error:  # noqa: BLE001 - fail closed
        return "closed", f"{type(error).__name__}: {error}"
    rows = await side_sql.get_side_benchmarks(tournament_id, db, benchmark=TB2_BENCHMARK)
    found, missing = {}, {}
    for role, (label, repo, revision) in models.items():
        stored = _tb2_stored(rows, label, set_hash, round_number)
        if stored is not None:
            found[role] = stored
        elif label not in missing:
            if _FAILED_EVALS.get((tournament_id, key, label), 0) >= bcst.GATE_EVAL_ATTEMPTS:
                return "closed", f"the TB2 run of {label} failed {bcst.GATE_EVAL_ATTEMPTS} times"
            missing[label] = (repo, revision)
    if missing:
        return "pending", lambda: _tb2_evaluate(tournament_id, round_number, key, tasks, draw_seed, set_hash, missing, db)
    labels = {role: label for role, (label, _, _) in models.items()}
    if "boss" not in models:  # challenger only: its runs are stored for later boss lookups
        return "row", {"n_items": len(tasks), "set_hash": set_hash, "seed": draw_seed, "challenger_model": labels["challenger"]}
    row = _tb2_row(found["challenger"], found["boss"], tasks, draw_seed, set_hash, labels)
    if isinstance(row, str):
        return "closed", row
    row["eval_key"] = key
    return "row", row


async def run_round_gates(
    tournament_id: str,
    round_number: int,
    start_repo: str | None,
    candidate_repo: str,
    config,
    benchmarks: tuple[str, ...] | None = None,
) -> GateRun | None:
    """One step of the gates of candidate_repo (the challenger) against start_repo (the boss role: the round's start
    model, or in the final's boss pass the boss reference model) on benchmarks (None: round_number's regression gates,
    round_benchmarks). None while a step ran or is still needed (call again); the GateRun once every benchmark has both
    vectors or one failed closed. Idempotent: everything is read from the database.

    On a public benchmark the boss role's vector is also looked up in other tournaments (its first stored vector on the
    same set, same label), so it is evaluated once and then reused every week; the challenger is always evaluated in
    this tournament. A reused vector whose eval-set fingerprints differ from the challenger's is evaluated again here.

    start_repo None: the challenger only (the final's week 1, no boss yet): its vectors are evaluated and stored, so a
    later week finds them as the boss's; each row holds the challenger's side only and nothing is compared."""
    db = config.psql_db
    names = list(round_benchmarks(round_number) if benchmarks is None else benchmarks)
    run = GateRun(round_number=round_number, benchmarks=names)
    if not names:
        run.per_benchmark["-"] = {"error": "the round has no gate benchmark"}
        return run
    repos = [candidate_repo] if start_repo is None else [candidate_repo, start_repo]
    try:
        revisions = await asyncio.gather(*(sharded_eval.hub_revision(repo) for repo in repos))
    except Exception as error:  # noqa: BLE001 - hub error: retried next cycle
        logger.warning(f"Side gates {tournament_id} round {round_number}: cannot resolve the revisions yet: {error}")
        return None
    models = {
        role: (model_label(repo, revision), repo, revision)
        for role, repo, revision in zip(("challenger", "boss"), repos, revisions)
    }
    seed, public_seed = tournament_gate_seed(tournament_id), public_gate_seed()

    pending: list[tuple[int, GateSet, list[list[str]], dict[str, tuple[str, str]]]] = []
    tb2_pending = []
    for name in names:
        if name not in GATE_BENCHMARK_INDEX:
            return _closed(run, name, f"{name} is not a gate benchmark")
        if name == TB2_BENCHMARK:
            kind, value = await _tb2_step(tournament_id, round_number, models, seed, db)
            if kind == "closed":
                return _closed(run, name, value)
            if kind == "pending":
                tb2_pending.append(value)
            else:
                vectors = value.pop("_vectors", None)
                if vectors is not None:
                    run.vectors[name] = vectors
                run.allowances[name] = gate_allowance(name, value["n_items"])
                run.per_benchmark[name] = value
            continue
        key = stages.gate_eval_key(round_number, GATE_BENCHMARK_INDEX[name])
        try:
            gate_set = await _round_gate_set(tournament_id, round_number, name, public_seed, config)
        except GateSetError as error:  # fail closed: a set that cannot be built does not pass
            return _closed(run, name, f"{type(error).__name__}: {error}")
        except Exception as error:  # noqa: BLE001 - an outage (bucket, content service): retried, closed after a few tries
            failures = _FAILED_BUILDS.get((tournament_id, key), 0) + 1
            _FAILED_BUILDS[(tournament_id, key)] = failures
            if failures >= bcst.GATE_EVAL_ATTEMPTS:
                return _closed(run, name, f"{type(error).__name__}: {error} ({failures} tries)")
            logger.warning(f"Side gate {name} set for {tournament_id} round {round_number} not built ({failures}): {error}")
            return None
        sets = await side_sql.get_side_eval_sets(tournament_id, key, db)
        plan = _stored_plan(sets)
        if not sets or (plan != gate_set.plan and not await side_sql.get_side_evals(tournament_id, key, db)):
            await sharded_eval.plan_sharded_eval(tournament_id, key, gate_set.question_ids, db)
            plan = gate_set.plan
        set_hash = evals.question_set_sha256(plan)

        found, missing = {}, {}
        for role, (label, repo, revision) in models.items():
            vector = await _find_vector(tournament_id, round_number, name, label, set_hash, db, other_tournaments=role == "boss")
            if vector is not None:
                found[role] = vector
            elif label not in missing:
                if _FAILED_EVALS.get((tournament_id, key, label), 0) >= bcst.GATE_EVAL_ATTEMPTS:
                    return _closed(run, name, f"the eval of {label} failed {bcst.GATE_EVAL_ATTEMPTS} times")
                missing[label] = (repo, revision)
        reused = found.get("boss")
        if (
            reused is not None and "challenger" in found and reused[3] != tournament_id and found["challenger"][1] != reused[1]
        ):  # a stored boss vector from another eval set (e.g. another chat template): the boss is evaluated here once
            label, repo, revision = models["boss"]
            if _FAILED_EVALS.get((tournament_id, key, label), 0) >= bcst.GATE_EVAL_ATTEMPTS:
                return _closed(run, name, f"the eval of {label} failed {bcst.GATE_EVAL_ATTEMPTS} times")
            missing[label] = (repo, revision)
        if missing:
            pending.append((key, gate_set, plan, missing))
            continue

        if "boss" not in models:  # challenger only: stored, nothing to compare
            challenger, _, c_key, _ = found["challenger"]
            run.per_benchmark[name] = {
                "n_items": len(challenger),
                "seed": gate_set.seed,
                "set_hash": set_hash,
                "eval_key": key,
                "challenger_model": models["challenger"][0],
                "challenger_vector_from_key": c_key,
            }
            continue
        (challenger, c_prints, c_key, _), (boss, b_prints, b_key, b_tournament) = found["challenger"], found["boss"]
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
            "boss_vector_from_tournament": b_tournament,
            "challenger_vector_from_key": c_key,
        }
        run.vectors[name] = (list(challenger), list(boss))
        if gate_set.split is not None:
            run.per_benchmark[name]["split"] = gate_set.split
    if pending or tb2_pending:  # one step: every missing eval of every benchmark at once (shards wait for eval GPUs)
        await asyncio.gather(
            *(_evaluate(tournament_id, *work, start_repo or candidate_repo, db) for work in pending),
            *(start() for start in tb2_pending),
        )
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

    if not round_benchmarks(round_number):  # an ungated round: no pods, the candidate is not stopped
        return GateOutcome(passed=True, gates={"status": "none", "note": "round has no gates"}, ran=False)
    run = await run_round_gates(tournament_id, round_number, start_model_repo, candidate_repo, config)
    if run is None:
        return None
    verdict = no_regression_rule(run.per_benchmark, run.allowances, benchmarks=tuple(run.benchmarks))
    if run.failed is not None:
        verdict = verdict.model_copy(update={"passed": False, "reason": run.closed_reason()})
    logger.info(f"Side gates {tournament_id} round {round_number} of {hotkey[:8]}: {verdict.reason}")
    return GateOutcome(passed=verdict.passed, gates={"rule": "no_regression", **gate_record(run, verdict.model_dump())})


def crown_head_to_head(benchmark: str, challenger: list[float], boss: list[float]) -> HeadToHead:
    """One crown benchmark decided as the main tournaments decide an absolutely scored GRPO task (crown.grpo_head_to_head):
    the per-item scores (each the mean over the item's samples) paired item by item under thresholds.PASS_RATE_RULE on
    1 - score, and with the sides swapped when the challenger did not win."""
    c_losses, b_losses = [1.0 - value for value in challenger], [1.0 - value for value in boss]
    paired = compare_paired_losses(b_losses, c_losses, rule=PASS_RATE_RULE) if challenger and boss else None
    boss_takes = False
    if paired is not None and paired.n_examples and not paired.challenger_won and not paired.is_draw:
        boss_takes = compare_paired_losses_swapped(b_losses, c_losses, rule=PASS_RATE_RULE).challenger_won
    c_mean = sum(challenger) / len(challenger) if challenger else None
    b_mean = sum(boss) / len(boss) if boss else None
    return grpo_head_to_head(benchmark, benchmark, b_mean, c_mean, paired, boss_takes)


def crown_rule(run: GateRun) -> tuple[CrownVerdict, list[HeadToHead], dict[str, str]]:
    """The crown over run's benchmarks (crown.crown_verdict on one crown_head_to_head per benchmark), the main tournaments'
    rule over all CROWN_TASKS crown benchmarks (boss_benchmarks: the seven): at most CROWN_MAX_NON_WINS non-wins, none
    beyond the larger allowance and, with two, one within the smaller. Returns (verdict, head_to_heads, missing).

    Fail closed: a crown benchmark without a result for both models (an error row: it failed closed or was not run; an empty
    vector; vectors of different lengths) is not a head-to-head and never counts for the challenger: it is listed in
    missing (benchmark -> why) and the verdict is not crowned, so the boss holds. crown_verdict alone would count an
    undecided task as a win; here the verdict is crowned only with exactly CROWN_TASKS head-to-heads (verdict.crowned).
    "beyond" stays what grpo_head_to_head makes it (the boss takes the paired test, or an unpaired deficit past its
    allowance)."""
    results, missing = [], {}
    for name in run.benchmarks:
        challenger, boss = run.vectors.get(name, ([], []))
        if challenger and boss and len(challenger) == len(boss):
            results.append(crown_head_to_head(name, challenger, boss))
        elif name in run.vectors:
            missing[name] = f"incomplete result ({len(challenger)} challenger and {len(boss)} boss items)"
        else:
            missing[name] = (run.per_benchmark.get(name) or {}).get("error") or "no result"
    verdict = crown_verdict(results)
    if missing:
        named = ", ".join(f"{name} ({why})" for name, why in missing.items())
        reason = f"no result on {named}: a crown benchmark without a result rules the crown out"
        verdict = verdict.model_copy(update={"crowned_if_complete": False, "reason": reason})
    elif verdict.decided != t_cst.CROWN_TASKS and verdict.crowned_if_complete:
        reason = f"{verdict.decided} crown benchmarks decided, the crown rule is over exactly {t_cst.CROWN_TASKS}"
        verdict = verdict.model_copy(update={"crowned_if_complete": False, "reason": reason})
    return verdict, results, missing


def crown_record(verdict: CrownVerdict, results: list[HeadToHead], missing: dict[str, str] | None = None) -> dict:
    """The crown as stored and published: per benchmark its outcome, the challenger's improvement over the boss (points of
    score), the deficit and the reason; never a model's own score. A benchmark in missing (crown_rule) has outcome
    CROWN_NOT_RUN and no improvement."""
    per_benchmark = {
        result.label: {
            "outcome": result.outcome.value,
            "improvement": result.improvement,
            "deficit": result.deficit,
            "reason": result.reason,
        }
        for result in results
    }
    for name, why in (missing or {}).items():
        per_benchmark[name] = {"outcome": CROWN_NOT_RUN, "improvement": None, "deficit": None, "reason": why}
    return {
        "crowned": verdict.crowned,
        "reason": verdict.reason,
        "non_wins": verdict.non_wins,
        "benchmarks": per_benchmark,
    }

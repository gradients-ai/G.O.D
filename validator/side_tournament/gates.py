"""The side tournament's benchmark gates on the GRPO eval path (build plan C7).

Score terms (WanderingWeights, 2027-01-02; score_terms.py, round_terms.py): a round's score is its stage's test score plus
fixed weights times held-out accuracies, and the benchmarks here supply those accuracies: R1 mcq_term; R2 heldout:if; the
final heldout:if and heldout:maths (the maths pool's gate_final split, graded by the maths stage's reward function). Each
model's accuracy on a term is run_round_gates with no reference (start_repo None: the challenger only, its mean is the
row's challenger_mean). No stage keeps a pass/fail regression check.

Crown benchmarks (the final only): a finalist runs StageSpec.boss_benchmarks
(boss_benchmarks: ifeval, maths, beyond_aime, lcb, mmlu_pro, ifbench (the 7th, decided 2027-01-02) and tb2
(GATE_TB2_ENABLED, on): seven) against the boss reference model (final.boss_reference_repo), decided by crown_rule:
the main tournaments' crown rule (validator/tournament/crown.py), one absolutely scored head-to-head per benchmark. The
boss's vector on each is its first stored measurement on that set, from any tournament (see Storage), so it is not
evaluated again; only the finalist is. A week with no boss model (week 1) runs the challenger alone (start_repo None), so
its vectors are stored and found as the boss's once it holds the crown. The final also runs run_round_gates on its two
held-out terms with the final's start model as the reference: the challenger's uplift over it (challenger_mean -
boss_mean) is what final.crown_mismatch reads.

Code grading: lcb is graded by code_tests like the code pool. A gate eval goes through the same path as the final's code
pool eval (sharded_eval.run_sharded_grpo_eval, run_evaluation_basilica_grpo_absolute), which splits any task graded by
code_tests: the GPU pod only generates, and the configured code grader (validator/evaluation/code_grader.py,
SIDE_CODE_GRADER_BACKEND, the rented CPU box) grades. No grader configured: the lcb eval is an evaluation error, retried and
then failed closed.

Held-out sets ("heldout:<stage>", WanderingWeights, 2027-01-01: "not on the actual benchmark, but from the test set",
"also not in R1"): the set is the stage's pool split for this round (stages.gate_split_name: gate_r2 in round 2,
gate_final in the final), drawn with the pool and, like every pool question, never in a train file or a round's test
set. Its records are cut from the stage's pinned question set exactly as that stage's round task's test records are
(HELDOUT_RECORDS: driver.load_stage_records), graded by the stage's own reward function (StageSpec.reward_function)
and evaluated through the stage's round task (its prompt, extra and system prompt columns). A round can only read an
earlier stage.

Round 1's MCQ items (MCQ_TERM, build_mcq_term_set, decided 2027-01-02): MCQ_TERM_MMLU_PRO items of MMLU-Pro's pinned
test split (none of them in the crown's fixed mmlu_pro set) and MCQ_TERM_HARD items of the harder source
MCQ_TERM_HARD_SOURCE (supergpqa: SuperGPQA's hard items, supergpqa.draw_items, the pinned local file; or gpqa: GPQA
extended, gpqa.load_items), drawn each tournament; a harder-source item whose question text is an MMLU-Pro question's is
never drawn. Half of each source is ruled (1 or 2 format rules from answer_item_rules, graded by answer_rules_reward:
letter right and every rule held 1, letter right only TERM_ANSWER_ONLY, else 0), half plain (the MMLU-Pro prompt and
grader, letter right 1). GPQA's options are shuffled per item and week (its file stores the correct one first);
SuperGPQA and MMLU-Pro keep their own order. The items count in round 1's score one question each beside the IF test's
(score_terms.R1_TERMS, a pooled term). The draw seed is
term_draw_seed of the IF stage's pool seed (made after the last reveal, secret until the tournament is completed, then
published with the pool seeds), so nobody knows the items, which are ruled, their rules or the option order before the
round, and anyone can recompute them afterwards. Its row records the seed, the set hash (the drawn ids' shard plan, whose
ids are stored in side_eval_sets), the crown set's hash it excludes, records_hash (the items, rules and option order) and
cells (mean and n of each source x plain/ruled cell). Like a held-out set it is the tournament's own (tournament_own_set):
no vector is reused from another tournament. A source file that cannot be loaded holds the term (retried, then parked),
never a 0. The MMLU-Pro-only term (MMLU_PRO_TERM, build_mmlu_pro_term_set: MMLU_PRO_QUESTIONS items) is kept so it can
be swapped back into score_terms.R1_TERMS.

The rule-cost audit (RULE_COST, build_rule_cost_set, the paired-rules design of 2027-01-02): after round 1 is published,
its winner answers each ruled item of round 1 (the MCQ term's 225 ruled items, mcq_draw with the week's seed, and round 1's
checkable IF test questions, _r1_checkable) twice, plain and ruled (the ruled copy with answer_only RULE_COST_ANSWER_ONLY,
so its mean is the answer rate under the rules), in one eval set of its own under gate_key(1, RULE_COST), the
tournament's own. Its row carries rule_cost_record (P - A overall and per part). Information only: it is not a score term
(round_terms.run_rule_cost_step stores it, park False: a failure closes it and it is stored as missing; the driver never
waits on it).

TB2 (build plan C8) has no GRPO eval path: it runs on a rented GPU box through tb2_runner (TB2_RUNNER when set, else the
validator's Lium TB2 runner, lium.LiumTB2Runner: one Lium rental per model; without either TB2 has no result). Its set is a
seeded draw of TB2_TASKS tasks from tb2_box.load_pool (benchmark_seed of the tournament's gate seed, tournament_gate_seed:
tb2's set stays per tournament), each run TB2_RUNS_PER_TASK times per model. A model's runs are stored in side_benchmarks
(round_number, hotkey = the model label, one row per run, item_scores per task with None for an infra failure, details:
set hash, task ids, tooling, the node) and reused from any round of the tournament with the same set hash and label (never
from another tournament: the set is the tournament's own and the box's tooling may differ week to week). So the boss is
run on TB2 in every final it defends, and a challenger-only run (week 1: no boss) skips TB2 (its runs would never be
used). Per task the score is the resolved rate over its scored runs; a task not scored for either model is left out for
both, and fewer than TB2_MIN_SCORED_FRACTION of the tasks scored, or two models run on different tooling (box GPU type,
pins, agent cap), gives no result.

TB2 verification (a runner with verify, lium.LiumTB2Runner): the node that ran a model's TB2 reports its rewards, and its
host may be a miner. Once a model's runs are stored, TB2_VERIFY_TASKS of its tasks, drawn here at random (SystemRandom)
after the runs came back and never told to the node, are run again TB2_VERIFY_RUNS times on a second, independently rented
node (another executor and host). tb2_slice_agrees compares the per-task resolved rates of the two nodes; a disagreement
beyond TB2_VERIFY_MIN_TOLERANCE / TB2_VERIFY_Z holds that model's TB2 (status row TB2_VERIFY_BENCHMARK, held) for a person.

Gate sets (build_gate_set): one seeded draw per public benchmark, the same in every tournament (public_gate_seed, a fixed
seed of GATE_SET_VERSION; benchmark_seed per benchmark), so every round, model and week sees the same items and set hash
of a benchmark. Items come from the ops/tools/benchmarks loaders (GATE_LOADERS) and are written as GRPO eval records
(prompt + extra_data JSON, extra_data carrying the question id under task_id) with the reward function that grades them:
if_checks (IFEval, without the minimum-content check), ifbench_checks (IFBench), code_tests (LiveCodeBench), math_answer
(maths: AIME 2026, HMMT Feb 2026, HMMT Nov 2025; BeyondAIME),
mmlu_pro_reward (MMLU-Pro).

Storage: a round's gate set of a benchmark is an eval set under stages.gate_eval_key(round, GATE_BENCHMARK_INDEX[name]) in
side_eval_sets / side_evals / side_eval_shards, one shard per set (each set is at most 500 items). Models are stored under
a label "gate:<repo>@<hub revision>" in the hotkey column, so a vector is always tied to one revision. A model's vector
on a set is reused from any gate key of the tournament holding the same benchmark's set with the same hash and the same
label: round n's winner is round n+1's start model, so its vectors on a public benchmark both rounds read
are not evaluated again (a held-out set is another split each round, so it is never reused across rounds). On a public
benchmark the boss role's vector is then looked up in other tournaments too (side_sql.get_first_side_eval_keys: its
earliest stored eval with that label and set hash, at most CROSS_TOURNAMENT_LOOKUPS tried). Every gate eval of a public
set uses one sampling seed key (benchmark, set hash), with no tournament in it, so a vector reused from any tournament is
the one a new eval would give; a held-out set's key is (tournament, benchmark, set hash). A reused vector whose eval-set
fingerprints differ from the challenger's (the fingerprint includes the original model's chat template) is not paired:
the boss is evaluated again in this tournament.

run_round_gates is idempotent and does one step per call: it plans the missing sets and starts, as background runs
(benchmark_jobs: the step never waits on one), every missing eval of every model, and returns None until every set holds
both vectors. A failed eval or run is counted in the database (attempt rows, side_sql.get_side_gate_attempts: a restart
keeps the count) and retried after a backoff (retry_delay_s). What happens when a benchmark cannot give a result depends on
the caller:
- park False (the week-1 challenger-only run of the crown benchmarks): it FAILS CLOSED. A benchmark with no GRPO
  gate, a set that cannot be built, or a model whose eval failed GATE_EVAL_ATTEMPTS times gives that benchmark an error row
  (the benchmarks not reached are marked not run).
- park True (the score terms of every round, and the final from week 2: its uplift run and the crown): a missing result
  never decides anything, for either side. The benchmark is retried with backoff; the operators are alerted
  (alert_operators: the log and the validator's webhook) once its eval failed GATE_EVAL_ATTEMPTS times; after
  GATE_PARK_AFTER failures, or on a condition no retry mends (no runner, different fingerprints or tooling, a held TB2
  verification), it is parked: no run, an alert, and run_round_gates keeps returning None. The round or the final waits
  until the result exists or an operator decides (ops/tools/side_tournament/final_operator.py retry, conclude or fail for
  the final; terms-retry or terms-drop for a round's score terms).
- charge_repo (the score terms, with park True): a failure the evaluator charges to the model itself (is_repo_fault:
  RepoEvaluationFailed, e.g. no model, an adapter, weights that are not full or not finite) is counted on its own attempt
  row (<label>#repo), never parked; after GATE_EVAL_ATTEMPTS of them the benchmark's row is an error with repo_fault True
  (the term then has no result and counts 0). Every other failure is ours and holds as park mode does.
A hub error resolving a revision is retried.
"""

import asyncio
import functools
import hashlib
import json
import math
import os
import random
import uuid
from collections.abc import Awaitable
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from datetime import timedelta
from datetime import timezone

from pydantic import BaseModel
from pydantic import Field

import validator.db.sql.side_tournament as side_sql
import validator.tournament.constants as t_cst
from core.logging import get_logger
from core.models.reward_models import RewardFunction
from ops.tools.benchmarks import constants as bcst
from ops.tools.benchmarks import gpqa
from ops.tools.benchmarks import ifbench
from ops.tools.benchmarks import ifeval
from ops.tools.benchmarks import lcb
from ops.tools.benchmarks import maths
from ops.tools.benchmarks import mmlu_pro
from ops.tools.benchmarks import supergpqa
from ops.tools.benchmarks import tb2_box
from ops.tools.benchmarks.common import BenchmarkItem
from ops.tools.benchmarks.common import benchmark_seed
from ops.tools.benchmarks.common import select_items
from ops.tools.side_tournament import answer_item_rules
from validator.evaluation.errors import RepoEvaluationFailed
from validator.side_tournament import benchmark_jobs
from validator.side_tournament import evals
from validator.side_tournament import sharded_eval
from validator.side_tournament import stage_rules
from validator.side_tournament import stages
from validator.side_tournament.advance import accuracy_gap_lower_bound
from validator.side_tournament.score_terms import MCQ_TERM
from validator.side_tournament.score_terms import MMLU_PRO_TERM
from validator.tasks.datasets.constants import STANDARD_GRPO_EXTRA_COLUMN
from validator.tasks.datasets.constants import STANDARD_GRPO_PROMPT_COLUMN
from validator.tasks.models import GrpoRawTask
from validator.tasks.rewards.answer_rules import answer_rules_reward_function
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
# The round 1 winner's rule-cost audit (build_rule_cost_set): information only, never a score term, never a cut.
RULE_COST = "rule_cost"
# The answer-only credit of the audit's ruled copies: right answer with a rule broken scores this, so an item's mean is its
# answer rate under the rules to within 1 - RULE_COST_ANSWER_ONLY (the round's own 0.5 / 0.25 would hide it).
RULE_COST_ANSWER_ONLY = 0.9999
CHECKABLE_PART = "checkable"  # the audit's (and the calibration's) part of the checkable IF questions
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
    MMLU_PRO_TERM: 9,
    MCQ_TERM: 10,
    RULE_COST: 11,
    **{f"{HELDOUT_PREFIX}{stage}": index for stage, index in stages.HELDOUT_GATE_INDEX.items()},
}
GATE_LABEL_PREFIX = "gate:"
GATE_SEED_KEY = "side-gates"
# The original model of every gate and crown eval (its tokenizer renders the prompts, its chat template and stop tokens are
# used): the pinned base model, as the round tasks' (stage_task). Never a round's start model or the boss: those are
# miner-trained repos, and a chat template is code that could add text to chosen prompts.
GATE_ORIGINAL_MODEL = t_cst.AFFINE_GRPO_MODEL_ID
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
    "maths": maths.load_maths_items,
    "beyond_aime": maths.load_beyond_aime_items,
    "mmlu_pro": mmlu_pro.load_items,
    "ifbench": ifbench.load_items,
    "gpqa": gpqa.load_items,  # an MCQ source only (no gate of its own)
    "supergpqa": supergpqa.load_items,  # an MCQ source only (no gate of its own); every item, the draw keeps the hard ones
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
    MMLU_PRO_TERM: mmlu_pro.mmlu_pro_reward_function,
    MCQ_TERM: answer_rules_reward_function,
    RULE_COST: answer_rules_reward_function,
}
# The stage whose pool seed seeds the MCQ (and MMLU-Pro) term's draw (round 1's stage: drawn before round 1 starts).
TERM_DRAW_STAGE = "if"


# The TB2 box runner the gates use when GATE_TB2_ENABLED (tb2_box.TB2BoxRunner or anything with its evaluate). None: the
# validator's Lium TB2 runner (lium.tb2_runner_from_env), and without one tb2 fails closed. Tests replace it with a runner
# on a fake box.
TB2_RUNNER = None


def tb2_runner(db=None):
    """TB2_RUNNER, else the Lium TB2 runner of the validator's settings (its rental records in db), else None (tb2 fails
    closed)."""
    if TB2_RUNNER is not None:
        return TB2_RUNNER
    from validator.side_tournament import lium  # lium imports this module

    return lium.tb2_runner_from_env(db=db)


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
    if benchmark in ("mmlu_pro", MMLU_PRO_TERM):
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
    excluded_set_hash: str | None = None  # MMLU_PRO_TERM, MCQ_TERM: the hash of the crown's mmlu_pro set it draws none of
    records_hash: str | None = None  # MCQ_TERM: mcq_records_hash of its records (items, rules, option order)
    cells: dict[str, str] | None = None  # MCQ_TERM: question id -> its cell ("<source>:plain" / "<source>:ruled")
    tail_ids: frozenset[str] = frozenset()  # MCQ_TERM: the ruled items whose primary rule is from the tail
    rule_cost_pairs: dict[str, tuple[str, str, str]] | None = None  # RULE_COST: question id -> (item id, part, side)
    ruled_ids: frozenset[str] | None = None  # a held-out set of a stage with a ruled share: its ruled questions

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
    return GateSet(benchmark, draw_seed, [item.id for item in items], _records(benchmark, items), GATE_REWARDS[benchmark]())


def _records(benchmark: str, items: list[BenchmarkItem]) -> list[dict]:
    return [
        {
            STANDARD_GRPO_PROMPT_COLUMN: item.prompt,
            STANDARD_GRPO_EXTRA_COLUMN: json.dumps(_extra(benchmark, item), ensure_ascii=False),
        }
        for item in items
    ]


def term_draw_seed(stage_seed: str) -> int:
    """The MMLU-Pro term's draw seed from the IF stage's stored pool seed (hex text)."""
    base = int.from_bytes(hashlib.sha256(f"{GATE_SEED_KEY}:{stage_seed}".encode()).digest()[:8], "big")
    return benchmark_seed(base, MMLU_PRO_TERM)


def build_mmlu_pro_term_set(stage_seed: str, loaders: dict[str, ItemLoader] | None = None) -> GateSet:
    """Round 1's MMLU-Pro term set: a draw of MMLU_PRO_QUESTIONS items (select_items with term_draw_seed(stage_seed)) from
    the MMLU-Pro pool without the crown's fixed mmlu_pro set (build_gate_set at public_gate_seed), so the two never share
    an item. Raises GateSetError when the pool repeats ids or is too small for a full draw."""
    loaders = GATE_LOADERS if loaders is None else loaders
    size = GATE_SIZES["mmlu_pro"]
    rest, crown_hash = _mmlu_pro_outside_crown(loaders["mmlu_pro"](), MMLU_PRO_TERM, size)
    draw_seed = term_draw_seed(stage_seed)
    items = select_items(rest, size, draw_seed)
    question_ids = [item.id for item in items]
    return GateSet(
        MMLU_PRO_TERM, draw_seed, question_ids, _records(MMLU_PRO_TERM, items), GATE_REWARDS[MMLU_PRO_TERM](),
        excluded_set_hash=crown_hash,
    )  # fmt: skip


MCQ_KINDS = ("plain", "ruled")


def mcq_sources(hard_source: str | None = None) -> tuple[str, str]:
    """The MCQ items' two sources: MMLU-Pro and the harder one (bcst.MCQ_TERM_HARD_SOURCE unless given)."""
    hard = bcst.MCQ_TERM_HARD_SOURCE if hard_source is None else hard_source
    if hard not in bcst.MCQ_TERM_HARD_SOURCES:
        raise GateSetError(f"{MCQ_TERM}: unknown harder source {hard!r} (one of {bcst.MCQ_TERM_HARD_SOURCES})")
    return ("mmlu_pro", hard)


def mcq_cell_names(hard_source: str | None = None) -> tuple[str, ...]:
    return tuple(f"{source}:{kind}" for source in mcq_sources(hard_source) for kind in MCQ_KINDS)


def _mmlu_pro_outside_crown(pool: list[BenchmarkItem], what: str, size: int) -> tuple[list[BenchmarkItem], str]:
    """(the MMLU-Pro pool without the crown's fixed mmlu_pro set, that set's hash); GateSetError when the pool repeats
    ids or fewer than size items are left. Left out by id and by question text (supergpqa.question_key: MMLU-Pro repeats
    some questions under other ids), and one item kept per question text (the first in pool order)."""
    ids = [item.id for item in pool]
    if len(set(ids)) != len(ids):
        raise GateSetError(f"{what}: the MMLU-Pro item pool repeats ids")
    crown = select_items(pool, GATE_SIZES["mmlu_pro"], benchmark_seed(public_gate_seed(), "mmlu_pro"))
    taken = {item.id for item in crown}
    seen = {supergpqa.question_key(item.data["question"]) for item in crown}
    rest = []
    for item in pool:
        key = supergpqa.question_key(item.data["question"])
        if item.id not in taken and key not in seen:
            seen.add(key)
            rest.append(item)
    if len(rest) < size:
        raise GateSetError(f"{what}: {len(rest)} MMLU-Pro items outside the crown set, fewer than {size}")
    return rest, evals.question_set_sha256(evals.split_into_shards([item.id for item in crown]))


def mcq_records_hash(entries: list[dict]) -> str:
    """sha256 of the canonical JSON of the MCQ term's records (per item, in question order: id, source, rule ids,
    kwargs, option order): the set hash pins the ids only, this pins the rules and the option order too."""
    return hashlib.sha256(json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _mcq_item(item: BenchmarkItem, source: str, ruled: bool, base: int) -> tuple[dict, dict, bool]:
    """(record, records_hash entry, tail) of one MCQ term item. GPQA's options in a seeded order of (base, item id) (the
    gold letter follows the correct option); MMLU-Pro and SuperGPQA keep their order. A plain item is asked exactly as the
    benchmark asks (mmlu_pro.format_prompt, graded as mmlu_pro_reward grades it). A ruled item's rules are drawn from its
    question and options (never its gold) with the rng (base, "rules", item id); its prompt is the same question and options block
    followed by the rule sentences (which say how to state the answer) in place of the benchmark's closing sentence."""
    data = item.data
    options = [str(o) for o in data["options"]]
    order = list(range(len(options)))
    if source == "gpqa":
        random.Random(f"{base}:options:{item.id}").shuffle(order)
    shown = [options[i] for i in order]
    gold = mmlu_pro.LETTERS[order.index(mmlu_pro.LETTERS.index(data["answer"]))]
    prompt = mmlu_pro.format_prompt(data["question"], shown, data.get("category"))
    extra = {"task_id": item.id, "id": item.id, "benchmark": MCQ_TERM, "source": source, "answer": gold,
             "n_options": len(shown)}  # fmt: skip
    ids: list[str] = []
    kwargs_list: list[dict] = []
    tail = False
    if ruled:
        stem = str(data["question"]).strip()
        draw = answer_item_rules.draw_rules(stem, shown, random.Random(f"{base}:rules:{item.id}"), answer_item_rules.LETTER)
        ids, kwargs_list, tail = list(draw.ids), [dict(k) for k in draw.kwargs], draw.tail
        block = prompt[: -len(mmlu_pro.PROMPT_SUFFIX)]
        prompt = block + "\n\n" + " ".join(draw.sentences)
        extra.update(answer_item_rules.row_extra(answer_item_rules.LETTER, stem, shown, draw, answer_item_rules.TERM_ANSWER_ONLY))
    record = {
        STANDARD_GRPO_PROMPT_COLUMN: prompt,
        STANDARD_GRPO_EXTRA_COLUMN: json.dumps(extra, ensure_ascii=False),
    }
    entry = {"id": item.id, "source": source, "instruction_ids": ids, "kwargs": kwargs_list, "option_order": order}
    return record, entry, tail


def _hard_pool(source: str, items: list[BenchmarkItem], mmlu_pro_pool: list[BenchmarkItem]) -> list[BenchmarkItem]:
    """The harder source's drawable items: SuperGPQA's hard ones (supergpqa.draw_items), GPQA's all; without any whose
    question text (supergpqa.question_key) is an MMLU-Pro question's (the crown's set and the week's draw among them)."""
    avoid = {supergpqa.question_key(item.data["question"]) for item in mmlu_pro_pool}
    if source == "supergpqa":
        return supergpqa.draw_items(items, avoid)
    return [item for item in items if supergpqa.question_key(item.data["question"]) not in avoid]


def mcq_draw(
    base: int, loaders: dict[str, ItemLoader] | None = None, hard_source: str | None = None
) -> tuple[list[tuple[BenchmarkItem, str, bool]], str]:
    """(the drawn items as (item, source, ruled) in their seeded order, the crown mmlu_pro set's hash) of the MCQ draw
    from base (build_mcq_term_set's steps, each with its own benchmark_seed(base, name)). The rule-cost audit
    (build_rule_cost_set) and the calibration tool (ops/tools/side_tournament/rule_cost_calibration.py) draw the same."""
    loaders = GATE_LOADERS if loaders is None else loaders
    sources = mcq_sources(hard_source)
    hard = sources[1]
    sizes = {"mmlu_pro": bcst.MCQ_TERM_MMLU_PRO, hard: bcst.MCQ_TERM_HARD}
    mmlu_pro_pool = loaders["mmlu_pro"]()
    rest, crown_hash = _mmlu_pro_outside_crown(mmlu_pro_pool, MCQ_TERM, sizes["mmlu_pro"])
    hard_items = loaders[hard]()
    if len({item.id for item in hard_items}) != len(hard_items):
        raise GateSetError(f"{MCQ_TERM}: the {hard} item pool repeats ids")
    hard_pool = _hard_pool(hard, hard_items, mmlu_pro_pool)
    if len(hard_pool) < sizes[hard]:
        raise GateSetError(f"{MCQ_TERM}: {len(hard_pool)} drawable {hard} items, fewer than {sizes[hard]}")
    pools = {"mmlu_pro": rest, hard: hard_pool}
    chosen: list[tuple[BenchmarkItem, str, bool]] = []
    for source in sources:
        drawn = select_items(pools[source], sizes[source], benchmark_seed(base, source))
        ruled = {item.id for item in select_items(drawn, sizes[source] // 2, benchmark_seed(base, f"ruled:{source}"))}
        chosen += [(item, source, item.id in ruled) for item in drawn]
    random.Random(f"{base}:order").shuffle(chosen)
    return chosen, crown_hash


def build_mcq_term_set(stage_seed: str, loaders: dict[str, ItemLoader] | None = None, hard_source: str | None = None) -> GateSet:
    """Round 1's MCQ item set from base = term_draw_seed(stage_seed), each step with its own benchmark_seed(base, name):
    MCQ_TERM_MMLU_PRO MMLU-Pro items outside the crown's mmlu_pro set and MCQ_TERM_HARD items of the harder source
    (hard_source, default bcst.MCQ_TERM_HARD_SOURCE; _hard_pool) (select_items), half of each source ruled (a seeded
    sample), the rules and GPQA's option order seeded per item (_mcq_item); the items in a seeded order (mcq_draw). Raises
    GateSetError when a pool repeats ids or is too small; a source file that cannot be loaded raises
    gpqa.GpqaUnavailableError or supergpqa.SuperGpqaUnavailableError (the term is held, never 0)."""
    hard = mcq_sources(hard_source)[1]
    base = term_draw_seed(stage_seed)
    chosen, crown_hash = mcq_draw(base, loaders, hard_source)
    records, entries, cells, tails = [], [], {}, set()
    for item, source, ruled in chosen:
        record, entry, tail = _mcq_item(item, source, ruled, base)
        records.append(record)
        entries.append(entry)
        cells[item.id] = f"{source}:{'ruled' if ruled else 'plain'}"
        if tail:
            tails.add(item.id)
    question_ids = [item.id for item, _, _ in chosen]
    if len(set(question_ids)) != len(question_ids):
        raise GateSetError(f"{MCQ_TERM}: an MMLU-Pro and a {hard} item share an id")
    return GateSet(
        MCQ_TERM, base, question_ids, records, GATE_REWARDS[MCQ_TERM](), excluded_set_hash=crown_hash,
        records_hash=mcq_records_hash(entries), cells=cells, tail_ids=frozenset(tails),
    )  # fmt: skip


def mcq_cells(
    question_ids: list[str], vector: list[float], cells: dict[str, str], tail_ids: frozenset[str] = frozenset()
) -> dict:
    """The MCQ term's parts from a vector in question_ids' order: {cell: {"mean", "n"}} for each source x kind cell of the
    sources the cells name (MMLU-Pro and the harder one) plus plain_mean,
    ruled_mean and tail_mean / tail_n (the ruled items with a tail primary rule: the out-of-distribution number, read on
    its own). GateSetError when the vector, the ids and the cells do not line up."""
    if len(question_ids) != len(vector) or set(question_ids) != set(cells):
        raise GateSetError(f"{MCQ_TERM}: the stored vector ({len(vector)}) does not line up with the set's cells")
    out: dict = {}
    named = {cell.partition(":")[0] for cell in cells.values()}
    hard = next((source for source in bcst.MCQ_TERM_HARD_SOURCES if source in named), None)
    for name in mcq_cell_names(hard):
        values = [value for qid, value in zip(question_ids, vector) if cells[qid] == name]
        out[name] = {"mean": sum(values) / len(values) if values else None, "n": len(values)}
    for kind in ("plain", "ruled"):
        values = [value for qid, value in zip(question_ids, vector) if cells[qid].endswith(":" + kind)]
        out[f"{kind}_mean"] = sum(values) / len(values) if values else None
    values = [value for qid, value in zip(question_ids, vector) if qid in tail_ids]
    out["tail_mean"], out["tail_n"] = (sum(values) / len(values) if values else None), len(values)
    return out


def plain_checkable_prompt(stem: str) -> str:
    """A checkable IF question asked without rules: its base prompt (extra.stem) and the plain answer sentence, the one a
    ruled row without a JSON or ANSWER: rule opens its sentences with (answer_item_rules.NUMBER_SENTENCE)."""
    return str(stem).rstrip() + "\n\n" + answer_item_rules.NUMBER_SENTENCE


def plain_checkable_extra(extra: dict) -> dict:
    """The extra of a checkable IF question asked without rules: the answer and its kind only, so answer_rules_reward
    grades the number alone (right 1, else 0)."""
    return {"answer": extra["answer"], "answer_kind": answer_item_rules.NUMBER}


def _pair_record(prompt: str, extra: dict, qid: str, side: str, part: str) -> dict:
    out = {**extra, "task_id": f"{qid}:{side}", "id": f"{qid}:{side}", "benchmark": RULE_COST, "pair": qid, "part": part}
    if side == "ruled":
        out["answer_only"] = RULE_COST_ANSWER_ONLY
    return {STANDARD_GRPO_PROMPT_COLUMN: prompt, STANDARD_GRPO_EXTRA_COLUMN: json.dumps(out, ensure_ascii=False)}


def build_rule_cost_set(
    stage_seed: str,
    checkable: list[tuple[str, str, dict]],
    loaders: dict[str, ItemLoader] | None = None,
    hard_source: str | None = None,
) -> GateSet:
    """The round 1 winner's rule-cost audit set (RULE_COST): each ruled item of round 1 asked both ways, side by side.
    The MCQ term's ruled items (mcq_draw of term_draw_seed(stage_seed), the same items, rules and option order as the
    week's build_mcq_term_set) and round 1's checkable IF test questions (checkable: (id, prompt, extra) as the IF set holds
    them). Per item two records, ids "<id>:plain" and "<id>:ruled": the plain copy (an MCQ item as the benchmark asks it,
    _mcq_item ruled False; a checkable question as plain_checkable_prompt / plain_checkable_extra) and the ruled item again
    with answer_only RULE_COST_ANSWER_ONLY, so its mean is the answer rate under the rules (within 1 -
    RULE_COST_ANSWER_ONLY). The ruled copy is asked again because round 1's stored vector cannot give the answer rate (its
    0.5 is two full passes or four answer-only). Graded by answer_rules_reward. GateSetError for a checkable row that is
    not a ruled number question with its stem."""
    base = term_draw_seed(stage_seed)
    chosen, crown_hash = mcq_draw(base, loaders, hard_source)
    records, entries, ids = [], [], []
    pairs: dict[str, tuple[str, str, str]] = {}

    def add(qid: str, part: str, plain: tuple[str, dict], ruled: tuple[str, dict]) -> None:
        for side, (prompt, extra) in (("plain", plain), ("ruled", ruled)):
            records.append(_pair_record(prompt, extra, qid, side, part))
            ids.append(f"{qid}:{side}")
            pairs[f"{qid}:{side}"] = (qid, part, side)
        entries.append({"id": qid, "part": part, "instruction_ids": ruled[1].get("instruction_ids"),
                        "kwargs": ruled[1].get("kwargs")})  # fmt: skip

    for item, source, ruled in chosen:
        if not ruled:
            continue
        plain_record, _, _ = _mcq_item(item, source, False, base)
        ruled_record, _, _ = _mcq_item(item, source, True, base)
        add(
            item.id,
            source,
            (plain_record[STANDARD_GRPO_PROMPT_COLUMN], json.loads(plain_record[STANDARD_GRPO_EXTRA_COLUMN])),
            (ruled_record[STANDARD_GRPO_PROMPT_COLUMN], json.loads(ruled_record[STANDARD_GRPO_EXTRA_COLUMN])),
        )
    for qid, prompt, extra in sorted(checkable, key=lambda row: row[0]):
        extra = json.loads(extra) if isinstance(extra, str) else dict(extra or {})
        if (
            extra.get("answer") in (None, "")
            or not extra.get("instruction_ids")
            or extra.get("answer_kind") != answer_item_rules.NUMBER
            or not extra.get("stem")
        ):
            raise GateSetError(f"{RULE_COST}: checkable question {qid} is not a ruled number question with its stem")
        add(qid, CHECKABLE_PART, (plain_checkable_prompt(extra["stem"]), plain_checkable_extra(extra)), (prompt, extra))
    if len(set(ids)) != len(ids):
        raise GateSetError(f"{RULE_COST}: two audited items share an id")
    if not ids:
        raise GateSetError(f"{RULE_COST}: no ruled item to audit")
    return GateSet(
        RULE_COST, base, ids, records, GATE_REWARDS[RULE_COST](), excluded_set_hash=crown_hash,
        records_hash=mcq_records_hash(entries), rule_cost_pairs=pairs,
    )  # fmt: skip


def _paired(diffs: list[float]) -> tuple[float | None, float | None]:
    n = len(diffs)
    if not n:
        return None, None
    mean = sum(diffs) / n
    var = sum((d - mean) ** 2 for d in diffs) / (n - 1) if n > 1 else 0.0
    return mean, math.sqrt(var / n)


def rule_cost_record(question_ids: list[str], vector: list[float], pairs: dict[str, tuple[str, str, str]]) -> dict:
    """The audit's numbers from a vector in question_ids' order: overall and per part (each MCQ source, "mcq" for both,
    CHECKABLE_PART) the item count n, plain_mean (P, the plain copies), ruled_answer_mean (A, the answer rate under the
    rules), rule_cost = P - A and its paired standard error se. Information only: never a score. GateSetError when the
    vector, the ids and the pairs do not line up or an item lacks one of its two copies."""
    if len(question_ids) != len(vector) or set(question_ids) != set(pairs):
        raise GateSetError(f"{RULE_COST}: the stored vector ({len(vector)}) does not line up with the audit's pairs")
    by_pair: dict[str, dict] = {}
    for qid, value in zip(question_ids, vector):
        pair, part, side = pairs[qid]
        by_pair.setdefault(pair, {"part": part})[side] = float(value)
    if any("plain" not in row or "ruled" not in row for row in by_pair.values()):
        raise GateSetError(f"{RULE_COST}: an audited item lacks its plain or its ruled copy")

    def numbers(rows: list[dict]) -> dict:
        n = len(rows)
        cost, se = _paired([row["plain"] - row["ruled"] for row in rows])
        return {
            "n": n,
            "plain_mean": sum(row["plain"] for row in rows) / n if n else None,
            "ruled_answer_mean": sum(row["ruled"] for row in rows) / n if n else None,
            "rule_cost": cost,
            "se": se,
        }

    rows = list(by_pair.values())
    parts = {part: numbers([row for row in rows if row["part"] == part]) for part in dict.fromkeys(r["part"] for r in rows)}
    mcq = [row for row in rows if row["part"] != CHECKABLE_PART]
    if mcq and CHECKABLE_PART in parts:
        parts["mcq"] = numbers(mcq)
    return {**numbers(rows), "parts": parts, "answer_rate_bias_max": round(1.0 - RULE_COST_ANSWER_ONLY, 6)}


def tournament_own_set(benchmark: str) -> bool:
    """The benchmark's set is the tournament's own (a held-out split, the MCQ or MMLU-Pro term's draw, the rule-cost
    audit): its sampling seed key names the tournament and no vector on it is looked up in another tournament."""
    return benchmark in (MMLU_PRO_TERM, MCQ_TERM, RULE_COST) or heldout_stage(benchmark) is not None


async def _term_stage_seed(tournament_id: str, db) -> str:
    seeds = {row.get("seed") for row in await side_sql.get_side_pool(tournament_id, db, stage=TERM_DRAW_STAGE)}
    if len(seeds) != 1 or None in seeds:
        raise GateSetError(f"the score term: the {TERM_DRAW_STAGE} pool of {tournament_id} has no single seed yet")
    return str(next(iter(seeds)))


# (config, the stage's round task, question ids, stage=...) -> the prepared test records of those questions, as
# the stage's round task's test file holds them. None: driver.load_stage_records. Tests replace it.
HELDOUT_RECORDS = None
# (tournament id, config) -> round 1's checkable IF test questions as (id, prompt, extra), for the rule-cost audit. None:
# _r1_checkable. Tests replace it.
RULE_COST_CHECKABLE = None


async def _r1_checkable(tournament_id: str, config) -> list[tuple[str, str, dict]]:
    """Round 1's checkable IF test questions as round 1 asked them: the records of the IF pool's round 1 split (side_pool)
    as round 1's task's test file holds them (HELDOUT_RECORDS, else driver.load_stage_records), those whose extra is
    tagged checkable. GateSetError when round 1 has no task or no split."""
    item = stages.spec(stages.Stage.IF)
    rows = await side_sql.get_side_pool(tournament_id, config.psql_db, split=item.split, stage=item.stage.value)
    ids = sorted({row["question_id"] for row in rows})
    if not ids:
        raise GateSetError(f"{RULE_COST}: the IF pool has no {item.split} questions")
    task = await _stage_round_task(tournament_id, item.round_number, config.psql_db)
    if task is None:
        raise GateSetError(f"{RULE_COST}: round {item.round_number} has no task")
    loader = HELDOUT_RECORDS
    if loader is None:
        from validator.side_tournament.driver import load_stage_records as loader  # the driver imports this module
    out = []
    for record in await loader(config, task, ids, stage=item.stage.value):
        extra = record.get(STANDARD_GRPO_EXTRA_COLUMN)
        extra = json.loads(extra) if isinstance(extra, str) else dict(extra or {})
        if extra.get("checkable") is True:
            out.append((str(extra.get("id")), str(record.get(STANDARD_GRPO_PROMPT_COLUMN)), extra))
    return out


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
        from validator.side_tournament.driver import load_stage_records as loader  # the driver imports this module
    records = await loader(config, task, ids, stage=stage.value)
    key = stages.gate_eval_key(round_number, GATE_BENCHMARK_INDEX[benchmark])
    try:
        sharded_eval.shard_records(records, evals.split_into_shards(ids), key)  # every question has exactly one record
    except evals.SideEvalError as error:
        raise GateSetError(f"{benchmark}: {error}") from error
    if item.ruled_share <= 0:
        return GateSet(benchmark, None, ids, records, reward, task=task, split=split)
    # the maths pool's gate_final: its ruled share carries format rules, as the round's test split does (stage_rules.py)
    try:
        records, drawn = stage_rules.rule_records(
            records, stage, stage_rules.pool_seed(rows, stage), split, stages.question_id_key(stage),
            STANDARD_GRPO_PROMPT_COLUMN, STANDARD_GRPO_EXTRA_COLUMN,
        )  # fmt: skip
    except stage_rules.StageRulesError as error:
        raise GateSetError(f"{benchmark}: {error}") from error
    return GateSet(
        benchmark, None, ids, records, reward, task=task, split=split, records_hash=drawn.records_hash,
        ruled_ids=drawn.ruled_ids, tail_ids=drawn.tail_ids,
    )  # fmt: skip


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
    memory for the next calls. A first load runs in a thread: a loader reads the whole pool (LCB parses GBs of JSON)."""
    if benchmark in (MMLU_PRO_TERM, MCQ_TERM):
        key = (tournament_id, benchmark)
        if key not in _SET_CACHE:
            stage_seed = await _term_stage_seed(tournament_id, config.psql_db)
            build = build_mcq_term_set if benchmark == MCQ_TERM else build_mmlu_pro_term_set
            _cache(key, await asyncio.to_thread(build, stage_seed))
        return _SET_CACHE[key]
    if benchmark == RULE_COST:
        key = (tournament_id, benchmark)
        if key not in _SET_CACHE:
            stage_seed = await _term_stage_seed(tournament_id, config.psql_db)
            loader = RULE_COST_CHECKABLE or _r1_checkable
            checkable = await loader(tournament_id, config)
            _cache(key, await asyncio.to_thread(build_rule_cost_set, stage_seed, checkable))
        return _SET_CACHE[key]
    if heldout_stage(benchmark) is None:
        return _SET_CACHE.get((benchmark, seed)) or await asyncio.to_thread(_gate_set, benchmark, seed)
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


def gate_key(round_number: int, benchmark: str) -> int:
    """The eval set key of round_number's set of benchmark: stages.gate_eval_key of its GATE_BENCHMARK_INDEX."""
    return stages.gate_eval_key(round_number, GATE_BENCHMARK_INDEX[benchmark])


def boss_benchmarks(round_number: int) -> tuple[str, ...]:
    """The crown benchmarks the final's challenger runs against the boss's stored scores: the stage's boss_benchmarks (IFBench,
    the 7th, among them), plus in the final tb2 when GATE_TB2_ENABLED (on): the seven of the crown rule. Empty for a round
    without any."""
    item = stages.spec(stages.stage_of_round(round_number))
    names = tuple(item.boss_benchmarks)
    if item.is_final and bcst.GATE_TB2_ENABLED and "tb2" not in names:
        names += ("tb2",)
    return names


def _seed_key(tournament_id: str, benchmark: str, set_hash: str) -> str:
    """The sampling seed key of every gate eval of a set: a public set's does not name the tournament, so a vector stored
    in any tournament is the one a new eval would give; a held-out set's does (its set is the tournament's own split)."""
    if not tournament_own_set(benchmark):
        return f"{GATE_SEED_KEY}:{benchmark}:{set_hash[:16]}"
    return f"{GATE_SEED_KEY}:{tournament_id}:{benchmark}:{set_hash[:16]}"


def model_label(repo: str, revision: str) -> str:
    return f"{GATE_LABEL_PREFIX}{repo}@{revision}"


class GateRun(BaseModel):
    """What run_round_gates returns once it is done: per benchmark {challenger_mean, boss_mean, ...} or {error}; with no
    reference model only the challenger's side ({challenger_mean, ...})."""

    round_number: int
    benchmarks: list[str]
    per_benchmark: dict[str, dict] = Field(default_factory=dict)
    failed: str | None = None  # the benchmark that failed the gate closed, if one did
    # per benchmark (challenger vector, boss vector) of per-item scores in [0, 1], paired item by item (the crown rule's
    # input); never stored or published (exclude)
    vectors: dict[str, tuple[list[float], list[float]]] = Field(default_factory=dict, exclude=True)

    def closed_reason(self) -> str | None:
        """Why the gate failed closed (the benchmark and its error), or None."""
        if self.failed is None:
            return None
        return f"{self.failed} failed closed: {self.per_benchmark.get(self.failed, {}).get('error')}"


# --- Attempts: persistent failure counts, backoff, parking and operator alerts ------------------------------------------
# Every failed eval or run is counted in an attempt row (side_sql.get_side_gate_attempts / set_side_gate_attempt: the
# round, the gate eval key, the model label), so a validator restart keeps the counts and the backoff. Bot defaults:
GATE_RETRY_BASE_S = 600.0  # the wait after a first failure; doubled after each further one
GATE_RETRY_MAX_S = 4 * 3600.0  # the longest wait between two tries
GATE_PARK_AFTER = 6  # park mode: after this many failures the benchmark is parked (no more tries until an operator retry)
BUILD_LABEL = "gate:*build"  # the attempt row of a gate set's build (not of one model)
PARK_LABEL = "gate:*parked"  # the record (and alert) of a benchmark parked on a condition no retry mends
VERIFY_SUFFIX = "#verify"  # a model's TB2 verification has its own attempt row: <label>#verify
REPO_FAULT_SUFFIX = "#repo"  # charge_repo: the failures the evaluator charged to the model itself: <label>#repo


def is_repo_fault(error: BaseException | str | None) -> bool:
    """True only when the evaluator judged the model's repo and reported it failing (RepoEvaluationFailed, anywhere in
    the error's cause or context chain, as sharded_eval's ShardCombineError carries it); anything else is ours."""
    seen: set[int] = set()
    current = error if isinstance(error, BaseException) else None
    while current is not None and id(current) not in seen:
        if isinstance(current, RepoEvaluationFailed):
            return True
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return False


def operator_hint(tournament_id: str, round_number: int) -> str:
    """The operator commands that decide a held benchmark of this round."""
    tool = "python -m ops.tools.side_tournament.final_operator"
    if round_number == evals.SIDE_FINAL_ROUND_NUMBER:
        return f"{tool} show|retry|conclude|fail {tournament_id} (a finalist's score terms: terms-drop)"
    return f"{tool} terms-show|terms-retry|terms-drop {tournament_id} --round {round_number}"


def _held_subject(round_number: int) -> str:
    return "The final" if round_number == evals.SIDE_FINAL_ROUND_NUMBER else f"Round {round_number}"


def _now() -> datetime:
    return datetime.now(timezone.utc)


def retry_delay_s(failures: int) -> float:
    """The wait before the next try after failures failures: GATE_RETRY_BASE_S doubled per failure, at most GATE_RETRY_MAX_S."""
    return min(GATE_RETRY_MAX_S, GATE_RETRY_BASE_S * 2 ** max(0, failures - 1))


def _due(state: dict | None, now: datetime) -> bool:
    at = (state or {}).get("next_retry_at")
    return not at or now >= datetime.fromisoformat(at)


async def _attempts(tournament_id: str, round_number: int, db) -> dict[tuple[int, str], dict]:
    rows = await side_sql.get_side_gate_attempts(tournament_id, db, round_number=round_number)
    return {(int(row["key"]), row["label"]): dict(row["details"] or {}) for row in rows}


async def alert_operators(config, message: str) -> None:
    """Log the message and send it to the validator's webhook (config.discord_url, else env DISCORD_WEBHOOK) when one is
    set; a failed send is only logged."""
    logger.error(message)
    url = getattr(config, "discord_url", None) or (os.environ.get("DISCORD_WEBHOOK") or "").strip() or None
    if not url:
        return
    from validator.tournament.notifications import send_to_discord

    try:
        await send_to_discord(url, message)
    except Exception as error:  # noqa: BLE001 - the log line is the record
        logger.error(f"Failed to send the Cascade benchmark alert: {error}")


async def record_failure(
    tournament_id: str,
    round_number: int,
    key: int,
    label: str,
    error: BaseException | str,
    config,
    park: bool,
    what: str,
    attempts: dict[tuple[int, str], dict],
) -> dict:
    """Count one failure of what (attempt row (key, label)), set its backoff and, in park mode, alert the operators once
    it failed GATE_EVAL_ATTEMPTS times and park it after GATE_PARK_AFTER. Updates attempts in place; the new state."""
    state = dict(attempts.get((key, label)) or {})
    failures = int(state.get("failures") or 0) + 1
    now = _now()
    state.update(
        failures=failures,
        last_error=f"{type(error).__name__ if isinstance(error, BaseException) else 'Error'}: {error}"[:500],
        last_failure_at=now.isoformat(),
        next_retry_at=(now + timedelta(seconds=retry_delay_s(failures))).isoformat(),
    )
    logger.warning(f"Cascade {tournament_id} key {key}: {what} failed ({failures}): {error}")
    if park and failures >= GATE_PARK_AFTER:
        state["parked"] = f"{what} failed {failures} times (last: {state['last_error']})"
    await side_sql.set_side_gate_attempt(tournament_id, round_number, key, label, state, config.psql_db)
    attempts[(key, label)] = state
    if park and failures == bcst.GATE_EVAL_ATTEMPTS:
        await alert_operators(
            config,
            f"Cascade {tournament_id}: {what} failed {failures} times (last: {state['last_error']}). "
            f"{_held_subject(round_number)} waits and retries it (next in {retry_delay_s(failures) / 60:.0f} min, parked "
            f"after {GATE_PARK_AFTER} failures); a missing result never decides anything. Operators: "
            f"{operator_hint(tournament_id, round_number)}",
        )
    return state


def park_label(challenger: str) -> str:
    """The park record's label of one challenger (its model label): players parked on one key at once (the score terms
    of a round, every player's step in parallel) each keep their own record, so none overwrites another's and each is
    alerted once per park (an operator retry resets the record)."""
    return f"{PARK_LABEL}:{challenger}"


async def _park(
    tournament_id: str, round_number: int, key: int, benchmark: str, reason: str, config, attempts, challenger: str
) -> None:
    """Record that benchmark is parked (park mode) for challenger and alert the operators, once per park and reason."""
    label = park_label(challenger)
    state = attempts.get((key, label)) or {}
    if state.get("parked") == reason:
        return
    state = {"parked": reason, "benchmark": benchmark, "parked_at": _now().isoformat()}
    await side_sql.set_side_gate_attempt(tournament_id, round_number, key, label, state, config.psql_db)
    attempts[(key, label)] = state
    await alert_operators(
        config,
        f"Cascade {tournament_id}: {_held_subject(round_number).lower()} is PARKED on {benchmark}: {reason}. No result, "
        f"so nothing is decided on it; an operator decides: {operator_hint(tournament_id, round_number)}",
    )


def _attempt_gate(state: dict | None, park: bool, now: datetime, what: str) -> tuple[str, str | None]:
    """Whether to start what now: ("go", None), ("wait", None) in its backoff, or ("closed", reason): failed
    GATE_EVAL_ATTEMPTS times (park False) or parked (park True)."""
    state = state or {}
    failures = int(state.get("failures") or 0)
    if not park and failures >= bcst.GATE_EVAL_ATTEMPTS:
        return "closed", f"{what} failed {bcst.GATE_EVAL_ATTEMPTS} times"
    if park and state.get("parked"):
        return "closed", str(state["parked"])
    if failures and not _due(state, now):
        return "wait", None
    return "go", None


async def reset_gate_attempts(tournament_id: str, db, skip: Callable[[str], bool] | None = None) -> int:
    """An operator retry: every attempt row of the tournament (but those whose label skip picks) back to no failure, no
    backoff, not parked; the number reset."""
    rows = [row for row in await side_sql.get_side_gate_attempts(tournament_id, db) if skip is None or not skip(row["label"])]
    for row in rows:
        details = {"failures": 0, "reset_at": _now().isoformat()}
        await side_sql.set_side_gate_attempt(tournament_id, row["round_number"], row["key"], row["label"], details, db)
    return len(rows)


@dataclass
class _Job:
    """A background run (benchmark_jobs) and the attempt row its failure is counted in."""

    key: int
    label: str
    what: str
    start: Callable[[], Awaitable[object]]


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


async def _label_vector(
    tournament_id: str, key: int, label: str, set_hash: str, db, accept: Callable[[list[dict]], bool] | None = None
) -> tuple[list[float], list] | None:
    """(vector, per-shard eval-set fingerprints) of label on the gate set stored under key, when that set has set_hash
    (and accept, when given, takes label's stored side_evals rows there)."""
    sets = await side_sql.get_side_eval_sets(tournament_id, key, db)
    if not sets:
        return None
    plan = _stored_plan(sets)
    if evals.question_set_sha256(plan) != set_hash:
        return None
    rows = [row for row in await side_sql.get_side_evals(tournament_id, key, db) if row["hotkey"] == label]
    if not rows or any((row.get("test_set_sha256") or set_hash) != set_hash for row in rows):
        return None
    if accept is not None and not accept(rows):
        return None
    _, vectors = evals.combine_stored_evals(plan, rows)
    return vectors[label], _shard_fingerprints(rows)


async def _find_vector(
    tournament_id: str,
    round_number: int,
    benchmark: str,
    label: str,
    set_hash: str,
    db,
    other_tournaments: bool = False,
    accept: Callable[[list[dict]], bool] | None = None,
):
    """label's vector on this round's set, else on the same benchmark's set of another round with the same hash, else
    (other_tournaments, public benchmarks only) its first stored vector on a set with that hash in another tournament
    (side_sql.get_first_side_eval_keys) that accept (when given) takes: (vector, fingerprints, key, tournament it came
    from) or None. accept (label's side_evals rows -> bool) applies to the other tournaments' vectors only."""
    keys = [gate_key(round_number, benchmark)]
    keys += [gate_key(n, benchmark) for n in stages.CASCADE_ROUND_NUMBERS if n != round_number]
    for key in keys:
        found = await _label_vector(tournament_id, key, label, set_hash, db)
        if found is not None:
            return (*found, key, tournament_id)
    if not other_tournaments or tournament_own_set(benchmark):
        return None
    stored = await side_sql.get_first_side_eval_keys(
        label, set_hash, keys, db, exclude_tournament_id=tournament_id, limit=CROSS_TOURNAMENT_LOOKUPS
    )
    for other, key in stored:
        found = await _label_vector(other, key, label, set_hash, db, accept)
        if found is not None:
            return (*found, key, other)
    return None


def _shard_fingerprints(rows: list[dict]) -> list:
    return [row.get("eval_set_fingerprint") for row in sorted(rows, key=lambda row: row["shard"])]


def _same_fingerprints(fingerprints: list, rows: list[dict]) -> bool:
    """The stored rows are on these per-shard eval-set fingerprints."""
    return _shard_fingerprints(rows) == list(fingerprints)


def _pinned(revision: str):
    async def resolve(repo: str) -> str:
        current = await sharded_eval.hub_revision(repo)
        if current != revision:
            raise evals.SideEvalError(f"{repo} moved from {revision[:12]} to {current[:12]}")
        return current

    return resolve


def _eval_job(
    tournament_id: str,
    key: int,
    gate_set: GateSet,
    plan: list[list[str]],
    label: str,
    repo: str,
    revision: str,
    start_repo: str,
    db,
):
    """A background run: evaluate label's model (repo at revision) on the gate set and store its vector."""
    task = gate_set.task or _gate_task(tournament_id, gate_set.benchmark, gate_set, start_repo)
    seed_key = _seed_key(tournament_id, gate_set.benchmark, evals.question_set_sha256(plan))

    async def run() -> None:
        combined = await sharded_eval.run_sharded_grpo_eval(
            task,
            repo,
            plan,
            gate_set.records,
            seed_key=seed_key,
            resolve_revision=_pinned(revision),
            ledger=sharded_eval.ShardLedger(tournament_id, key, label, db),
            eval_key=key,  # a held-out IF gate's records carry extra.id
        )
        await sharded_eval.store_sharded_eval(tournament_id, key, label, combined, db)

    return run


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
    """label's stored TB2 runs on the set: {runs, tooling, round, node} from this round if there, else another round's."""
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
                "node": ordered[0]["details"].get("node"),
            }
    return None


def _task_means(runs: list[list[float | None]]) -> list[float | None]:
    out = []
    for i in range(len(runs[0])):
        scored = [run[i] for run in runs if run[i] is not None]
        out.append(sum(scored) / len(scored) if scored else None)
    return out


def _tb2_row(challenger: dict, boss: dict, tasks: list[str], draw_seed: int, set_hash: str, labels: dict) -> dict | str:
    """The tb2 per-benchmark row from both models' stored runs, or the reason there is no result."""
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


def _tb2_run_job(runner, tournament_id: str, round_number: int, tasks, draw_seed: int, set_hash: str, label, repo, revision, db):
    """A background run: label's model on the TB2 runner, one side_benchmarks row per run (details carry the node)."""

    async def run() -> None:
        evaluation = await runner.evaluate(repo, revision, tasks, bcst.TB2_RUNS_PER_TASK)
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
            "node": getattr(evaluation, "node", None),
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

    return run


# --- TB2 verification on a second node ---------------------------------------------------------------------------------

TB2_VERIFY_BENCHMARK = "tb2_verify"  # side_benchmarks status row of a model's TB2 verification (hotkey = the label)
TB2_VERIFY_PENDING, TB2_VERIFY_AGREES, TB2_VERIFY_HELD = "pending", "agrees", "held"
# The verification's runs use run indexes from here, so their Harbor job names never meet the first node's.
TB2_VERIFY_FIRST_RUN = 100


def _verifies(runner) -> bool:
    """The runner's results come from a node the validator does not trust (lium.LiumTB2Runner): they are verified."""
    return callable(getattr(runner, "verify", None))


def draw_tb2_slice(task_ids: list[str], n: int | None = None, rng=None) -> list[str]:
    """n tasks at random (a system RNG: nothing the node could predict), in set order."""
    n = bcst.TB2_VERIFY_TASKS if n is None else n
    rng = rng or random.SystemRandom()
    picked = set(rng.sample(list(task_ids), min(n, len(task_ids))))
    return [task for task in task_ids if task in picked]


def tb2_slice_agrees(node: list[float | None], verify: list[float | None]) -> tuple[bool | None, str]:
    """Per slice task the first node's and the second node's resolved rates (None: not scored). (True, why) when the mean
    difference (node - second) is within max(TB2_VERIFY_MIN_TOLERANCE, TB2_VERIFY_Z x its standard error); (False, why)
    beyond it; (None, why) when fewer than TB2_MIN_SCORED_FRACTION of the slice was scored on both (no verdict: run it
    again)."""
    pairs = [(a, b) for a, b in zip(node, verify) if a is not None and b is not None]
    if not node or len(pairs) < bcst.TB2_MIN_SCORED_FRACTION * len(node):
        return None, f"only {len(pairs)} of {len(node)} slice tasks were scored on both nodes"
    diffs = [a - b for a, b in pairs]
    mean = sum(diffs) / len(diffs)
    var = sum((d - mean) ** 2 for d in diffs) / (len(diffs) - 1) if len(diffs) > 1 else 0.0
    tolerance = max(bcst.TB2_VERIFY_MIN_TOLERANCE, bcst.TB2_VERIFY_Z * math.sqrt(var / len(diffs)))
    text = f"the node is {mean:+.3f} off the second node on {len(diffs)} slice tasks (tolerance {tolerance:.3f})"
    return abs(mean) <= tolerance, text


def _tb2_verification(rows: list[dict], label: str, set_hash: str, runs_round: int) -> dict | None:
    row = next((r for r in rows if r["hotkey"] == label and r["round_number"] == runs_round), None)
    details = (row or {}).get("details") or {}
    return details if details.get("set_hash") == set_hash else None


async def _set_tb2_verification(tournament_id: str, runs_round: int, label: str, details: dict, db) -> None:
    await side_sql.insert_side_benchmark(
        tournament_id, label, TB2_VERIFY_BENCHMARK, 0.0, db, details=details, round_number=runs_round
    )


def _tb2_verify_job(runner, tournament_id: str, runs_round: int, tasks, stored: dict, status: dict, repo, revision, label, db):
    """A background run: the slice again on a second node (runner.verify, never the first node), compared
    (tb2_slice_agrees) and stored as agrees or held."""

    async def run() -> None:
        slice_ids = list(status["slice"])
        evaluation = await runner.verify(
            repo, revision, slice_ids, bcst.TB2_VERIFY_RUNS, first_run=TB2_VERIFY_FIRST_RUN, exclude=stored.get("node")
        )
        if list(evaluation.task_ids) != slice_ids:
            raise tb2_box.TB2BoxError("the verification returned another task list")
        means = _task_means(stored["runs"])
        node = [means[tasks.index(task)] for task in slice_ids]
        agrees, reason = tb2_slice_agrees(node, _task_means(evaluation.runs))
        if agrees is None:
            raise tb2_box.TB2BoxError(f"TB2 verification without a verdict: {reason}")
        done = {
            **status,
            "status": TB2_VERIFY_AGREES if agrees else TB2_VERIFY_HELD,
            "reason": reason,
            "verify_node": getattr(evaluation, "node", None),
            "verify_runs": evaluation.runs,
        }
        await _set_tb2_verification(tournament_id, runs_round, label, done, db)
        (logger.info if agrees else logger.error)(f"TB2 verification {tournament_id} {label}: {reason}")

    return run


async def _tb2_step(tournament_id: str, round_number: int, models: dict, seed: int, config, attempts, park: bool, now):
    """tb2's part of one gate step: ("row", row), ("closed", reason), ("pending", jobs) or ("waiting", None)."""
    db = config.psql_db
    runner = tb2_runner(db)
    if runner is None:
        return "closed", (
            "no TB2 runner is configured (lium.tb2_runner_from_env: the Lium settings and CASCADE_TB2_SUITE_URL, a public "
            "URL of the TB2 task files)"
        )
    key = stages.gate_eval_key(round_number, GATE_BENCHMARK_INDEX[TB2_BENCHMARK])
    try:
        draw_seed, tasks, set_hash = tb2_task_set(seed)
    except Exception as error:  # noqa: BLE001 - no set: no result
        return "closed", f"{type(error).__name__}: {error}"
    rows = await side_sql.get_side_benchmarks(tournament_id, db, benchmark=TB2_BENCHMARK)
    verifying = _verifies(runner)
    checks = await side_sql.get_side_benchmarks(tournament_id, db, benchmark=TB2_VERIFY_BENCHMARK) if verifying else []
    found, jobs, waiting = {}, {}, False
    for role, (label, repo, revision) in models.items():
        stored = _tb2_stored(rows, label, set_hash, round_number)
        what = f"the TB2 run of {label}"
        if stored is None:
            gate, reason = _attempt_gate(attempts.get((key, label)), park, now, what)
            if gate == "closed":
                return "closed", reason
            if gate == "wait":
                waiting = True
            else:
                job = _tb2_run_job(runner, tournament_id, round_number, tasks, draw_seed, set_hash, label, repo, revision, db)
                jobs[f"tb2:{tournament_id}:{round_number}:{label}"] = _Job(key, label, what, job)
            continue
        if verifying:
            status = _tb2_verification(checks, label, set_hash, stored["round"])
            if status is not None and status.get("status") == TB2_VERIFY_HELD:
                return "closed", f"the TB2 verification of {label} disagrees, held for a person: {status.get('reason')}"
            if status is None or status.get("status") != TB2_VERIFY_AGREES:
                what = f"the TB2 verification of {label}"
                gate, reason = _attempt_gate(attempts.get((key, label + VERIFY_SUFFIX)), park, now, what)
                if gate == "closed":
                    return "closed", reason
                if gate == "wait":
                    waiting = True
                    continue
                if status is None:  # drawn once, after the runs came back, never told to the first node
                    status = {"status": TB2_VERIFY_PENDING, "set_hash": set_hash, "slice": draw_tb2_slice(tasks)}
                    await _set_tb2_verification(tournament_id, stored["round"], label, status, db)
                job = _tb2_verify_job(runner, tournament_id, stored["round"], tasks, stored, status, repo, revision, label, db)
                jobs[f"tb2-verify:{tournament_id}:{stored['round']}:{label}"] = _Job(key, label + VERIFY_SUFFIX, what, job)
                continue
        found[role] = stored
    if jobs:
        return "pending", jobs
    if waiting:
        return "waiting", None
    labels = {role: label for role, (label, _, _) in models.items()}
    if "boss" not in models:  # challenger only (run_round_gates skips TB2 then; kept for a direct call)
        return "row", {"n_items": len(tasks), "set_hash": set_hash, "seed": draw_seed, "challenger_model": labels["challenger"]}
    row = _tb2_row(found["challenger"], found["boss"], tasks, draw_seed, set_hash, labels)
    if isinstance(row, str):
        return "closed", row
    row["eval_key"] = key
    return "row", row


async def _grpo_step(
    tournament_id: str, round_number: int, name: str, models: dict, start_repo, config, attempts, park, now, charge_repo=False
):
    """One GRPO gate benchmark's part of a step: ("row", (row, vectors)), ("closed", reason), ("pending", jobs),
    ("waiting", None) or (charge_repo) ("repo_failed", reason)."""
    db = config.psql_db
    key = gate_key(round_number, name)
    what = f"the {name} gate set"
    gate, reason = _attempt_gate(attempts.get((key, BUILD_LABEL)), park, now, what)
    if gate == "closed":
        return "closed", reason
    if gate == "wait":
        return "waiting", None
    try:
        gate_set = await _round_gate_set(tournament_id, round_number, name, public_gate_seed(), config)
    except Exception as error:  # noqa: BLE001 - counted: an outage is retried; park False: a GateSetError fails closed
        if not park and isinstance(error, GateSetError):
            return "closed", f"{type(error).__name__}: {error}"
        state = await record_failure(tournament_id, round_number, key, BUILD_LABEL, error, config, park, what, attempts)
        if not park and state["failures"] >= bcst.GATE_EVAL_ATTEMPTS:
            return "closed", f"{type(error).__name__}: {error} ({state['failures']} tries)"
        return "waiting", None
    sets = await side_sql.get_side_eval_sets(tournament_id, key, db)
    plan = _stored_plan(sets)
    if not sets or (plan != gate_set.plan and not await side_sql.get_side_evals(tournament_id, key, db)):
        await sharded_eval.plan_sharded_eval(tournament_id, key, gate_set.question_ids, db)
        plan = gate_set.plan
    set_hash = evals.question_set_sha256(plan)

    found, missing = {}, {}
    # the challenger first: a boss vector from another tournament is only reused on the challenger's eval-set fingerprints
    for role, (label, repo, revision) in sorted(models.items(), key=lambda item: item[0] != "challenger"):
        accept = None
        if role == "boss" and "challenger" in found:
            accept = functools.partial(_same_fingerprints, found["challenger"][1])
        vector = await _find_vector(
            tournament_id,
            round_number,
            name,
            label,
            set_hash,
            db,
            other_tournaments=role == "boss",
            accept=accept,
        )
        if vector is not None:
            found[role] = vector
        elif label not in missing:
            missing[label] = (repo, revision)
    reused = found.get("boss")
    if reused is not None and "challenger" in found and reused[3] != tournament_id and found["challenger"][1] != reused[1]:
        # a stored boss vector from another eval set (e.g. another chat template): the boss is evaluated here once
        label, repo, revision = models["boss"]
        missing[label] = (repo, revision)
    if missing:
        jobs = {}
        for label, (repo, revision) in missing.items():
            what = f"the {name} eval of {label}"
            gate, reason = _attempt_gate(attempts.get((key, label)), park, now, f"the eval of {label}")
            if gate == "closed":
                return "closed", reason
            own = attempts.get((key, label + REPO_FAULT_SUFFIX)) if charge_repo else None
            if own and int(own.get("failures") or 0) >= bcst.GATE_EVAL_ATTEMPTS:
                return "repo_failed", (
                    f"the {name} eval of {label} failed {own['failures']} times, each reported by the evaluator as the "
                    f"model's own failure (last: {own.get('last_error')})"
                )
            if gate == "wait" or (own and not _due(own, now)):
                continue
            job = _eval_job(tournament_id, key, gate_set, plan, label, repo, revision, start_repo, db)
            jobs[f"gate:{tournament_id}:{key}:{label}"] = _Job(key, label, what, job)
        return ("pending", jobs) if jobs else ("waiting", None)

    if "boss" not in models:  # challenger only: stored, nothing to compare
        challenger, _, c_key, _ = found["challenger"]
        row = {
            "challenger_mean": sum(challenger) / len(challenger),
            "n_items": len(challenger),
            "seed": gate_set.seed,
            "set_hash": set_hash,
            "eval_key": key,
            "challenger_model": models["challenger"][0],
            "challenger_vector_from_key": c_key,
        }
        if gate_set.split is not None:
            row["split"] = gate_set.split
        if gate_set.excluded_set_hash is not None:
            row["excluded_set_hash"] = gate_set.excluded_set_hash
        if gate_set.records_hash is not None:
            row["records_hash"] = gate_set.records_hash
        if gate_set.cells is not None:  # the vector is in the stored plan's question order (evals.combine_stored_evals)
            row["cells"] = mcq_cells(
                [qid for shard in plan for qid in shard], list(challenger), gate_set.cells, gate_set.tail_ids
            )
        if gate_set.ruled_ids is not None:  # a held-out set with ruled questions: its plain and ruled means
            row["cells"] = stage_rules.split_parts(
                [qid for shard in plan for qid in shard], list(challenger), gate_set.ruled_ids, gate_set.tail_ids
            )
        if gate_set.rule_cost_pairs is not None:
            row["rule_cost"] = rule_cost_record(
                [qid for shard in plan for qid in shard], list(challenger), gate_set.rule_cost_pairs
            )
        return "row", (row, None)
    (challenger, c_prints, c_key, _), (boss, b_prints, b_key, b_tournament) = found["challenger"], found["boss"]
    if c_prints != b_prints:
        return "closed", "the two models were evaluated on different eval-set fingerprints"
    n_items = len(challenger)
    row = {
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
    if gate_set.split is not None:
        row["split"] = gate_set.split
    return "row", (row, (list(challenger), list(boss)))


TB2_NO_BOSS_SKIP = "skipped: no boss to compare with, and a TB2 set is the tournament's own (never reused in another week)"


async def run_round_gates(
    tournament_id: str,
    round_number: int,
    start_repo: str | None,
    candidate_repo: str,
    config,
    benchmarks: tuple[str, ...] = (),
    park: bool = False,
    charge_repo: bool = False,
) -> GateRun | None:
    """One step of the benchmarks of candidate_repo (the challenger) against start_repo (the boss role: the boss reference
    model for the crown benchmarks, the final's start model for the uplift run) on benchmarks. None while a run is running
    or still needed (call again); the GateRun once every benchmark has both vectors or (park False) one failed closed.
    Idempotent: everything is read from the database, and every eval or run is a background run (benchmark_jobs) the step
    only starts and polls. park: see the module docstring (the final from week 2: a benchmark without a result is retried,
    then parked for an operator, never closed). charge_repo: a failure the evaluator charges to the model gives, after
    GATE_EVAL_ATTEMPTS of them, an error row with repo_fault True (the score terms; see the module docstring).

    On a public benchmark the boss role's vector is also looked up in other tournaments (its first stored vector on the
    same set, same label), so it is evaluated once and then reused every week; the challenger is always evaluated in
    this tournament. A reused vector whose eval-set fingerprints differ from the challenger's is evaluated again here. A
    boss with no valid vector (its eval failed in an earlier week) is evaluated in this tournament.

    start_repo None: the challenger only (a score term, or the final's week 1, no boss yet): its vectors are evaluated and
    stored, so a later week finds them as the boss's; each row holds the challenger's side only (challenger_mean) and
    nothing is compared. TB2 is skipped then (TB2_NO_BOSS_SKIP)."""
    db = config.psql_db
    names = list(benchmarks)
    run = GateRun(round_number=round_number, benchmarks=names)
    if not names:
        run.per_benchmark["-"] = {"error": "no benchmark given"}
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
    now = _now()
    attempts = await _attempts(tournament_id, round_number, db)
    jobs: dict[str, _Job] = {}
    parked: dict[str, str] = {}
    waiting = False
    for name in names:
        if name not in GATE_BENCHMARK_INDEX:
            kind, value = "closed", f"{name} is not a gate benchmark"
        elif name == TB2_BENCHMARK and start_repo is None:
            run.per_benchmark[name] = {"skipped": TB2_NO_BOSS_SKIP}
            continue
        elif name == TB2_BENCHMARK:
            kind, value = await _tb2_step(
                tournament_id, round_number, models, tournament_gate_seed(tournament_id), config, attempts, park, now
            )
            if kind == "row":
                vectors = value.pop("_vectors", None)
                if vectors is not None:
                    run.vectors[name] = vectors
                run.per_benchmark[name] = value
        else:
            kind, value = await _grpo_step(
                tournament_id, round_number, name, models, GATE_ORIGINAL_MODEL, config, attempts, park, now, charge_repo
            )
            if kind == "row":
                row, vectors = value
                run.per_benchmark[name] = row
                if vectors is not None:
                    run.vectors[name] = vectors
        if kind == "repo_failed":
            run.per_benchmark[name] = {"error": value, "repo_fault": True}
        elif kind == "closed":
            if not park:
                return _closed(run, name, value)
            parked[name] = value
        elif kind == "pending":
            jobs.update(value)
        elif kind == "waiting":
            waiting = True
    if jobs:  # one step: every missing eval of every benchmark at once, in the background (shards wait for eval GPUs)
        polls = await benchmark_jobs.poll_all({job_key: job.start for job_key, job in jobs.items()})
        for job_key, polled in polls.items():
            if polled.state == benchmark_jobs.FAILED:
                job = jobs[job_key]
                if charge_repo and is_repo_fault(polled.error):  # the model's own: counted apart, never parked
                    label, what, mode = job.label + REPO_FAULT_SUFFIX, f"{job.what} (the model's own failure)", False
                else:
                    label, what, mode = job.label, job.what, park
                await record_failure(tournament_id, round_number, job.key, label, polled.error, config, mode, what, attempts)
    for name, reason in parked.items():
        await _park(
            tournament_id,
            round_number,
            gate_key(round_number, name) if name in GATE_BENCHMARK_INDEX else stages.gate_eval_key(round_number, 0),
            name,
            reason,
            config,
            attempts,
            models["challenger"][0],
        )
    if jobs or parked or waiting:
        return None
    return run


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

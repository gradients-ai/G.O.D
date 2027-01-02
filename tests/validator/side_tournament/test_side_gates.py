"""The side tournament's benchmark gates (validator/side_tournament/gates.py, build plan C7).

The database, the hub and the eval pods are fakes: side_sql is an in-memory store, hub revisions come from a dict, and
run_sharded_grpo_eval scores each record from a per-model table. The item pools are small fixtures (no download).
"""

import dataclasses
import json
from types import SimpleNamespace

import pytest

from ops.tools.benchmarks import constants as bcst
from ops.tools.benchmarks import tb2_box
from ops.tools.benchmarks.common import BenchmarkItem
from validator.side_tournament import evals
from validator.side_tournament import gates
from validator.side_tournament import round_terms
from validator.side_tournament import sharded_eval
from validator.side_tournament import stages
from validator.tasks.rewards.code_tests import code_tests_reward_function
from validator.tasks.rewards.if_checks import if_constraints_reward_function
from validator.tasks.rewards.ifbench_checks import ifbench_reward_function
from validator.tasks.rewards.math_answer import math_answer_reward_function
from validator.tasks.rewards.stage_rules import math_rules_reward_function
from validator.tournament import constants as t_cst


# The gate machinery tests run R1, R2 and the final on public benchmarks only (the prod terms, WanderingWeights,
# 2027-01-02: R1 mmlu_pro, R2 heldout:if, the final heldout:if and heldout:maths, then the crown against the boss on ifeval,
# maths, beyond_aime, lcb, mmlu_pro, tb2 and ifbench; tests marked prod_gates). TB2 is off unless a test turns it on (it needs
# its box runner, a fake here).
MACHINERY_BOSS_GATES = ("ifeval", "maths", "mmlu_pro")
MACHINERY_GATES = {
    stages.Stage.IF: ("maths", "lcb", "mmlu_pro"),
    stages.Stage.MATHS: ("ifeval", "lcb", "mmlu_pro"),
    stages.Stage.CODE: ("ifeval", "maths", "mmlu_pro"),
}


def machinery(round_number: int) -> tuple[str, ...]:
    """The public benchmarks the machinery tests run as a round's terms (the prod terms are held-out sets or MMLU-Pro)."""
    return MACHINERY_GATES[stages.stage_of_round(round_number)]


@pytest.fixture(autouse=True)
def _machinery_gates(request, monkeypatch):
    if request.node.get_closest_marker("prod_gates"):
        return
    patched = dict(stages.STAGES)
    patched[stages.Stage.CODE] = dataclasses.replace(patched[stages.Stage.CODE], boss_benchmarks=MACHINERY_BOSS_GATES)
    monkeypatch.setattr(stages, "STAGES", patched)


BENCHMARK_OF_INDEX = {index: name for name, index in gates.GATE_BENCHMARK_INDEX.items()}
PROD_TB2_ENABLED = bcst.GATE_TB2_ENABLED  # before any fixture patches them
TID = "tourn-gates"
BASE, X, Y = "org/base", "org/x", "org/y"
POOL = 20
SIZE = 10


def _pools() -> dict[str, list[BenchmarkItem]]:
    return {
        "ifeval": [
            BenchmarkItem(
                f"if{i}", f"Write about {i} with no comma.", {"instruction_ids": ["punctuation:no_comma"], "kwargs": [{}]}
            )
            for i in range(POOL)
        ],
        "lcb": [BenchmarkItem(f"lcb{i}", f"Print {i}.", {"tests": [{"input": "", "output": str(i)}]}) for i in range(POOL)],
        "maths": [BenchmarkItem(f"aime{i}", f"What is {i}+0?", {"answer": str(i)}) for i in range(POOL)],
        "beyond_aime": [BenchmarkItem(f"{i}", f"What is {i}+1?", {"answer": str(i + 1)}) for i in range(POOL)],
        "mmlu_pro": [
            BenchmarkItem(f"{i}", f"Q{i}", {"question": f"Q{i}", "answer": "B", "n_options": 4, "category": None})
            for i in range(POOL)
        ],
        "ifbench": [
            BenchmarkItem(
                f"ifb{i}", f"Spell {i} with no whitespace.", {"instruction_ids": ["format:no_whitespace"], "kwargs": [{}]}
            )
            for i in range(POOL)
        ],
    }


class Store:
    def __init__(self):
        self.sets: dict[tuple, list[dict]] = {}
        self.evals: dict[tuple, list[dict]] = {}
        self.revisions = {BASE: "rev-base", X: "rev-x1", Y: "rev-y1"}
        self.rates: dict[tuple[str, str], float] = {}  # (repo, benchmark) -> share of items solved; default 0.5
        self.eval_calls: list[tuple] = []
        self.eval_tasks: list = []
        self.fail: dict[str, int] = {}  # repo -> evals left to fail
        self.fingerprint = "fp"
        self.lookups: list[tuple] = []

    def rate(self, repo: str, benchmark: str) -> float:
        return self.rates.get((repo, benchmark), 0.5)

    def install(self, monkeypatch, pools=None):
        pools = pools or _pools()
        side = gates.side_sql

        async def replace_sets(tid, number, plan, set_hash, db, task_id=None):
            self.sets[(tid, number)] = [
                dict(shard=i, question_ids=list(ids), test_set_sha256=set_hash, task_id=task_id) for i, ids in enumerate(plan)
            ]

        async def get_sets(tid, number, db):
            return list(self.sets.get((tid, number), []))

        async def get_evals(tid, number, db):
            return sorted(self.evals.get((tid, number), []), key=lambda row: (row["hotkey"], row["shard"]))

        async def insert_evals(rows, db):
            for row in rows:
                self.evals.setdefault((row["tournament_id"], row["round_number"]), []).append(dict(row))

        async def first_keys(hotkey, set_hash, round_numbers, db, exclude_tournament_id=None, limit=5):
            self.lookups.append((hotkey, set_hash))
            out = []
            for (tid, key), rows in self.evals.items():  # insertion order: the first stored first
                if tid == exclude_tournament_id or key not in round_numbers:
                    continue
                if any(r["hotkey"] == hotkey and r.get("test_set_sha256") == set_hash for r in rows):
                    out.append((tid, key))
            return out[:limit]

        async def hub_revision(repo):
            return self.revisions[repo]

        async def run_eval(task, repo, plan, records, seed_key, resolve_revision=None, ledger=None, **_):
            await resolve_revision(repo)  # the pinned revision: raises when the repo moved
            benchmark = BENCHMARK_OF_INDEX[ledger.round_number % stages.GATE_KEY_BASE]
            self.eval_calls.append((ledger.round_number, ledger.hotkey, benchmark, seed_key))
            self.eval_tasks.append(task)
            if self.fail.get(repo, 0) > 0:
                self.fail[repo] -= 1
                raise evals.ShardCombineError("shard 0 failed")
            shards = sharded_eval.shard_records(records, plan, ledger.round_number)  # every planned question is a record
            held = gates.heldout_stage(benchmark)
            factory = stages.reward_function_factory(held) if held else gates.GATE_REWARDS[benchmark]
            assert task.reward_functions[0].reward_func == factory().reward_func
            results = []
            for index, (planned, rows) in enumerate(zip(plan, shards)):
                ids = [sharded_eval.record_question_id(row, ledger.round_number) for row in rows]
                assert ids == planned
                solved = round(self.rate(repo, benchmark) * len(ids))
                scores = [1.0 if i < solved else 0.0 for i in range(len(ids))]
                results.append(
                    evals.ShardResult(
                        shard=index,
                        question_ids=ids,
                        scores=scores,
                        eval_set_fingerprint=self.fingerprint,
                        test_set_sha256=evals.question_set_sha256(plan),
                        run_fingerprint=f"{repo}@{self.revisions[repo]}",
                    )
                )
            return evals.combine_shards(plan, dict(enumerate(results)))

        monkeypatch.setattr(side, "replace_side_eval_sets", replace_sets)
        monkeypatch.setattr(side, "get_side_eval_sets", get_sets)
        monkeypatch.setattr(side, "get_side_evals", get_evals)
        monkeypatch.setattr(side, "insert_side_evals", insert_evals)
        monkeypatch.setattr(side, "get_first_side_eval_keys", first_keys)
        monkeypatch.setattr(sharded_eval, "hub_revision", hub_revision)
        monkeypatch.setattr(sharded_eval, "run_sharded_grpo_eval", run_eval)
        monkeypatch.setattr(gates, "GATE_LOADERS", {name: (lambda items=items: list(items)) for name, items in pools.items()})
        monkeypatch.setattr(gates, "GATE_SIZES", {name: SIZE for name in pools})
        return SimpleNamespace(psql_db=object())


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(gates, "_SET_CACHE", {})
    monkeypatch.setattr(bcst, "GATE_TB2_ENABLED", False)
    monkeypatch.setattr(gates, "TB2_RUNNER", None)


@pytest.fixture
def store(monkeypatch):
    s = Store()
    s.config = s.install(monkeypatch)
    return s


async def _until_done(store, round_number, start, candidate, calls=6, tid=TID, benchmarks=None):
    benchmarks = machinery(round_number) if benchmarks is None else benchmarks
    for _ in range(calls):
        run = await gates.run_round_gates(tid, round_number, start, candidate, store.config, benchmarks=benchmarks)
        if run is not None:
            return run
    raise AssertionError("the gates did not finish")


async def _boss_step(store, boss, candidate, tid=TID):
    return await gates.run_round_gates(tid, FINAL, boss, candidate, store.config, benchmarks=gates.boss_benchmarks(FINAL))


async def _boss_done(store, boss, candidate, tid=TID):
    """The final's boss pass: the challenger against the boss reference on gates.boss_benchmarks."""
    return await _until_done(
        store, stages.SIDE_FINAL_ROUND_NUMBER, boss, candidate, tid=tid, benchmarks=gates.boss_benchmarks(FINAL)
    )


# ---- gate sets


@pytest.mark.prod_gates
def test_round_terms_and_crown_benchmarks_are_the_agreed_lists(monkeypatch):
    # WanderingWeights, 2027-01-02: R1 adds MMLU-Pro; R2 the held-out IF split; the final the held-out IF and held-out maths
    # splits. Then the crown: the finalist against the boss's stored scores on the seven of the main tournaments' crown
    # rule: IFEval, AIME, BeyondAIME, LCB, MMLU-Pro, TB2 and IFBench.
    assert PROD_TB2_ENABLED is True
    monkeypatch.setattr(bcst, "GATE_TB2_ENABLED", PROD_TB2_ENABLED)
    assert [t.benchmark for t in round_terms.round_terms(1)] == [gates.MCQ_TERM]
    assert [t.benchmark for t in round_terms.round_terms(2)] == ["heldout:if"]
    assert [t.benchmark for t in round_terms.round_terms(stages.SIDE_FINAL_ROUND_NUMBER)] == ["heldout:if", "heldout:maths"]
    names = gates.boss_benchmarks(stages.SIDE_FINAL_ROUND_NUMBER)
    assert names == ("ifeval", "maths", "beyond_aime", "lcb", "mmlu_pro", "ifbench", "tb2")
    assert len(names) == t_cst.CROWN_TASKS
    assert gates.boss_benchmarks(1) == gates.boss_benchmarks(2) == ()


@pytest.mark.prod_gates
def test_the_crown_takes_tb2_only_when_enabled(monkeypatch):
    monkeypatch.setattr(bcst, "GATE_TB2_ENABLED", False)
    names = gates.boss_benchmarks(stages.SIDE_FINAL_ROUND_NUMBER)
    assert names == ("ifeval", "maths", "beyond_aime", "lcb", "mmlu_pro", "ifbench") and len(names) == 6


@pytest.mark.prod_gates
def test_prod_terms_fit_the_key_space():
    names = {t.benchmark for n in stages.CASCADE_ROUND_NUMBERS for t in round_terms.round_terms(n)}
    names |= {name for n in stages.CASCADE_ROUND_NUMBERS for name in gates.boss_benchmarks(n)} | {"tb2"}
    assert names <= set(gates.GATE_BENCHMARK_INDEX)
    assert len(set(gates.GATE_BENCHMARK_INDEX.values())) == len(gates.GATE_BENCHMARK_INDEX)
    assert max(gates.GATE_BENCHMARK_INDEX.values()) < stages.MAX_GATE_BENCHMARKS


def test_tb2_joins_the_final_boss_benchmarks_only_when_enabled(monkeypatch):
    monkeypatch.setattr(bcst, "GATE_TB2_ENABLED", True)
    assert gates.boss_benchmarks(stages.SIDE_FINAL_ROUND_NUMBER) == ("ifeval", "maths", "mmlu_pro", "tb2")
    assert "tb2" not in {t.benchmark for n in stages.CASCADE_ROUND_NUMBERS for t in round_terms.round_terms(n)}
    assert "tb2" not in gates.boss_benchmarks(1) + gates.boss_benchmarks(2)


def test_build_gate_set_is_a_seeded_draw_of_grpo_records_with_the_matching_reward(monkeypatch):
    pools = _pools()
    monkeypatch.setattr(gates, "GATE_SIZES", {name: SIZE for name in pools})
    loaders = {name: (lambda items=items: list(items)) for name, items in pools.items()}
    reversed_loaders = {name: (lambda items=items: list(reversed(items))) for name, items in pools.items()}
    factories = {
        "ifeval": if_constraints_reward_function,
        "lcb": code_tests_reward_function,
        "maths": math_answer_reward_function,
        "ifbench": ifbench_reward_function,
    }
    for name in pools:
        one = gates.build_gate_set(name, 7, loaders)
        assert len(one.question_ids) == SIZE == len(one.records)
        assert one.question_ids == gates.build_gate_set(name, 7, reversed_loaders).question_ids  # pool order does not matter
        assert one.question_ids != gates.build_gate_set(name, 8, loaders).question_ids  # another tournament, another draw
        assert [sharded_eval.record_question_id(record) for record in one.records] == one.question_ids
        assert all(isinstance(record["prompt"], str) and isinstance(record["extra_data"], str) for record in one.records)
        if name in factories:
            assert one.reward_function.reward_func == factories[name]().reward_func
    extra = json.loads(gates.build_gate_set("ifeval", 7, loaders).records[0]["extra_data"])
    assert extra["content"] is False and extra["instruction_ids"] == ["punctuation:no_comma"]
    extra = json.loads(gates.build_gate_set("mmlu_pro", 7, loaders).records[0]["extra_data"])
    assert (extra["answer"], extra["n_options"]) == ("B", 4)
    assert "mmlu_pro_reward" in gates.build_gate_set("mmlu_pro", 7, loaders).reward_function.reward_func
    extra = json.loads(gates.build_gate_set("ifbench", 7, loaders).records[0]["extra_data"])
    assert extra["instruction_ids"] == ["format:no_whitespace"] and extra["kwargs"] == [{}] and "content" not in extra


def test_build_gate_set_refuses_tb2_empty_pools_and_repeated_ids():
    with pytest.raises(gates.GateSetError, match="TB2 box runner"):
        gates.build_gate_set("tb2", 1, {})
    with pytest.raises(gates.GateSetError, match="empty"):
        gates.build_gate_set("maths", 1, {"maths": list})
    twice = [BenchmarkItem("a", "p", {"answer": "1"})] * 2
    with pytest.raises(gates.GateSetError, match="repeats"):
        gates.build_gate_set("maths", 1, {"maths": lambda: twice})


# ---- run_round_gates


async def test_both_models_are_scored_on_the_same_items_one_step_per_call(store):
    store.rates[(X, "lcb")] = 0.8
    assert await gates.run_round_gates(TID, 1, BASE, X, store.config, benchmarks=machinery(1)) is None  # step: plan and evaluate
    keys = {stages.gate_eval_key(1, gates.GATE_BENCHMARK_INDEX[name]) for name in ("maths", "lcb", "mmlu_pro")}
    assert {key for _, key in store.sets} == keys
    assert len(store.eval_calls) == 6  # three sets x two models, all in the one step
    run = await gates.run_round_gates(TID, 1, BASE, X, store.config, benchmarks=machinery(1))
    assert run is not None and run.benchmarks == ["maths", "lcb", "mmlu_pro"] and len(store.eval_calls) == 6
    for name in run.benchmarks:
        key = stages.gate_eval_key(1, gates.GATE_BENCHMARK_INDEX[name])
        rows = store.evals[(TID, key)]
        assert {row["hotkey"] for row in rows} == {gates.model_label(BASE, "rev-base"), gates.model_label(X, "rev-x1")}
        assert len({tuple(row["question_ids"]) for row in rows}) == 1  # the same item ids for both models
        assert len({seed for _, _, bench, seed in store.eval_calls if bench == name}) == 1  # and the same sampling seed
    lcb = run.per_benchmark["lcb"]
    assert (lcb["challenger_mean"], lcb["boss_mean"], lcb["n_items"]) == (0.8, 0.5, SIZE)
    again = await gates.run_round_gates(TID, 1, BASE, X, store.config, benchmarks=machinery(1))  # idempotent: nothing runs again
    assert again == run and len(store.eval_calls) == 6


async def test_gate_evals_take_the_tokenizer_and_chat_template_of_the_pinned_base_model(store):
    # BASE plays the round's start model here; in round 2 and the final that is a miner-trained repo (and in the crown the
    # boss), whose chat template is code: the eval task's original model is always the pinned base model (R15).
    await _until_done(store, 1, BASE, X)
    public = [task for task in store.eval_tasks if task.ds.startswith("side-gate/")]
    assert public and {task.model_id for task in public} == {gates.GATE_ORIGINAL_MODEL}
    assert gates.GATE_ORIGINAL_MODEL == t_cst.AFFINE_GRPO_MODEL_ID != BASE


async def test_restart_mid_gate_resumes_with_the_missing_eval_only(store, monkeypatch):
    store.fail[X] = 3  # X's three evals fail in the first step; the start model's land
    assert await gates.run_round_gates(TID, 1, BASE, X, store.config, benchmarks=machinery(1)) is None
    monkeypatch.setattr(gates, "_SET_CACHE", {})  # a validator restart: nothing in memory
    before = len(store.eval_calls)
    assert await gates.run_round_gates(TID, 1, BASE, X, store.config, benchmarks=machinery(1)) is None
    resumed = store.eval_calls[before:]
    assert sorted(bench for _, label, bench, _ in resumed) == ["lcb", "maths", "mmlu_pro"]
    assert {label for _, label, _, _ in resumed} == {gates.model_label(X, "rev-x1")}
    run = await gates.run_round_gates(TID, 1, BASE, X, store.config, benchmarks=machinery(1))
    assert run is not None and all("error" not in row for row in run.per_benchmark.values())


async def test_a_benchmark_that_cannot_be_built_fails_closed(store, monkeypatch):
    def broken():
        raise RuntimeError("no network")

    monkeypatch.setitem(gates.GATE_LOADERS, "lcb", broken)
    for _ in range(bcst.GATE_EVAL_ATTEMPTS - 1):  # an outage is retried first, never a verdict at once
        assert await gates.run_round_gates(TID, 1, BASE, X, store.config, benchmarks=machinery(1)) is None
    run = await gates.run_round_gates(TID, 1, BASE, X, store.config, benchmarks=machinery(1))
    assert run is not None and "no network" in run.per_benchmark["lcb"]["error"]
    assert run.per_benchmark["mmlu_pro"]["error"].startswith("not run")
    assert run.failed == "lcb" and run.closed_reason().startswith("lcb failed closed")


async def test_tb2_enabled_without_a_runner_fails_the_final_closed(store, monkeypatch):
    monkeypatch.setattr(bcst, "GATE_TB2_ENABLED", True)
    run = await _boss_done(store, BASE, X)
    assert "no TB2 runner" in run.per_benchmark["tb2"]["error"]
    assert run.failed == "tb2"


async def test_an_eval_that_keeps_failing_fails_closed(store):
    store.fail[X] = 100
    for _ in range(bcst.GATE_EVAL_ATTEMPTS):
        assert await gates.run_round_gates(TID, 1, BASE, X, store.config, benchmarks=machinery(1)) is None
    run = await gates.run_round_gates(TID, 1, BASE, X, store.config, benchmarks=machinery(1))
    assert run is not None and "failed 3 times" in run.per_benchmark["maths"]["error"] and run.failed == "maths"


async def test_a_hub_error_is_retried_not_a_verdict(store, monkeypatch):
    async def down(repo):
        raise OSError("hub down")

    monkeypatch.setattr(sharded_eval, "hub_revision", down)
    assert await gates.run_round_gates(TID, 1, BASE, X, store.config, benchmarks=machinery(1)) is None
    assert store.eval_calls == []


async def test_different_eval_set_fingerprints_fail_closed(store):
    assert await gates.run_round_gates(TID, 1, BASE, X, store.config, benchmarks=machinery(1)) is None
    store.fingerprint = "other"
    store.revisions[X] = "rev-x2"  # X re-evaluated on a changed eval set
    assert await gates.run_round_gates(TID, 1, BASE, X, store.config, benchmarks=machinery(1)) is None
    run = await gates.run_round_gates(TID, 1, BASE, X, store.config, benchmarks=machinery(1))
    assert "fingerprints" in run.per_benchmark["maths"]["error"]


# ---- reuse of the start model's vectors


async def test_the_start_model_reuses_its_vectors_of_the_round_before(store):
    await _until_done(store, 1, BASE, X)  # round 1: X wins; round 2 starts from X
    before = len(store.eval_calls)
    run = await _until_done(store, 2, X, Y)
    new = store.eval_calls[before:]
    x_label = gates.model_label(X, "rev-x1")
    assert sorted(bench for _, label, bench, _ in new if label == x_label) == ["ifeval"]  # lcb and mmlu_pro reused
    assert sorted(bench for _, label, bench, _ in new if label != x_label) == ["ifeval", "lcb", "mmlu_pro"]
    assert run.per_benchmark["lcb"]["boss_vector_from_key"] == stages.gate_eval_key(1, gates.GATE_BENCHMARK_INDEX["lcb"])
    assert run.per_benchmark["ifeval"]["boss_vector_from_key"] == stages.gate_eval_key(2, gates.GATE_BENCHMARK_INDEX["ifeval"])
    assert (
        run.per_benchmark["lcb"]["set_hash"]
        == store.sets[(TID, run.per_benchmark["lcb"]["boss_vector_from_key"])][0]["test_set_sha256"]
    )


async def test_no_reuse_for_another_revision_of_the_start_model(store):
    await _until_done(store, 1, BASE, X)
    store.revisions[X] = "rev-x2"  # X was pushed again after round 1
    before = len(store.eval_calls)
    await _until_done(store, 2, X, Y)
    x_new = gates.model_label(X, "rev-x2")
    assert sorted(bench for _, label, bench, _ in store.eval_calls[before:] if label == x_new) == ["ifeval", "lcb", "mmlu_pro"]


async def test_no_reuse_for_another_set_hash(store, monkeypatch):
    await _until_done(store, 1, BASE, X)
    monkeypatch.setattr(gates, "_SET_CACHE", {})
    monkeypatch.setitem(gates.GATE_SIZES, "lcb", SIZE - 2)  # round 2 draws another lcb set
    before = len(store.eval_calls)
    run = await _until_done(store, 2, X, Y)
    x_label = gates.model_label(X, "rev-x1")
    assert sorted(bench for _, label, bench, _ in store.eval_calls[before:] if label == x_label) == ["ifeval", "lcb"]
    assert run.per_benchmark["lcb"]["n_items"] == SIZE - 2


# ---- the score terms' challenger-only run


async def test_a_challenger_only_run_gives_the_challengers_mean_and_compares_nothing(store):
    store.rates[(X, "lcb")] = 0.8
    assert await gates.run_round_gates(TID, 1, None, X, store.config, benchmarks=("lcb",)) is None
    run = await gates.run_round_gates(TID, 1, None, X, store.config, benchmarks=("lcb",))
    assert run is not None and run.failed is None and run.vectors == {}
    assert run.per_benchmark["lcb"]["challenger_mean"] == 0.8 and "boss_mean" not in run.per_benchmark["lcb"]
    assert gates.model_label(BASE, "rev-base") not in {call[1] for call in store.eval_calls}  # no reference is evaluated


async def test_a_run_without_benchmarks_has_no_result():
    run = await gates.run_round_gates(TID, 1, None, X, SimpleNamespace(psql_db=None))
    assert run.per_benchmark["-"]["error"] == "no benchmark given"


# ---- tb2 on the TB2 box runner (build plan C8)

FINAL = stages.SIDE_FINAL_ROUND_NUMBER
TB2_TASKS = [f"task-{i}" for i in range(12)]


class FakeTB2Runner:
    """TB2BoxRunner.evaluate without a box: per (repo, task) a resolved rate, rounded over the runs; infra -> None."""

    def __init__(self):
        self.calls: list[tuple[str, str, tuple[str, ...], int]] = []
        self.rates: dict[str, float] = {}  # repo -> rate on every task; default 0.4
        self.infra: dict[str, set[str]] = {}  # repo -> tasks never scored
        self.fail: dict[str, int] = {}
        self.tooling = {"gpu_name": "NVIDIA H200", "gpus": 8, "agent_timeout_s": 900}

    async def evaluate(self, repo, revision, task_ids, runs):
        self.calls.append((repo, revision, tuple(task_ids), runs))
        if self.fail.get(repo, 0) > 0:
            self.fail[repo] -= 1
            raise tb2_box.TB2BoxError("box lost")
        passes = round(self.rates.get(repo, 0.4) * runs)
        scores = [
            [None if task in self.infra.get(repo, set()) else (1.0 if r < passes else 0.0) for task in task_ids]
            for r in range(runs)
        ]
        return tb2_box.TB2Evaluation(repo, revision, list(task_ids), scores, dict(self.tooling))


@pytest.fixture
def tb2_store(store, monkeypatch):
    store.benchmarks = []

    async def insert(tid, hotkey, benchmark, score, db, run_index=0, item_scores=None, details=None, round_number=FINAL):
        store.benchmarks = [
            row
            for row in store.benchmarks
            if (row["tournament_id"], row["round_number"], row["hotkey"], row["benchmark"], row["run_index"])
            != (tid, round_number, hotkey, benchmark, run_index)
        ]
        store.benchmarks.append(
            dict(
                tournament_id=tid,
                round_number=round_number,
                hotkey=hotkey,
                benchmark=benchmark,
                run_index=run_index,
                score=score,
                item_scores=None if item_scores is None else list(item_scores),
                details=json.loads(json.dumps(details)),
            )
        )

    async def get(tid, db, benchmark=None, round_number=None):
        return [
            dict(row)
            for row in store.benchmarks
            if row["tournament_id"] == tid
            and (benchmark is None or row["benchmark"] == benchmark)
            and (round_number is None or row["round_number"] == round_number)
        ]

    monkeypatch.setattr(gates.side_sql, "insert_side_benchmark", insert)
    monkeypatch.setattr(gates.side_sql, "get_side_benchmarks", get)
    monkeypatch.setattr(gates, "TB2_POOL", lambda: [BenchmarkItem(task, "") for task in TB2_TASKS])
    monkeypatch.setattr(bcst, "TB2_TASKS", 10)
    monkeypatch.setattr(bcst, "GATE_TB2_ENABLED", True)
    store.tb2 = FakeTB2Runner()
    monkeypatch.setattr(gates, "TB2_RUNNER", store.tb2)
    return store


def test_the_tb2_pool_is_the_runners_87_tasks():
    assert gates.TB2_POOL is tb2_box.load_pool and len(tb2_box.load_pool()) == 87


async def test_tb2_runs_both_models_on_the_same_seeded_tasks_and_stores_each_run(tb2_store):
    store = tb2_store
    store.tb2.rates[X] = 0.6
    run = await _boss_done(store, BASE, X)
    assert run.benchmarks == ["ifeval", "maths", "mmlu_pro", "tb2"]
    assert [(repo, rev) for repo, rev, _, _ in store.tb2.calls] == [(X, "rev-x1"), (BASE, "rev-base")]
    tasks = {call[2] for call in store.tb2.calls}
    assert len(tasks) == 1 and len(next(iter(tasks))) == 10 and {call[3] for call in store.tb2.calls} == {bcst.TB2_RUNS_PER_TASK}
    _, drawn, set_hash = gates.tb2_task_set(gates.tournament_gate_seed(TID))
    assert list(next(iter(tasks))) == drawn
    row = run.per_benchmark["tb2"]
    assert (row["challenger_mean"], row["boss_mean"], row["n_items"], row["left_out"]) == (
        pytest.approx(0.6),
        pytest.approx(0.4),
        10,
        [],
    )
    assert row["set_hash"] == set_hash
    stored = [r for r in store.benchmarks if r["benchmark"] == "tb2"]
    assert len(stored) == 2 * bcst.TB2_RUNS_PER_TASK and {r["round_number"] for r in stored} == {FINAL}
    assert {r["hotkey"] for r in stored} == {gates.model_label(X, "rev-x1"), gates.model_label(BASE, "rev-base")}
    assert all(r["details"]["task_ids"] == drawn and len(r["item_scores"]) == 10 for r in stored)
    again = await _boss_step(store, BASE, X)  # idempotent: nothing runs again
    assert again == run and len(store.tb2.calls) == 2


async def test_tb2_resumes_after_a_restart_with_the_missing_model_only(tb2_store, monkeypatch):
    store = tb2_store
    store.tb2.fail[X] = 1
    assert await _boss_step(store, BASE, X) is None
    monkeypatch.setattr(gates, "_SET_CACHE", {})
    assert await _boss_step(store, BASE, X) is None
    assert [repo for repo, *_ in store.tb2.calls] == [X, BASE, X]
    run = await _boss_step(store, BASE, X)
    assert run is not None and "error" not in run.per_benchmark["tb2"]


async def test_a_tb2_task_not_scored_for_one_model_is_left_out_for_both(tb2_store):
    store = tb2_store
    _, drawn, _ = gates.tb2_task_set(gates.tournament_gate_seed(TID))
    store.tb2.infra[X] = {drawn[0]}
    run = await _boss_done(store, BASE, X)
    row = run.per_benchmark["tb2"]
    assert row["n_items"] == 9 and row["left_out"] == [drawn[0]] and row["n_tasks"] == 10


async def test_too_few_scored_tb2_tasks_fail_closed(tb2_store):
    store = tb2_store
    _, drawn, _ = gates.tb2_task_set(gates.tournament_gate_seed(TID))
    store.tb2.infra[BASE] = set(drawn[:3])  # 7 of 10 scored: below TB2_MIN_SCORED_FRACTION
    run = await _boss_done(store, BASE, X)
    assert run.failed == "tb2" and "7 of 10" in run.per_benchmark["tb2"]["error"]


async def test_tb2_runs_on_different_tooling_fail_closed(tb2_store):
    store = tb2_store
    assert await _boss_step(store, BASE, X) is None  # both stored on H200
    for row in store.benchmarks:
        if row["hotkey"] == gates.model_label(BASE, "rev-base"):
            row["details"]["tooling"] = {**row["details"]["tooling"], "gpu_name": "NVIDIA A100"}
    run = await _boss_step(store, BASE, X)
    assert run.failed == "tb2" and "tooling" in run.per_benchmark["tb2"]["error"]


async def test_a_tb2_run_that_keeps_failing_fails_closed(tb2_store):
    store = tb2_store
    store.tb2.fail[X] = 100
    for _ in range(bcst.GATE_EVAL_ATTEMPTS):
        assert await _boss_step(store, BASE, X) is None
    run = await _boss_step(store, BASE, X)
    assert run.failed == "tb2" and "failed 3 times" in run.per_benchmark["tb2"]["error"]


async def test_tb2_stays_out_of_rounds_1_and_2_and_of_the_final_when_off(tb2_store, monkeypatch):
    store = tb2_store
    await _until_done(store, 1, BASE, X)
    monkeypatch.setattr(bcst, "GATE_TB2_ENABLED", False)
    run = await _boss_done(store, BASE, X)
    assert "tb2" not in run.benchmarks and store.tb2.calls == []


# ---- held-out gates: slices of the earlier stages' own pools (WanderingWeights, 2027-01-01)

HELD_SIZE = 12


def _held_pool() -> list[dict]:
    """The IF and maths pools of the tournament: each split's question ids, each pool from its stage's file set."""

    def rows(stage, prefix, **splits):
        return [
            {
                "question_id": f"{prefix}{split}-{i:02d}",
                "split": split,
                "stage": stage,
                "build_id": None,
                "source_ref": f"side-{stage}:v1",
                "seed": f"{stage}-seed",
            }
            for split, size in splits.items()
            for i in range(size)
        ]

    return rows("if", "i", r1=10, spare=5, gate_r2=HELD_SIZE, gate_final=HELD_SIZE) + rows(
        "maths", "m", r2=10, spare=5, gate_final=HELD_SIZE
    )


def _round_task(stage: str):
    """A stand-in of the stage's round task: its own columns and system prompt, and a reward the gate must replace."""
    from datetime import datetime
    from datetime import timezone
    from uuid import uuid4

    from validator.tasks.models import GrpoRawTask

    return GrpoRawTask(
        task_id=uuid4(),
        is_organic=False,
        status="success",
        model_id="org/base-model",
        ds=f"side-{stage}:v1",
        account_id=uuid4(),
        hours_to_complete=2,
        created_at=datetime.now(timezone.utc),
        field_prompt="prompt",
        extra_column="extra",
        system_prompt="maths system prompt" if stage == "maths" else None,
        reward_functions=[code_tests_reward_function()],
    )


@pytest.fixture
def held(store, monkeypatch):
    """store plus the side pool, the stages' round tasks (R1 IF, R2 maths) and their records loader."""
    store.pool = _held_pool()
    store.round_tasks = {1: _round_task("if"), 2: _round_task("maths")}
    store.record_calls = []

    async def get_pool(tid, db, split=None, stage=None):
        return [
            dict(row)
            for row in store.pool
            if (split is None or row["split"] == split) and (stage is None or row["stage"] == stage)
        ]

    async def round_task(tid, round_number, db):
        return store.round_tasks.get(round_number)

    async def load_records(config, task, question_ids, stage):
        """As load_stage_records: the stage's rows in the round task's test file columns (IF ids under extra.id)."""
        store.record_calls.append((task, list(question_ids), stage))
        key = stages.question_id_key(stage)
        return [
            {"prompt": f"{stage} question {qid}", "extra_data": json.dumps({key: qid, "stage": stage})} for qid in question_ids
        ]

    monkeypatch.setattr(gates.side_sql, "get_side_pool", get_pool)
    monkeypatch.setattr(gates, "_stage_round_task", round_task)
    monkeypatch.setattr(gates, "HELDOUT_RECORDS", load_records)
    return store


def _split_ids(stage: str, split: str) -> list[str]:
    return sorted(row["question_id"] for row in _held_pool() if row["stage"] == stage and row["split"] == split)


async def test_a_held_out_gate_set_is_the_rounds_split_with_the_stage_reward(held):
    for round_number, benchmark, stage, split in (
        (2, "heldout:if", "if", "gate_r2"),
        (FINAL, "heldout:if", "if", "gate_final"),
        (FINAL, "heldout:maths", "maths", "gate_final"),
    ):
        gate_set = await gates.build_heldout_gate_set(TID, round_number, benchmark, held.config)
        assert gate_set.question_ids == _split_ids(stage, split) and gate_set.split == split and gate_set.seed is None
        assert gate_set.reward_function.reward_func == stages.reward_function_factory(stage)().reward_func
        # the stage's round task, with the stage's reward: the same columns and system prompt as its round eval
        source = held.round_tasks[stages.spec(stage).round_number]
        assert gate_set.task.task_id == source.task_id and gate_set.task.system_prompt == source.system_prompt
        assert [r.reward_func for r in gate_set.task.reward_functions] == [gate_set.reward_function.reward_func]
        assert held.record_calls[-1][0].task_id == source.task_id
        assert held.record_calls[-1][1:] == (gate_set.question_ids, stage)
        key = stages.gate_eval_key(round_number, gates.GATE_BENCHMARK_INDEX[benchmark])
        assert [sharded_eval.record_question_id(r, key) for r in gate_set.records] == gate_set.question_ids
        assert not set(gate_set.question_ids) & {
            row["question_id"] for row in held.pool if row["split"] in ("r1", "r2", "spare")
        }  # never a round's test or spare question
    assert set(_split_ids("if", "gate_r2")).isdisjoint(_split_ids("if", "gate_final"))


async def test_the_held_out_maths_set_carries_its_ruled_share_and_the_if_sets_none(held):
    from validator.side_tournament import stage_rules

    maths = await gates.build_heldout_gate_set(TID, FINAL, "heldout:maths", held.config)
    ids = _split_ids("maths", "gate_final")
    rows = [(qid, f"maths question {qid}", json.dumps({"task_id": qid, "stage": "maths"})) for qid in ids]
    expected_rows, expected = stage_rules.rule_rows("maths", "maths-seed", "gate_final", rows)
    assert maths.ruled_ids == expected.ruled_ids and len(maths.ruled_ids) == stage_rules.ruled_count(len(ids), 0.2)
    assert maths.records_hash == expected.records_hash and maths.tail_ids == expected.tail_ids
    assert [(r["prompt"], r["extra_data"]) for r in maths.records] == expected_rows
    for record in maths.records:
        extra = json.loads(record["extra_data"])
        assert bool(extra.get("ruled")) == (extra["task_id"] in maths.ruled_ids)
    if_set = await gates.build_heldout_gate_set(TID, FINAL, "heldout:if", held.config)
    assert if_set.ruled_ids is None and if_set.records_hash is None
    held.pool = [dict(row, seed=None) for row in _held_pool()]
    with pytest.raises(gates.GateSetError, match="no seed"):
        await gates.build_heldout_gate_set(TID, FINAL, "heldout:maths", held.config)


async def test_a_held_out_gate_set_refuses_its_own_or_a_later_stage_and_a_missing_split(held):
    with pytest.raises(gates.GateSetError, match="earlier stage"):
        await gates.build_heldout_gate_set(TID, 2, "heldout:maths", held.config)  # R2's own skill
    with pytest.raises(gates.GateSetError, match="no such stage"):
        await gates.build_heldout_gate_set(TID, 2, "heldout:chess", held.config)
    held.pool = [row for row in held.pool if row["split"] != "gate_r2"]  # a pool drawn without the gate splits
    with pytest.raises(gates.GateSetError, match="no gate_r2 questions"):
        await gates.build_heldout_gate_set(TID, 2, "heldout:if", held.config)
    held.pool = [dict(row, source_ref=None) if row["stage"] == "maths" else row for row in _held_pool()]
    with pytest.raises(gates.GateSetError, match="comes from"):  # a pool drawn from no frozen set (a live Affine build)
        await gates.build_heldout_gate_set(TID, FINAL, "heldout:maths", held.config)
    held.pool = _held_pool()
    del held.round_tasks[1]
    with pytest.raises(gates.GateSetError, match="has no task"):
        await gates.build_heldout_gate_set(TID, 2, "heldout:if", held.config)


@pytest.mark.prod_gates
async def test_round_2_term_is_the_held_out_if_split_of_the_player_alone(held, monkeypatch):
    held.rates[(Y, "heldout:if")] = 0.25
    terms = ("heldout:if",)
    assert await gates.run_round_gates(TID, 2, None, Y, held.config, benchmarks=terms) is None  # plan and evaluate
    key = stages.gate_eval_key(2, gates.GATE_BENCHMARK_INDEX["heldout:if"])
    assert {k for _, k in held.sets} == {key}
    assert [row["question_ids"] for row in held.sets[(TID, key)]] == [_split_ids("if", "gate_r2")]
    assert [label for _, label, _, _ in held.eval_calls] == [gates.model_label(Y, "rev-y1")]  # no start model is evaluated
    assert {task.task_id for task in held.eval_tasks} == {held.round_tasks[1].task_id}  # the IF round task's columns

    monkeypatch.setattr(gates, "_SET_CACHE", {})  # a validator restart between the step and the result
    run = await gates.run_round_gates(TID, 2, None, Y, held.config, benchmarks=terms)
    assert len(held.eval_calls) == 1  # nothing evaluated again: the vector is stored
    row = run.per_benchmark["heldout:if"]
    assert run.failed is None and row["challenger_mean"] == 0.25 and row["split"] == "gate_r2"
    assert row["n_items"] == HELD_SIZE and row["eval_key"] == key and row["seed"] is None


@pytest.mark.prod_gates
async def test_a_held_out_term_without_its_split_fails_closed(held):
    held.pool = [row for row in held.pool if row["split"] != "gate_r2"]
    run = await gates.run_round_gates(TID, 2, None, Y, held.config, benchmarks=("heldout:if",))
    assert run.failed == "heldout:if" and "no gate_r2 questions" in run.closed_reason() and held.eval_calls == []


@pytest.mark.prod_gates
async def test_the_final_terms_are_held_out_if_and_held_out_maths(held):
    terms = tuple(t.benchmark for t in round_terms.round_terms(FINAL))
    assert terms == ("heldout:if", "heldout:maths")
    run = await _until_done(held, FINAL, None, X, benchmarks=terms)
    assert run.benchmarks == list(terms) and run.failed is None
    key_if = stages.gate_eval_key(FINAL, gates.GATE_BENCHMARK_INDEX["heldout:if"])
    key_maths = stages.gate_eval_key(FINAL, gates.GATE_BENCHMARK_INDEX["heldout:maths"])
    assert [row["question_ids"] for row in held.sets[(TID, key_if)]] == [_split_ids("if", "gate_final")]
    assert [row["question_ids"] for row in held.sets[(TID, key_maths)]] == [_split_ids("maths", "gate_final")]
    assert run.per_benchmark["heldout:if"]["split"] == run.per_benchmark["heldout:maths"]["split"] == "gate_final"
    # the maths split is graded by the maths stage's own reward function and round task
    maths_tasks = [t for t in held.eval_tasks if t.task_id == held.round_tasks[2].task_id]
    assert maths_tasks and maths_tasks[0].reward_functions[0].reward_func == math_rules_reward_function().reward_func
    assert key_maths != gates.gate_key(FINAL, "maths")  # never the public maths benchmark (a crown benchmark only)


@pytest.mark.prod_gates
async def test_the_final_s_uplift_run_compares_the_finalist_with_its_start_model(held):
    """final._heldout_uplifts: the start model is the reference, the finalist's stored term vectors are reused."""
    terms = tuple(t.benchmark for t in round_terms.round_terms(FINAL))
    held.rates[(BASE, "heldout:if")] = 0.4
    held.rates[(X, "heldout:if")] = 0.7
    await _until_done(held, FINAL, None, X, benchmarks=terms)  # the finalist's term evals
    before = len(held.eval_calls)
    run = await _until_done(held, FINAL, BASE, X, benchmarks=terms)
    assert {label for _, label, _, _ in held.eval_calls[before:]} == {gates.model_label(BASE, "rev-base")}  # only the start model
    row = run.per_benchmark["heldout:if"]
    assert row["challenger_mean"] > row["boss_mean"] > 0  # the uplift final.crown_mismatch reads


# ---- the boss benchmarks: the boss reference's first stored scores, reused across tournaments

TID2, TID3 = "tourn-gates-2", "tourn-gates-3"
REF, REF2 = "org/champion-final", "org/champion-final-2"
CROWN = ("ifeval", "maths", "beyond_aime", "lcb", "mmlu_pro", "ifbench")  # the GRPO-path seven, tb2 off here
CROWN_RULE = ("ifeval", "maths", "beyond_aime", "lcb", "mmlu_pro", "tb2", "ifbench")  # the seven the crown rule reads


@pytest.fixture
def boss_store(store):
    store.revisions.update({REF: "rev-ref", REF2: "rev-ref2"})
    return store


async def test_a_public_set_is_the_same_in_every_tournament(store):
    one = await _until_done(store, 1, BASE, X)
    two = await _until_done(store, 1, BASE, Y, tid=TID2)
    for name in one.benchmarks:
        assert one.per_benchmark[name]["set_hash"] == two.per_benchmark[name]["set_hash"]
        assert one.per_benchmark[name]["seed"] == two.per_benchmark[name]["seed"]
        key = one.per_benchmark[name]["eval_key"]
        assert store.sets[(TID, key)] == store.sets[(TID2, key)]
    seeds = {(bench, seed) for _, _, bench, seed in store.eval_calls}
    assert len(seeds) == len(one.benchmarks)  # one sampling seed key per public set, whatever the tournament
    assert all(TID not in seed and TID2 not in seed for _, seed in seeds)


@pytest.mark.prod_gates
async def test_the_boss_reference_is_evaluated_once_then_reused_in_later_tournaments(boss_store):
    store = boss_store
    store.rates[(REF, "lcb")] = 0.3
    week2 = await _boss_done(store, REF, X)  # no stored vector of REF yet: evaluated once, here
    assert week2.benchmarks == list(CROWN) and week2.failed is None
    ref = gates.model_label(REF, "rev-ref")
    assert sorted(bench for _, label, bench, _ in store.eval_calls if label == ref) == sorted(CROWN)
    assert {row["boss_vector_from_tournament"] for row in week2.per_benchmark.values()} == {TID}

    before = len(store.eval_calls)
    week3 = await _boss_done(store, REF, Y, tid=TID2)  # the boss holds: only the new finalist is evaluated
    new = store.eval_calls[before:]
    assert {label for _, label, _, _ in new} == {gates.model_label(Y, "rev-y1")}
    assert sorted(bench for _, _, bench, _ in new) == sorted(CROWN)
    for name in week3.benchmarks:
        row = week3.per_benchmark[name]
        assert row["boss_vector_from_tournament"] == TID and row["set_hash"] == week2.per_benchmark[name]["set_hash"]
        assert row["boss_mean"] == week2.per_benchmark[name]["boss_mean"]
    assert week3.per_benchmark["lcb"]["boss_mean"] == 0.3
    assert (TID2, week3.per_benchmark["lcb"]["eval_key"]) in store.sets  # the set is planned in this tournament too

    before = len(store.eval_calls)
    await _boss_done(store, REF2, Y, tid=TID3)  # a new boss with no stored vector: evaluated once
    ref2 = gates.model_label(REF2, "rev-ref2")
    assert sorted(bench for _, label, bench, _ in store.eval_calls[before:] if label == ref2) == sorted(CROWN)
    again = len(store.eval_calls)
    await gates.run_round_gates(TID3, FINAL, REF2, Y, store.config, benchmarks=gates.boss_benchmarks(FINAL))
    assert len(store.eval_calls) == again


@pytest.mark.prod_gates
async def test_held_out_gates_are_evaluated_for_both_models_every_tournament(held):
    await _until_done(held, FINAL, BASE, X, benchmarks=("heldout:if", "maths"))
    before = len(held.eval_calls)
    run = await _until_done(held, FINAL, BASE, Y, tid=TID2, benchmarks=("heldout:if", "maths"))  # another tournament
    new = held.eval_calls[before:]
    base = gates.model_label(BASE, "rev-base")
    assert sorted(label for _, label, bench, _ in new if bench == "heldout:if") == sorted(
        [base, gates.model_label(Y, "rev-y1")]
    )  # never reused from another tournament (its split is the tournament's own)
    assert [label for _, label, bench, _ in new if bench == "maths"] == [gates.model_label(Y, "rev-y1")]  # public: reused
    assert run.per_benchmark["heldout:if"]["boss_vector_from_tournament"] == TID2
    assert run.per_benchmark["maths"]["boss_vector_from_tournament"] == TID


@pytest.mark.prod_gates
async def test_a_reused_boss_vector_on_another_eval_set_fingerprint_is_evaluated_again_here(boss_store):
    store = boss_store
    await _boss_done(store, REF, X)
    store.fingerprint = "other chat template"
    before = len(store.eval_calls)
    run = await _boss_done(store, REF, Y, tid=TID2)
    ref = gates.model_label(REF, "rev-ref")
    assert sorted(bench for _, label, bench, _ in store.eval_calls[before:] if label == ref) == sorted(CROWN)
    assert run.failed is None and {row["boss_vector_from_tournament"] for row in run.per_benchmark.values()} == {TID2}


@pytest.mark.prod_gates
async def test_a_held_out_if_gate_eval_is_given_its_gate_key_for_extra_id_records(held, monkeypatch):
    """The held-out IF gate's records carry extra.id: the eval must be given the gate key (eval_key) so sharding reads
    extra.id, not the default maths key extra.task_id."""
    store_eval = sharded_eval.run_sharded_grpo_eval
    keys = []

    async def run_eval(task, repo, plan, records, seed_key, eval_key=None, **kwargs):
        sharded_eval.shard_records(records, plan, eval_key)  # raises when the key is missing: IF ids are under extra.id
        keys.append(eval_key)
        return await store_eval(task, repo, plan, records, seed_key, **kwargs)

    monkeypatch.setattr(sharded_eval, "run_sharded_grpo_eval", run_eval)
    key = stages.gate_eval_key(2, gates.GATE_BENCHMARK_INDEX["heldout:if"])
    records = await held_records(held, key)
    with pytest.raises(evals.SideEvalError):
        sharded_eval.shard_records(records, [_split_ids("if", "gate_r2")])  # the default key finds none of them
    run = await _until_done(held, 2, X, Y, benchmarks=("heldout:if",))
    assert run.failed is None and keys == [key, key]


async def held_records(held, key):
    gate_set = await gates.build_heldout_gate_set(TID, 2, "heldout:if", held.config)
    assert json.loads(gate_set.records[0]["extra_data"]).keys() >= {"id"}
    return gate_set.records


@pytest.mark.prod_gates
async def test_week_one_stores_the_finalists_vectors_and_they_are_the_boss_s_next_week(boss_store):
    store = boss_store
    store.rates[(REF, "beyond_aime")] = 0.2
    names = gates.boss_benchmarks(FINAL)
    week1 = await _until_done(store, FINAL, None, REF, benchmarks=names)  # no boss: the finalist alone
    assert week1.failed is None and week1.vectors == {}
    ref = gates.model_label(REF, "rev-ref")
    assert {label for _, label, _, _ in store.eval_calls} == {ref}
    assert sorted(bench for _, _, bench, _ in store.eval_calls) == sorted(CROWN)
    assert all("boss_mean" not in row and row["challenger_model"] == ref for row in week1.per_benchmark.values())
    assert week1.per_benchmark["beyond_aime"]["challenger_mean"] == 0.2  # the challenger's own mean, for the score terms

    before = len(store.eval_calls)
    week2 = await _boss_done(store, REF, X, tid=TID2)  # REF now holds: its stored week-1 vectors are the boss's
    assert {label for _, label, _, _ in store.eval_calls[before:]} == {gates.model_label(X, "rev-x1")}
    assert {row["boss_vector_from_tournament"] for row in week2.per_benchmark.values()} == {TID}
    assert week2.per_benchmark["beyond_aime"]["boss_mean"] == 0.2
    assert set(week2.vectors) == set(CROWN)
    challenger, boss = week2.vectors["beyond_aime"]
    assert len(challenger) == len(boss) == SIZE and sum(boss) / SIZE == 0.2


def test_build_gate_set_draws_beyond_aime_as_maths_answer_records():
    pools = _pools()
    gate_set = gates.build_gate_set("beyond_aime", 7, {"beyond_aime": lambda: pools["beyond_aime"]})
    assert gate_set.reward_function.reward_func == math_answer_reward_function().reward_func
    extra = json.loads(gate_set.records[0]["extra_data"])
    assert extra["benchmark"] == "beyond_aime" and extra["answer"] == str(int(extra["task_id"]) + 1)


def test_the_beyond_aime_loader_reads_the_pinned_revision_and_keys_rows_by_index(monkeypatch):
    import datasets

    calls = []

    def load_dataset(dataset_id, split=None, revision=None):
        calls.append((dataset_id, split, revision))
        return [{"problem": "Find k.", "answer": 3}, {"problem": "Find n.", "answer": 12}]

    monkeypatch.setattr(datasets, "load_dataset", load_dataset)
    from ops.tools.benchmarks import maths

    items = maths.load_beyond_aime_items()
    assert calls == [("ByteDance-Seed/BeyondAIME", "test", bcst.BEYOND_AIME_REVISION)]
    assert [(item.id, item.data["answer"]) for item in items] == [("0", "3"), ("1", "12")]
    assert items[0].prompt.startswith("Find k.") and "\\boxed{}" in items[0].prompt
    assert gates.GATE_LOADERS["beyond_aime"] is maths.load_beyond_aime_items
    assert gates.GATE_SIZES["beyond_aime"] == bcst.BEYOND_AIME_PROBLEMS == 100


# ---- the crown rule (the main tournaments' crown.py on one paired head-to-head per benchmark)


def _run_with(vectors: dict[str, tuple[list[float], list[float]]], errors: dict[str, str] | None = None) -> gates.GateRun:
    names = list(vectors) + list(errors or {})
    run = gates.GateRun(round_number=FINAL, benchmarks=names, vectors=vectors)
    for name, error in (errors or {}).items():
        run.per_benchmark[name] = {"error": error}
    return run


N_ITEMS = 400


def _items(solved: int, offset: int = 0) -> list[float]:
    """Per-item scores: items offset..offset+solved-1 solved (1.0), the rest not (0.0)."""
    return [1.0 if offset <= i < offset + solved else 0.0 for i in range(N_ITEMS)]


WIN = (_items(300), _items(200))  # the finalist solves every item the boss does, and 100 more
LEVEL = (_items(200), _items(200))  # identical: a draw, level with the boss
AHEAD = (_items(201), _items(200))  # one item more: strictly ahead, not a win
LOSS = (_items(200), _items(300))  # the boss takes it on the paired test


def test_crown_head_to_heads_are_the_main_tournaments_grpo_rule():
    outcomes = {
        name: gates.crown_head_to_head(name, *pair).outcome.value
        for name, pair in {"win": WIN, "level": LEVEL, "ahead": AHEAD, "loss": LOSS}.items()
    }
    assert outcomes == {"win": "win", "level": "within_larger", "ahead": "within_smaller", "loss": "beyond"}


@pytest.mark.parametrize(
    "pairs,crowned",
    [
        ((WIN,) * 7, True),
        ((WIN,) * 6 + (LEVEL,), True),  # one non-win within the allowance
        ((WIN,) * 5 + (LEVEL, AHEAD), True),  # two non-wins, one strictly ahead
        ((WIN,) * 5 + (LEVEL, LEVEL), False),  # two non-wins, neither ahead
        ((WIN,) * 4 + (AHEAD, AHEAD, AHEAD), False),  # three non-wins
        ((WIN,) * 6 + (LOSS,), False),  # a non-win beyond the allowance
    ],
)
def test_the_crown_rule_over_the_benchmarks(pairs, crowned):
    run = _run_with({name: pair for name, pair in zip(CROWN_RULE, pairs)})
    verdict, results, missing = gates.crown_rule(run)
    assert verdict.crowned is crowned and len(results) == len(CROWN_RULE) == t_cst.CROWN_TASKS and missing == {}
    record = gates.crown_record(verdict, results, missing)
    assert record["crowned"] is crowned and set(record["benchmarks"]) == set(CROWN_RULE)
    assert all(set(row) == {"outcome", "improvement", "deficit", "reason"} for row in record["benchmarks"].values())


def test_a_crown_benchmark_that_failed_closed_rules_the_crown_out():
    # Six wins and no ifbench result: never counted for the challenger (not a win, not a head-to-head): no crown.
    run = _run_with({name: WIN for name in CROWN_RULE[:6]}, errors={"ifbench": "the eval failed 3 times"})
    verdict, results, missing = gates.crown_rule(run)
    assert verdict.crowned is False and verdict.crowned_if_complete is False
    assert missing == {"ifbench": "the eval failed 3 times"} and "ifbench" in verdict.reason
    assert [result.label for result in results] == list(CROWN_RULE[:6])  # no "beyond" made up for it
    record = gates.crown_record(verdict, results, missing)
    assert record["crowned"] is False
    assert record["benchmarks"]["ifbench"] == {
        "outcome": gates.CROWN_NOT_RUN,
        "improvement": None,
        "deficit": None,
        "reason": "the eval failed 3 times",
    }


def test_fewer_crown_benchmarks_than_the_rule_s_seven_are_never_a_crown():
    # crown_verdict alone counts the two not run as wins ("can still be crowned"); the Cascade crown never does.
    run = _run_with({name: WIN for name in CROWN_RULE[:5]})
    verdict, results, missing = gates.crown_rule(run)
    assert verdict.decided == 5 and verdict.crowned is False and verdict.crowned_if_complete is False
    assert "exactly 7" in verdict.reason and missing == {}


@pytest.mark.parametrize(
    "vectors",
    [
        ([], _items(200)),  # no challenger items
        (_items(300), []),  # no boss items: grpo_head_to_head would call it a win
        (_items(300), _items(200)[:10]),  # not paired item by item
    ],
)
def test_a_crown_benchmark_with_an_incomplete_result_rules_the_crown_out(vectors):
    run = _run_with({**{name: WIN for name in CROWN_RULE[:6]}, "ifbench": vectors})
    verdict, results, missing = gates.crown_rule(run)
    assert verdict.crowned is False and set(missing) == {"ifbench"} and "incomplete" in missing["ifbench"]
    assert len(results) == 6


# ---- park mode (the final from week 2), persistent attempts, background runs, TB2 verification


async def _park_step(store, boss, candidate, tid=TID):
    return await gates.run_round_gates(
        tid, FINAL, boss, candidate, store.config, benchmarks=gates.boss_benchmarks(FINAL), park=True
    )


@pytest.fixture
def alerts(monkeypatch):
    sent = []

    async def alert(config, message):
        sent.append(message)

    monkeypatch.setattr(gates, "alert_operators", alert)
    return sent


async def test_park_mode_never_closes_on_a_failing_boss_eval_it_alerts_then_parks(store, alerts, in_memory_benchmark_attempts):
    store.fail[BASE] = 100  # the boss's eval keeps failing: that must never decide the crown
    for _ in range(gates.GATE_PARK_AFTER + 3):
        assert await _park_step(store, BASE, X) is None
    boss = gates.model_label(BASE, "rev-base")
    states = {label: d for (t, r, k, label), d in in_memory_benchmark_attempts.items() if label == boss}
    assert states and all(d["failures"] == gates.GATE_PARK_AFTER and d["parked"] for d in states.values())
    assert any("failed 3 times" in message for message in alerts)
    assert any("PARKED" in message for message in alerts)
    calls = len(store.eval_calls)
    assert await _park_step(store, BASE, X) is None and len(store.eval_calls) == calls  # parked: no more tries
    # an operator retry (final_operator retry) resets the counts: the boss is evaluated again and the crown can run
    store.fail[BASE] = 0
    assert await gates.reset_gate_attempts(TID, store.config.psql_db) > 0
    run = None
    for _ in range(4):
        run = await _park_step(store, BASE, X)
        if run is not None:
            break
    assert run is not None and run.failed is None and set(run.vectors) == set(run.benchmarks)


async def test_park_mode_parks_on_a_condition_no_retry_mends(store, alerts, monkeypatch):
    monkeypatch.setattr(bcst, "GATE_TB2_ENABLED", True)  # no TB2 runner configured
    monkeypatch.setattr(gates, "tb2_runner", lambda db=None: None)
    for _ in range(3):
        assert await _park_step(store, BASE, X) is None
    assert len([m for m in alerts if "PARKED on tb2" in m]) == 1  # alerted once, not every cycle


async def test_failure_counts_survive_a_restart_and_back_off(store, monkeypatch, in_memory_benchmark_attempts):
    monkeypatch.setattr(gates, "GATE_RETRY_BASE_S", 3600.0)
    store.fail[X] = 100
    assert await _until_step(store) is None
    calls = len(store.eval_calls)
    monkeypatch.setattr(gates, "_SET_CACHE", {})  # a restart: nothing in memory but the database rows
    monkeypatch.setattr(gates.benchmark_jobs, "_JOBS", {})
    assert await _until_step(store) is None and len(store.eval_calls) == calls  # in its backoff: not tried again
    rows = [d for (t, r, k, label), d in in_memory_benchmark_attempts.items() if label == gates.model_label(X, "rev-x1")]
    assert rows and all(d["failures"] == 1 and d["next_retry_at"] for d in rows)
    assert gates.retry_delay_s(1) == 3600.0 and gates.retry_delay_s(10) == gates.GATE_RETRY_MAX_S


async def _until_step(store):
    return await gates.run_round_gates(TID, 1, BASE, X, store.config, benchmarks=machinery(1))


async def test_a_gate_eval_is_a_background_run_the_step_only_polls(store, monkeypatch):
    import asyncio

    release = asyncio.Event()
    real = gates.sharded_eval.run_sharded_grpo_eval

    async def slow(*args, **kwargs):
        await release.wait()
        return await real(*args, **kwargs)

    monkeypatch.setattr(gates.sharded_eval, "run_sharded_grpo_eval", slow)
    monkeypatch.setattr(gates.benchmark_jobs, "GRACE_S", 0.0)
    assert await _until_step(store) is None  # started, not waited on
    assert await _until_step(store) is None  # still running: not started twice
    assert len(gates.benchmark_jobs.running("gate:")) == 2 * len(machinery(1))  # both models, each benchmark
    release.set()
    await asyncio.sleep(0.05)
    run = await _until_step(store)  # the runs stored their vectors themselves: the step finds them
    assert run is not None and run.failed is None and gates.benchmark_jobs.running() == []


async def test_week_one_skips_tb2(tb2_store):
    store = tb2_store
    run = await _until_done(store, FINAL, None, X, benchmarks=gates.boss_benchmarks(FINAL))
    assert run.failed is None and run.per_benchmark["tb2"] == {"skipped": gates.TB2_NO_BOSS_SKIP}
    assert store.tb2.calls == []  # no rental for a run no later week would use


class VerifyingTB2Runner(FakeTB2Runner):
    """A Lium-like runner: its first node may lie; verify runs the slice on another node (the true rates)."""

    def __init__(self):
        super().__init__()
        self.lie: dict[str, float] = {}  # repo -> the rate the first node reports
        self.verify_calls = []

    async def evaluate(self, repo, revision, task_ids, runs):
        true = self.rates.get(repo, 0.4)
        self.rates[repo] = self.lie.get(repo, true)
        try:
            evaluation = await super().evaluate(repo, revision, task_ids, runs)
        finally:
            self.rates[repo] = true
        evaluation.node = {"executor_id": f"exec-{repo}", "host": "10.0.0.1"}
        return evaluation

    async def verify(self, repo, revision, task_ids, runs, first_run=0, exclude=None):
        self.verify_calls.append((repo, tuple(task_ids), runs, first_run, exclude))
        evaluation = await super().evaluate(repo, revision, task_ids, runs)
        evaluation.node = {"executor_id": "other", "host": "10.0.0.2"}
        return evaluation


@pytest.fixture
def verifying(tb2_store, monkeypatch):
    runner = VerifyingTB2Runner()
    monkeypatch.setattr(gates, "TB2_RUNNER", runner)
    tb2_store.tb2 = runner
    return tb2_store


async def test_tb2_runs_are_verified_on_a_second_node_on_a_random_slice(verifying, alerts):
    store = verifying
    run = None
    for _ in range(6):
        run = await _park_step(store, BASE, X)
        if run is not None:
            break
    assert run is not None and run.failed is None and "tb2" in run.vectors
    assert len(store.tb2.verify_calls) == 2
    for repo, slice_ids, runs, first_run, exclude in store.tb2.verify_calls:
        assert len(slice_ids) == bcst.TB2_VERIFY_TASKS and runs == bcst.TB2_VERIFY_RUNS
        assert first_run == gates.TB2_VERIFY_FIRST_RUN and exclude == {"executor_id": f"exec-{repo}", "host": "10.0.0.1"}
    checks = [r for r in store.benchmarks if r["benchmark"] == gates.TB2_VERIFY_BENCHMARK]
    assert {r["details"]["status"] for r in checks} == {gates.TB2_VERIFY_AGREES}


async def test_a_node_that_reports_made_up_tb2_rewards_is_held_for_a_person(verifying, alerts):
    store = verifying
    store.tb2.rates[X], store.tb2.lie[X] = 0.0, 1.0  # the challenger's node reports passes it never had
    for _ in range(6):
        assert await _park_step(store, BASE, X) is None
    held = [r for r in store.benchmarks if r["benchmark"] == gates.TB2_VERIFY_BENCHMARK and r["details"]["status"] == "held"]
    assert [r["hotkey"] for r in held] == [gates.model_label(X, "rev-x1")]
    assert any("PARKED on tb2" in m and "disagrees" in m for m in alerts)
    non_park = await _boss_step(store, BASE, X)  # outside park mode the same is a closed gate
    assert non_park.failed == "tb2" and "held for a person" in non_park.per_benchmark["tb2"]["error"]


def test_the_tb2_slice_check():
    assert gates.tb2_slice_agrees([1.0, 0.0, 1.0, 0.0], [1.0, 0.0, 2 / 3, 1 / 3])[0] is True
    assert gates.tb2_slice_agrees([1.0] * 8, [0.0] * 8)[0] is False
    assert gates.tb2_slice_agrees([1.0, None, None, None], [1.0, 1.0, None, None])[0] is None
    drawn = gates.draw_tb2_slice([f"t{i}" for i in range(30)], 8)
    assert len(drawn) == 8 and drawn == sorted(drawn, key=lambda t: int(t[1:]))


# ---- round 1's MMLU-Pro term: a per-tournament draw, none of the crown's items; a failure on our side is held


def test_the_mmlu_pro_term_is_drawn_per_seed_and_never_shares_an_item_with_the_crown_set(monkeypatch):
    pools = _pools()
    loaders = {name: (lambda items=items: list(items)) for name, items in pools.items()}
    monkeypatch.setattr(gates, "GATE_SIZES", {**gates.GATE_SIZES, "mmlu_pro": 5})
    crown = gates.build_gate_set("mmlu_pro", gates.public_gate_seed(), loaders)
    one = gates.build_mmlu_pro_term_set("seed-a", loaders)
    assert len(one.question_ids) == 5 and set(one.question_ids).isdisjoint(crown.question_ids)
    assert one.seed == gates.term_draw_seed("seed-a") and one.excluded_set_hash == crown.set_hash
    assert gates.build_mmlu_pro_term_set("seed-a", loaders).question_ids == one.question_ids  # recomputable from the seed
    draws = {tuple(gates.build_mmlu_pro_term_set(f"seed-{n}", loaders).question_ids) for n in range(6)}
    assert len(draws) > 1 and all(set(d).isdisjoint(crown.question_ids) for d in draws)  # a new draw each tournament
    extra = json.loads(one.records[0][gates.STANDARD_GRPO_EXTRA_COLUMN])
    assert extra["benchmark"] == gates.MMLU_PRO_TERM and extra["answer"] == "B"
    assert one.reward_function.reward_func == gates.GATE_REWARDS["mmlu_pro"]().reward_func
    monkeypatch.setattr(gates, "GATE_SIZES", {**gates.GATE_SIZES, "mmlu_pro": 11})  # 20 items: 11 + 11 do not fit
    with pytest.raises(gates.GateSetError, match="outside the crown set"):
        gates.build_mmlu_pro_term_set("seed-a", loaders)
    assert gates.tournament_own_set(gates.MMLU_PRO_TERM) and not gates.tournament_own_set("mmlu_pro")


def _if_pool(monkeypatch, seed="if-seed"):
    async def get_pool(tid, db, split=None, stage=None):
        assert stage == gates.TERM_DRAW_STAGE
        return [{"question_id": f"q{i}", "seed": seed, "split": "r1"} for i in range(3)] if seed else []

    monkeypatch.setattr(gates.side_sql, "get_side_pool", get_pool)


async def _term_step(store, candidate=X):
    return await gates.run_round_gates(
        TID, 1, None, candidate, store.config, benchmarks=(gates.MMLU_PRO_TERM,), park=True, charge_repo=True
    )


async def test_the_mmlu_pro_term_row_records_its_draw_and_is_the_tournaments_own(
    store, monkeypatch, in_memory_benchmark_attempts
):
    _if_pool(monkeypatch)
    monkeypatch.setitem(gates.GATE_SIZES, "mmlu_pro", 5)
    run = None
    for _ in range(4):
        run = await _term_step(store)
        if run is not None:
            break
    row = run.per_benchmark[gates.MMLU_PRO_TERM]
    expected = gates.build_mmlu_pro_term_set("if-seed", gates.GATE_LOADERS)
    assert row["seed"] == gates.term_draw_seed("if-seed") and row["set_hash"] == expected.set_hash
    assert row["excluded_set_hash"] == expected.excluded_set_hash and row["n_items"] == 5
    key = gates.gate_key(1, gates.MMLU_PRO_TERM)
    assert [ids for ids in (r["question_ids"] for r in store.sets[(TID, key)])] == expected.plan  # the ids are stored
    assert all(TID in call[3] for call in store.eval_calls)  # the sampling seed key names the tournament
    assert store.lookups == []  # never looked up in another tournament


async def test_the_mmlu_pro_term_waits_for_the_if_pool_seed(store, monkeypatch, alerts, in_memory_benchmark_attempts):
    _if_pool(monkeypatch, seed=None)
    assert await _term_step(store) is None and store.eval_calls == []


async def test_a_term_eval_failing_on_our_side_is_held_then_parked_never_a_result(
    store, monkeypatch, alerts, in_memory_benchmark_attempts
):
    _if_pool(monkeypatch)
    store.fail[X] = 100  # a shard failure: ours
    for _ in range(gates.GATE_PARK_AFTER + 2):
        assert await _term_step(store) is None
    assert any("Round 1 waits" in m and "terms-retry" in m for m in alerts)
    assert any("round 1 is PARKED" in m for m in alerts)


async def test_a_term_eval_the_evaluator_charges_to_the_model_gives_an_error_row_after_the_attempts(
    store, monkeypatch, alerts, in_memory_benchmark_attempts
):
    from validator.evaluation.errors import RepoEvaluationFailed

    _if_pool(monkeypatch)

    async def repo_fails(*args, **kwargs):
        try:
            raise RepoEvaluationFailed("the model has no full weights")
        except RepoEvaluationFailed as error:
            raise evals.ShardCombineError("shard 0 failed") from error

    monkeypatch.setattr(sharded_eval, "run_sharded_grpo_eval", repo_fails)
    run = None
    for _ in range(bcst.GATE_EVAL_ATTEMPTS + 2):
        run = await _term_step(store)
        if run is not None:
            break
    row = run.per_benchmark[gates.MMLU_PRO_TERM]
    assert row["repo_fault"] is True and "model's own failure" in row["error"]
    assert not any("PARKED" in m for m in alerts)


async def test_two_players_parked_on_one_term_are_each_alerted_once(store, monkeypatch, alerts, in_memory_benchmark_attempts):
    """Every player's term step runs at once on the same key; each park has its own record, so no cycle re-alerts."""
    import asyncio

    _if_pool(monkeypatch)
    store.fail[X] = store.fail[Y] = 1000  # shard failures: ours
    for _ in range(gates.GATE_PARK_AFTER + 2):
        await asyncio.gather(_term_step(store, X), _term_step(store, Y))
    parked = [m for m in alerts if "PARKED" in m]
    assert len(parked) == 2
    for _ in range(10):
        assert await asyncio.gather(_term_step(store, X), _term_step(store, Y)) == [None, None]
    assert len([m for m in alerts if "PARKED" in m]) == 2


# ---- round 1's MCQ term: its row records the draw, the records hash and the cells; a missing harder-source file holds the term


def _mcq_loaders(monkeypatch):
    from tests.validator.side_tournament.test_r1_answer_items import LOADERS

    monkeypatch.setitem(gates.GATE_LOADERS, "mmlu_pro", LOADERS["mmlu_pro"])
    monkeypatch.setitem(gates.GATE_LOADERS, "gpqa", LOADERS["gpqa"])
    monkeypatch.setitem(gates.GATE_LOADERS, "supergpqa", LOADERS["supergpqa"])
    monkeypatch.setitem(gates.GATE_SIZES, "mmlu_pro", 500)
    gates._SET_CACHE.clear()
    return LOADERS


async def _mcq_step(store, candidate=X):
    return await gates.run_round_gates(
        TID, 1, None, candidate, store.config, benchmarks=(gates.MCQ_TERM,), park=True, charge_repo=True
    )


@pytest.mark.parametrize("hard", bcst.MCQ_TERM_HARD_SOURCES)
async def test_the_mcq_term_row_records_its_draw_records_hash_and_cells(store, monkeypatch, in_memory_benchmark_attempts, hard):
    _if_pool(monkeypatch)
    loaders = _mcq_loaders(monkeypatch)
    monkeypatch.setattr(bcst, "MCQ_TERM_HARD_SOURCE", hard)
    store.rates[(X, gates.MCQ_TERM)] = 0.4
    run = None
    for _ in range(4):
        run = await _mcq_step(store)
        if run is not None:
            break
    row = run.per_benchmark[gates.MCQ_TERM]
    expected = gates.build_mcq_term_set("if-seed", loaders)
    assert row["seed"] == gates.term_draw_seed("if-seed") and row["set_hash"] == expected.set_hash
    assert row["records_hash"] == expected.records_hash and row["excluded_set_hash"] == expected.excluded_set_hash
    assert row["n_items"] == 450 and row["challenger_mean"] == pytest.approx(0.4)
    cells = row["cells"]
    names = gates.mcq_cell_names(hard)
    assert {name: cells[name]["n"] for name in names} == {
        "mmlu_pro:plain": 150, "mmlu_pro:ruled": 150, f"{hard}:plain": 75, f"{hard}:ruled": 75
    }  # fmt: skip
    # the fake solves the first 40% of the plan: the cells, read in the plan's order, recombine to the mean
    solved = set(expected.question_ids[:180])
    for name in names:
        ids = [q for q in expected.question_ids if expected.cells[q] == name]
        assert cells[name]["mean"] == pytest.approx(sum(q in solved for q in ids) / len(ids))
    total = sum(cells[name]["mean"] * cells[name]["n"] for name in names)
    assert total / 450 == pytest.approx(row["challenger_mean"])
    assert store.lookups == [] and all(TID in call[3] for call in store.eval_calls)  # the tournament's own set


@pytest.mark.parametrize("hard", bcst.MCQ_TERM_HARD_SOURCES)
async def test_a_harder_source_file_that_cannot_be_loaded_holds_the_mcq_term_then_parks_it_never_a_0(
    store, monkeypatch, alerts, in_memory_benchmark_attempts, hard
):
    from ops.tools.benchmarks import gpqa
    from ops.tools.benchmarks import supergpqa

    _if_pool(monkeypatch)
    _mcq_loaders(monkeypatch)
    monkeypatch.setattr(bcst, "MCQ_TERM_HARD_SOURCE", hard)
    gates._SET_CACHE.clear()
    monkeypatch.delenv(bcst.GPQA_PATH_ENV, raising=False)
    monkeypatch.delenv(bcst.SUPERGPQA_PATH_ENV, raising=False)
    real = {"gpqa": gpqa.load_items, "supergpqa": supergpqa.load_items}
    monkeypatch.setitem(gates.GATE_LOADERS, hard, real[hard])  # the real loader: no file configured
    for _ in range(gates.GATE_PARK_AFTER + 2):
        assert await _mcq_step(store) is None  # held, never a row
    assert store.eval_calls == []
    assert any("PARKED" in m for m in alerts)

"""The side tournament's benchmark gates (validator/side_tournament/gates.py, build plan C7).

The database, the hub and the eval pods are fakes: side_sql is an in-memory store, hub revisions come from a dict, and
run_sharded_grpo_eval scores each record from a per-model table. The item pools are small fixtures (no download).
"""

import json
from types import SimpleNamespace

import pytest

from ops.tools.benchmarks import constants as bcst
from ops.tools.benchmarks.common import BenchmarkItem
from validator.side_tournament import driver
from validator.side_tournament import evals
from validator.side_tournament import gates
from validator.side_tournament import sharded_eval
from validator.side_tournament import stages
from validator.tasks.rewards.code_tests import code_tests_reward_function
from validator.tasks.rewards.if_checks import if_constraints_reward_function
from validator.tasks.rewards.math_answer import math_answer_reward_function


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
        "mmlu_pro": [
            BenchmarkItem(f"{i}", f"Q{i}", {"question": f"Q{i}", "answer": "B", "n_options": 4, "category": None})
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
        self.fail: dict[str, int] = {}  # repo -> evals left to fail
        self.fingerprint = "fp"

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

        async def hub_revision(repo):
            return self.revisions[repo]

        async def run_eval(task, repo, plan, records, seed_key, resolve_revision=None, ledger=None, **_):
            await resolve_revision(repo)  # the pinned revision: raises when the repo moved
            benchmark = json.loads(records[0]["extra_data"])["benchmark"]
            self.eval_calls.append((ledger.round_number, ledger.hotkey, benchmark, seed_key))
            if self.fail.get(repo, 0) > 0:
                self.fail[repo] -= 1
                raise evals.ShardCombineError("shard 0 failed")
            shards = sharded_eval.shard_records(records, plan)  # every planned question is a record
            assert task.reward_functions[0].reward_func == gates.GATE_REWARDS[benchmark]().reward_func
            results = []
            for index, (planned, rows) in enumerate(zip(plan, shards)):
                ids = [sharded_eval.record_question_id(row) for row in rows]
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
        monkeypatch.setattr(sharded_eval, "hub_revision", hub_revision)
        monkeypatch.setattr(sharded_eval, "run_sharded_grpo_eval", run_eval)
        monkeypatch.setattr(gates, "GATE_LOADERS", {name: (lambda items=items: list(items)) for name, items in pools.items()})
        monkeypatch.setattr(gates, "GATE_SIZES", {name: SIZE for name in pools})
        return SimpleNamespace(psql_db=object())


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(gates, "_SET_CACHE", {})
    monkeypatch.setattr(gates, "_FAILED_EVALS", {})
    monkeypatch.setattr(bcst, "GATE_TB2_ENABLED", False)


@pytest.fixture
def store(monkeypatch):
    s = Store()
    s.config = s.install(monkeypatch)
    return s


async def _until_done(store, round_number, start, candidate, calls=6):
    for _ in range(calls):
        run = await gates.run_round_gates(TID, round_number, start, candidate, store.config)
        if run is not None:
            return run
    raise AssertionError("the gates did not finish")


# ---- gate sets


def test_round_benchmarks_are_the_bot_defaults():
    assert gates.round_benchmarks(1) == ("maths", "lcb", "mmlu_pro")  # R1 (IF): never ifeval, the trained skill
    assert gates.round_benchmarks(2) == ("ifeval", "lcb", "mmlu_pro")
    assert gates.round_benchmarks(stages.SIDE_FINAL_ROUND_NUMBER) == ("ifeval", "maths", "mmlu_pro")
    assert bcst.GATE_TB2_ENABLED is False


def test_tb2_joins_the_final_only_when_enabled(monkeypatch):
    monkeypatch.setattr(bcst, "GATE_TB2_ENABLED", True)
    assert gates.round_benchmarks(stages.SIDE_FINAL_ROUND_NUMBER) == ("ifeval", "maths", "mmlu_pro", "tb2")
    assert "tb2" not in gates.round_benchmarks(1) + gates.round_benchmarks(2)


def test_build_gate_set_is_a_seeded_draw_of_grpo_records_with_the_matching_reward(monkeypatch):
    pools = _pools()
    monkeypatch.setattr(gates, "GATE_SIZES", {name: SIZE for name in pools})
    loaders = {name: (lambda items=items: list(items)) for name, items in pools.items()}
    reversed_loaders = {name: (lambda items=items: list(reversed(items))) for name, items in pools.items()}
    factories = {
        "ifeval": if_constraints_reward_function,
        "lcb": code_tests_reward_function,
        "maths": math_answer_reward_function,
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


def test_build_gate_set_refuses_tb2_empty_pools_and_repeated_ids():
    with pytest.raises(gates.GateSetError, match="C8"):
        gates.build_gate_set("tb2", 1, {})
    with pytest.raises(gates.GateSetError, match="empty"):
        gates.build_gate_set("maths", 1, {"maths": list})
    twice = [BenchmarkItem("a", "p", {"answer": "1"})] * 2
    with pytest.raises(gates.GateSetError, match="repeats"):
        gates.build_gate_set("maths", 1, {"maths": lambda: twice})


def test_gate_allowance_uses_the_figure_else_the_binomial_placeholder(monkeypatch):
    assert gates.gate_allowance("tb2", 30) == bcst.BENCHMARK_ALLOWANCES["tb2"]
    assert gates.gate_allowance("mmlu_pro", 500) == pytest.approx(0.02)  # k = 4 samples per item
    assert gates.gate_allowance("unknown", 500) is None
    monkeypatch.setitem(bcst.GATE_ALLOWANCES, "lcb", 0.03)
    assert gates.gate_allowance("lcb", 100) == 0.03


# ---- run_round_gates


async def test_both_models_are_scored_on_the_same_items_one_step_per_call(store):
    store.rates[(X, "lcb")] = 0.8
    assert await gates.run_round_gates(TID, 1, BASE, X, store.config) is None  # step: plan and evaluate
    keys = {stages.gate_eval_key(1, gates.GATE_BENCHMARK_INDEX[name]) for name in ("maths", "lcb", "mmlu_pro")}
    assert {key for _, key in store.sets} == keys
    assert len(store.eval_calls) == 6  # three sets x two models, all in the one step
    run = await gates.run_round_gates(TID, 1, BASE, X, store.config)
    assert run is not None and run.benchmarks == ["maths", "lcb", "mmlu_pro"] and len(store.eval_calls) == 6
    for name in run.benchmarks:
        key = stages.gate_eval_key(1, gates.GATE_BENCHMARK_INDEX[name])
        rows = store.evals[(TID, key)]
        assert {row["hotkey"] for row in rows} == {gates.model_label(BASE, "rev-base"), gates.model_label(X, "rev-x1")}
        assert len({tuple(row["question_ids"]) for row in rows}) == 1  # the same item ids for both models
        assert len({seed for _, _, bench, seed in store.eval_calls if bench == name}) == 1  # and the same sampling seed
    lcb = run.per_benchmark["lcb"]
    assert (lcb["challenger_mean"], lcb["boss_mean"], lcb["n_items"]) == (0.8, 0.5, SIZE)
    assert run.allowances["lcb"] == pytest.approx(0.115)  # binomial placeholder for 10 items at k = 4
    again = await gates.run_round_gates(TID, 1, BASE, X, store.config)  # idempotent: nothing runs again
    assert again == run and len(store.eval_calls) == 6


async def test_restart_mid_gate_resumes_with_the_missing_eval_only(store, monkeypatch):
    store.fail[X] = 3  # X's three evals fail in the first step; the start model's land
    assert await gates.run_round_gates(TID, 1, BASE, X, store.config) is None
    monkeypatch.setattr(gates, "_SET_CACHE", {})  # a validator restart: nothing in memory
    monkeypatch.setattr(gates, "_FAILED_EVALS", {})
    before = len(store.eval_calls)
    assert await gates.run_round_gates(TID, 1, BASE, X, store.config) is None
    resumed = store.eval_calls[before:]
    assert sorted(bench for _, label, bench, _ in resumed) == ["lcb", "maths", "mmlu_pro"]
    assert {label for _, label, _, _ in resumed} == {gates.model_label(X, "rev-x1")}
    run = await gates.run_round_gates(TID, 1, BASE, X, store.config)
    assert run is not None and all("error" not in row for row in run.per_benchmark.values())


async def test_a_benchmark_that_cannot_be_built_fails_closed(store, monkeypatch):
    def broken():
        raise RuntimeError("no network")

    monkeypatch.setitem(gates.GATE_LOADERS, "lcb", broken)
    run = await gates.run_round_gates(TID, 1, BASE, X, store.config)
    assert run is not None and "no network" in run.per_benchmark["lcb"]["error"]
    assert run.per_benchmark["mmlu_pro"]["error"].startswith("not run")
    outcome = await gates.driver_round_gates(TID, 1, BASE, "h1", X, store.config)
    assert outcome.ran and outcome.passed is False and outcome.gates["reason"].startswith("lcb failed closed")


async def test_tb2_enabled_fails_the_final_closed(store, monkeypatch):
    monkeypatch.setattr(bcst, "GATE_TB2_ENABLED", True)
    run = await _until_done(store, stages.SIDE_FINAL_ROUND_NUMBER, BASE, X)
    assert "C8" in run.per_benchmark["tb2"]["error"]
    from ops.tools.benchmarks.gates import uplift_rule

    allowances = {name: value for name, value in run.allowances.items() if value is not None}
    assert not uplift_rule(run.per_benchmark, tuple(run.benchmarks), allowances).passed


async def test_an_eval_that_keeps_failing_fails_closed(store):
    store.fail[X] = 100
    for _ in range(bcst.GATE_EVAL_ATTEMPTS):
        assert await gates.run_round_gates(TID, 1, BASE, X, store.config) is None
    run = await gates.run_round_gates(TID, 1, BASE, X, store.config)
    assert run is not None and "failed 3 times" in run.per_benchmark["maths"]["error"]
    outcome = await gates.driver_round_gates(TID, 1, BASE, "h1", X, store.config)
    assert outcome.passed is False


async def test_a_hub_error_is_retried_not_a_verdict(store, monkeypatch):
    async def down(repo):
        raise OSError("hub down")

    monkeypatch.setattr(sharded_eval, "hub_revision", down)
    assert await gates.run_round_gates(TID, 1, BASE, X, store.config) is None
    assert store.eval_calls == []


async def test_different_eval_set_fingerprints_fail_closed(store):
    assert await gates.run_round_gates(TID, 1, BASE, X, store.config) is None
    store.fingerprint = "other"
    store.revisions[X] = "rev-x2"  # X re-evaluated on a changed eval set
    assert await gates.run_round_gates(TID, 1, BASE, X, store.config) is None
    run = await gates.run_round_gates(TID, 1, BASE, X, store.config)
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


# ---- the driver hook


def test_the_driver_hook_is_this_module():
    assert driver.ROUND_GATES is gates.driver_round_gates


async def test_driver_hook_applies_no_regression_and_stores_no_mean(store):
    store.rates[(X, "lcb")] = 0.2  # falls 30 points: beyond the 11.5-point placeholder allowance of 10 items
    store.rates[(X, "maths")] = 1.0  # a big gain elsewhere does not buy it back
    assert await gates.driver_round_gates(TID, 1, BASE, "h1", X, store.config) is None
    outcome = await gates.driver_round_gates(TID, 1, BASE, "h1", X, store.config)
    assert isinstance(outcome, driver.GateOutcome) and outcome.ran and outcome.passed is False
    assert outcome.gates["rule"] == "no_regression" and outcome.gates["regressed"] == ["lcb"]
    assert all("challenger_mean" not in row and "boss_mean" not in row for row in outcome.gates["per_benchmark"].values())
    json.dumps(outcome.gates)  # stored as JSONB

    store.rates[(Y, "lcb")] = 0.4  # a 10-point drop: inside the allowance
    assert await gates.driver_round_gates(TID, 1, BASE, "h2", Y, store.config) is None  # the start model is reused
    outcome = await gates.driver_round_gates(TID, 1, BASE, "h2", Y, store.config)
    assert outcome.passed is True and outcome.gates["dropped"] == ["lcb"]

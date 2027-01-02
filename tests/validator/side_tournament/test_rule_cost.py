"""The round 1 winner's rule-cost audit: its paired set (gates.build_rule_cost_set), its numbers (gates.rule_cost_record),
its run on the gates' eval path, its storage (round_terms.run_rule_cost_step: never raises, a failure stored as missing),
the driver running it beside the later rounds without waiting on it, and its place on the tournament details. Information
only: it is never a score term. No network: every pool is a fixture."""

import json
from types import SimpleNamespace

import pytest

from ops.tools.benchmarks import constants as bcst
from ops.tools.benchmarks import mmlu_pro
from ops.tools.side_tournament import answer_item_rules as air
from ops.tools.side_tournament.build_checkable_if import checkable_row
from tests.validator.side_tournament import test_side_gates as side_gates
from tests.validator.side_tournament.test_r1_answer_items import LOADERS
from tests.validator.side_tournament.test_side_gates import TID
from tests.validator.side_tournament.test_side_gates import X
from tests.validator.side_tournament.test_side_gates import _if_pool
from tests.validator.side_tournament.test_side_gates import _mcq_loaders
from validator.side_tournament import driver
from validator.side_tournament import gates
from validator.side_tournament import round_terms
from validator.side_tournament import score_terms
from validator.side_tournament import stages
from validator.tasks.datasets.constants import STANDARD_GRPO_EXTRA_COLUMN
from validator.tasks.datasets.constants import STANDARD_GRPO_PROMPT_COLUMN
from validator.tasks.rewards.answer_rules import answer_rules_reward
from validator.tasks.rewards.answer_rules import answer_rules_reward_function


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(gates, "_SET_CACHE", {})
    monkeypatch.setattr(bcst, "GATE_TB2_ENABLED", False)
    monkeypatch.setattr(gates, "TB2_RUNNER", None)


@pytest.fixture
def store(monkeypatch):
    """The gates tests' fake eval path and tables (test_side_gates.Store)."""
    fake = side_gates.Store()
    fake.config = fake.install(monkeypatch)
    return fake


def checkable(n=12) -> list[tuple[str, str, dict]]:
    out = []
    for i in range(n):
        prompt = f"Tom has {i + 3} apples and buys {i + 4} more at the old mill shop. How many apples has he now?"
        base = {"base_id": f"b{i}", "source": "gsm8k", "source_id": f"s{i}", "prompt": prompt}
        row = checkable_row(base, str(2 * i + 7))
        out.append((row["id"], row["prompt"], json.loads(row["extra"])))
    return out


def _records(gate_set) -> dict[str, tuple[str, dict]]:
    out = {}
    for record in gate_set.records:
        extra = json.loads(record[STANDARD_GRPO_EXTRA_COLUMN])
        out[extra["id"]] = (record[STANDARD_GRPO_PROMPT_COLUMN], extra)
    return out


# ---- the set


def test_the_audit_asks_every_ruled_item_of_round_1_plain_and_ruled_side_by_side():
    term = gates.build_mcq_term_set("if-seed", LOADERS)
    rows = checkable()
    audit = gates.build_rule_cost_set("if-seed", rows, LOADERS)
    ruled_mcq = [qid for qid in term.question_ids if term.cells[qid].endswith(":ruled")]
    assert len(ruled_mcq) == 225
    items = list(dict.fromkeys(pair for pair, _, _ in audit.rule_cost_pairs.values()))
    assert items == ruled_mcq + sorted(qid for qid, _, _ in rows)  # the term's ruled items in its order, then the checkable
    assert len(audit.question_ids) == 2 * (225 + len(rows)) and len(set(audit.question_ids)) == len(audit.question_ids)
    assert audit.question_ids[:2] == [f"{ruled_mcq[0]}:plain", f"{ruled_mcq[0]}:ruled"]
    assert audit.benchmark == gates.RULE_COST and audit.seed == gates.term_draw_seed("if-seed")
    assert audit.excluded_set_hash == term.excluded_set_hash
    assert audit.reward_function.reward_func == answer_rules_reward_function().reward_func
    # recomputable: the same seed, the same set
    again = gates.build_rule_cost_set("if-seed", list(reversed(rows)), LOADERS)
    assert again.records == audit.records and again.records_hash == audit.records_hash
    assert gates.build_rule_cost_set("if-seed-2", rows, LOADERS).records_hash != audit.records_hash


def test_the_ruled_copies_are_the_rounds_items_and_the_plain_copies_the_benchmarks_prompt():
    term = _records(gates.build_mcq_term_set("if-seed", LOADERS))
    rows = {qid: (prompt, extra) for qid, prompt, extra in checkable()}
    audit = gates.build_rule_cost_set("if-seed", list((q, p, e) for q, (p, e) in rows.items()), LOADERS)
    by_id = {item.id: item for item in LOADERS["mmlu_pro"]()}
    for qid, (prompt, extra) in _records(audit).items():
        pair, part, side = audit.rule_cost_pairs[qid]
        assert extra["pair"] == pair and extra["part"] == part and extra["task_id"] == qid == f"{pair}:{side}"
        if part == gates.CHECKABLE_PART:
            base_prompt, base_extra = rows[pair]
            if side == "ruled":
                assert prompt == base_prompt and extra["instruction_ids"] == base_extra["instruction_ids"]
                assert extra["answer_only"] == gates.RULE_COST_ANSWER_ONLY
            else:
                assert prompt == base_extra["stem"] + "\n\n" + air.NUMBER_SENTENCE
                assert "instruction_ids" not in extra and extra["answer"] == base_extra["answer"]
            continue
        week_prompt, week_extra = term[pair]
        if side == "ruled":  # the week's ruled item itself: its prompt, rules and option order
            assert prompt == week_prompt and extra["instruction_ids"] == week_extra["instruction_ids"]
            assert extra["kwargs"] == week_extra["kwargs"] and extra["answer"] == week_extra["answer"]
            assert extra["answer_only"] == gates.RULE_COST_ANSWER_ONLY
        else:  # asked as the benchmark asks it
            assert "instruction_ids" not in extra and prompt.endswith(mmlu_pro.PROMPT_SUFFIX)
            assert extra["answer"] == week_extra["answer"] and extra["n_options"] == week_extra["n_options"]
            if part == "mmlu_pro":
                assert prompt == by_id[pair].prompt


def test_each_copy_grades_as_it_should():
    audit = gates.build_rule_cost_set("if-seed", checkable(), LOADERS)
    records = _records(audit)
    for qid, (prompt, extra) in records.items():
        pair, part, side = audit.rule_cost_pairs[qid]
        gold = extra["answer"]
        right = f"Final answer: {gold}" if part == gates.CHECKABLE_PART else f"The answer is ({gold})."
        if side == "plain":
            assert answer_rules_reward([right], extra_data=[extra]) == [1.0]
            if part != gates.CHECKABLE_PART:  # the benchmark's own grade
                assert answer_rules_reward([right], extra_data=[extra]) == mmlu_pro.mmlu_pro_reward([right], extra_data=[extra])
        else:
            # a right answer with a rule broken keeps almost the whole item: the ruled copy's mean is its answer rate
            score = answer_rules_reward([right + "\n\n" + "x " * 400], extra_data=[extra])[0]
            assert score in (0.0, 1.0, gates.RULE_COST_ANSWER_ONLY)
            assert answer_rules_reward(["I do not know."], extra_data=[extra]) == [0.0]


def test_a_checkable_row_without_its_rules_or_stem_is_refused():
    qid, prompt, extra = checkable(1)[0]
    for broken in ({**extra, "stem": ""}, {**extra, "instruction_ids": []}, {**extra, "answer_kind": "letter"}):
        with pytest.raises(gates.GateSetError, match="not a ruled number question"):
            gates.build_rule_cost_set("if-seed", [(qid, prompt, broken)], LOADERS)


def test_the_audit_is_not_a_score_term_and_has_its_own_key():
    assert gates.RULE_COST not in {t.benchmark for n in stages.CASCADE_ROUND_NUMBERS for t in round_terms.round_terms(n)}
    assert gates.RULE_COST not in {t.benchmark for t in score_terms.R1_TERMS}
    assert gates.GATE_BENCHMARK_INDEX[gates.RULE_COST] == 11 and gates.tournament_own_set(gates.RULE_COST)
    assert gates.gate_key(1, gates.RULE_COST) not in round_terms.term_keys(1)


# ---- the numbers


def test_rule_cost_is_plain_minus_the_answer_rate_under_the_rules_on_the_same_items():
    pairs = {
        "a:plain": ("a", "mmlu_pro", "plain"), "a:ruled": ("a", "mmlu_pro", "ruled"),
        "b:plain": ("b", "supergpqa", "plain"), "b:ruled": ("b", "supergpqa", "ruled"),
        "c:plain": ("c", "checkable", "plain"), "c:ruled": ("c", "checkable", "ruled"),
    }  # fmt: skip
    ids = list(pairs)
    vector = [1.0, 0.5, 0.75, 0.75, 1.0, 0.0]
    record = gates.rule_cost_record(ids, vector, pairs)
    assert record["n"] == 3 and record["plain_mean"] == pytest.approx(2.75 / 3)
    assert record["ruled_answer_mean"] == pytest.approx(1.25 / 3) and record["rule_cost"] == pytest.approx(0.5)
    assert record["se"] == pytest.approx(0.2886751, abs=1e-6)  # diffs 0.5, 0, 1
    parts = record["parts"]
    assert parts["mmlu_pro"]["rule_cost"] == 0.5 and parts["supergpqa"]["rule_cost"] == 0.0
    assert parts["checkable"]["rule_cost"] == 1.0 and parts["mcq"]["n"] == 2 and parts["mcq"]["rule_cost"] == 0.25
    assert record["answer_rate_bias_max"] == pytest.approx(1 - gates.RULE_COST_ANSWER_ONLY)
    # any order of the plan gives the same numbers
    order = [5, 0, 3, 1, 4, 2]
    assert gates.rule_cost_record([ids[i] for i in order], [vector[i] for i in order], pairs) == record
    with pytest.raises(gates.GateSetError, match="line up"):
        gates.rule_cost_record(ids[:-1], vector[:-1], pairs)
    lone = {"a:plain": ("a", "mmlu_pro", "plain"), "z:plain": ("z", "mmlu_pro", "plain")}
    with pytest.raises(gates.GateSetError, match="lacks"):
        gates.rule_cost_record(list(lone), [1.0, 1.0], lone)


# ---- on the gates' eval path


async def _audit_step(fake, candidate=X):
    return await gates.run_round_gates(TID, 1, None, candidate, fake.config, benchmarks=(gates.RULE_COST,), park=False)


async def test_the_audit_runs_on_the_gates_eval_path_and_its_row_carries_the_numbers(
    store, monkeypatch, in_memory_benchmark_attempts
):
    _if_pool(monkeypatch)
    loaders = _mcq_loaders(monkeypatch)
    rows = checkable()

    async def fake_checkable(tid, config):
        assert tid == TID
        return rows

    monkeypatch.setattr(gates, "RULE_COST_CHECKABLE", fake_checkable)
    store.rates[(X, gates.RULE_COST)] = 0.6
    run = None
    for _ in range(4):
        run = await _audit_step(store)
        if run is not None:
            break
    row = run.per_benchmark[gates.RULE_COST]
    expected = gates.build_rule_cost_set("if-seed", rows, loaders)
    assert row["set_hash"] == expected.set_hash and row["records_hash"] == expected.records_hash
    assert row["n_items"] == 2 * (225 + len(rows))
    key = gates.gate_key(1, gates.RULE_COST)
    assert [c[:3] for c in store.eval_calls] == [(key, gates.model_label(X, "rev-x1"), gates.RULE_COST)] * len(store.eval_calls)
    assert TID in store.eval_calls[0][3]  # the tournament's own seed key
    # the fake solves the first 60% of each shard, in the plan's order: the row's numbers are rule_cost_record's
    plan = [qid for shard in store.sets[(TID, key)] for qid in shard["question_ids"]]
    vector = []
    for shard in store.sets[(TID, key)]:
        n = len(shard["question_ids"])
        vector += [1.0 if i < round(0.6 * n) else 0.0 for i in range(n)]
    assert row["rule_cost"] == gates.rule_cost_record(plan, vector, expected.rule_cost_pairs)


async def test_r1_checkable_reads_round_1_test_records_tagged_checkable(monkeypatch):
    rows = checkable(4)

    async def get_pool(tid, db, split=None, stage=None):
        assert split == "r1" and stage == "if"
        return [{"question_id": qid} for qid, _, _ in rows] + [{"question_id": "plain-1"}]

    async def round_task(tid, n, db):
        assert n == 1
        return SimpleNamespace(ds="side-if:v")

    async def records(config, task, ids, stage=None):
        assert sorted(ids) == sorted([qid for qid, _, _ in rows] + ["plain-1"]) and stage == "if"
        out = [{STANDARD_GRPO_PROMPT_COLUMN: p, STANDARD_GRPO_EXTRA_COLUMN: json.dumps(e)} for _, p, e in rows]
        return out + [{STANDARD_GRPO_PROMPT_COLUMN: "Write a poem.", STANDARD_GRPO_EXTRA_COLUMN: json.dumps({"id": "plain-1"})}]

    monkeypatch.setattr(gates.side_sql, "get_side_pool", get_pool)
    monkeypatch.setattr(gates, "_stage_round_task", round_task)
    monkeypatch.setattr(gates, "HELDOUT_RECORDS", records)
    got = await gates._r1_checkable(TID, SimpleNamespace(psql_db=object()))
    assert [(qid, p) for qid, p, _ in got] == [(qid, p) for qid, p, _ in rows]

    async def no_task(tid, n, db):
        return None

    monkeypatch.setattr(gates, "_stage_round_task", no_task)
    with pytest.raises(gates.GateSetError, match="no task"):
        await gates._r1_checkable(TID, SimpleNamespace(psql_db=object()))


# ---- storage: run_rule_cost_step never raises and never holds


class Bench:
    def __init__(self, monkeypatch):
        self.rows: dict[tuple, dict] = {}
        side = round_terms.side_sql

        async def get(tid, db, benchmark=None, round_number=None):
            return [
                {"hotkey": h, "details": dict(d["details"]), "score": d["score"]}
                for (t, n, h, b), d in self.rows.items()
                if t == tid and (benchmark is None or b == benchmark) and (round_number is None or n == round_number)
            ]

        async def insert(tid, hotkey, benchmark, score, db, details=None, round_number=4, replace=True, **_):
            key = (tid, round_number, hotkey, benchmark)
            if replace or key not in self.rows:
                self.rows[key] = {"score": score, "details": dict(details or {})}

        monkeypatch.setattr(side, "get_side_benchmarks", get)
        monkeypatch.setattr(side, "insert_side_benchmark", insert)
        monkeypatch.setattr(round_terms, "_RULE_COST_STEP_ERRORS", {})


CONFIG = SimpleNamespace(psql_db=object())


def _run(row: dict | None, failed: str | None = None) -> gates.GateRun:
    run = gates.GateRun(round_number=1, benchmarks=[gates.RULE_COST], failed=failed)
    if row is not None:
        run.per_benchmark[gates.RULE_COST] = row
    return run


async def test_a_measured_audit_is_stored_once_with_its_numbers(monkeypatch):
    bench = Bench(monkeypatch)
    numbers = {"n": 375, "plain_mean": 0.7, "ruled_answer_mean": 0.66, "rule_cost": 0.04, "se": 0.012, "parts": {}}
    calls = []

    async def gates_step(tid, round_number, start, repo, config, benchmarks=(), park=False, charge_repo=False):
        calls.append((round_number, start, repo, benchmarks, park, charge_repo))
        return None if len(calls) == 1 else _run({"rule_cost": numbers, "seed": 7, "set_hash": "h", "n_items": 750})

    monkeypatch.setattr(gates, "run_round_gates", gates_step)
    assert await round_terms.run_rule_cost_step(TID, "h1", "org/w", CONFIG) is None  # running
    stored = await round_terms.run_rule_cost_step(TID, "h1", "org/w", CONFIG)
    assert calls == [(1, None, "org/w", (gates.RULE_COST,), False, False)] * 2  # challenger only, never parked
    assert stored["status"] == "measured" and stored["rule_cost"] == 0.04 and stored["hotkey"] == "h1"
    assert stored["set_hash"] == "h" and stored["n_items"] == 750
    row = bench.rows[(TID, 1, "h1", round_terms.RULE_COST_BENCHMARK)]
    assert row["score"] == 0.04
    assert await round_terms.run_rule_cost_step(TID, "h1", "org/w", CONFIG) == stored and len(calls) == 2  # done
    # never a score row: the cut and the ranking read only the score terms' rows
    assert await round_terms.term_totals(TID, 1, None) == {}


async def test_an_audit_that_fails_closed_is_stored_as_missing(monkeypatch):
    bench = Bench(monkeypatch)

    async def gates_step(*args, **kwargs):
        return _run({"error": "the rule_cost eval of gate:org/w@r failed 3 times"}, failed=gates.RULE_COST)

    monkeypatch.setattr(gates, "run_round_gates", gates_step)
    stored = await round_terms.run_rule_cost_step(TID, "h1", "org/w", CONFIG)
    assert stored["status"] == "missing" and "failed 3 times" in stored["error"]
    assert bench.rows[(TID, 1, "h1", round_terms.RULE_COST_BENCHMARK)]["score"] == 0.0


async def test_a_step_that_raises_is_logged_retried_then_stored_as_missing(monkeypatch):
    bench = Bench(monkeypatch)

    async def gates_step(*args, **kwargs):
        raise RuntimeError("the set cannot be built")

    monkeypatch.setattr(gates, "run_round_gates", gates_step)
    for _ in range(round_terms.RULE_COST_MAX_STEP_ERRORS - 1):
        assert await round_terms.run_rule_cost_step(TID, "h1", "org/w", CONFIG) is None
    assert not bench.rows
    stored = await round_terms.run_rule_cost_step(TID, "h1", "org/w", CONFIG)
    assert stored["status"] == "missing" and "cannot be built" in stored["error"]

    async def broken_store(*args, **kwargs):
        raise RuntimeError("db down")

    monkeypatch.setattr(round_terms.side_sql, "get_side_benchmarks", broken_store)
    assert await round_terms.run_rule_cost_step(TID, "h1", "org/w", CONFIG) is None  # never raises


# ---- the driver runs it beside the later rounds and never waits on it


async def test_the_driver_steps_the_audit_after_round_1_and_goes_on_when_it_fails(monkeypatch):
    calls = []
    results = {
        1: {
            "round_number": 1,
            "published_at": "t",
            "winner_hotkey": "h1",
            "winner_repo": "org/w1",
            "advanced_hotkeys": [],
            "carried_forward": False,
            "winner_revision": "r1",
            "start_model_repo": "base",
        },
    }

    async def get_result(tid, n, db):
        return results.get(n)

    async def audit(tid, hotkey, repo, config):
        calls.append((tid, hotkey, repo))
        raise RuntimeError("audit broke")

    async def no_task(tid, n, db):
        return None

    monkeypatch.setattr(driver.side_sql, "get_side_round_result", get_result)
    monkeypatch.setattr(driver, "_round_task_id", no_task)
    monkeypatch.setattr(round_terms, "run_rule_cost_step", audit)
    run = SimpleNamespace(tournament_id=TID, db=object(), config=CONFIG)
    # round 2 has no task yet and round 1 advanced nobody: the driver goes on past the failing audit
    assert await driver._rounds_and_final(run, None, None, None) == "r2-empty"
    assert calls == [(TID, "h1", "org/w1")]
    monkeypatch.setattr(round_terms, "RULE_COST_AUDIT_ENABLED", False)
    assert await driver._rounds_and_final(run, None, None, None) == "r2-empty" and len(calls) == 1
    monkeypatch.setattr(round_terms, "RULE_COST_AUDIT_ENABLED", True)
    results[1]["winner_hotkey"] = None  # carried forward: no winner, nothing to audit
    assert await driver._rounds_and_final(run, None, None, None) == "r2-empty" and len(calls) == 1

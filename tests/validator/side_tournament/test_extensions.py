"""The round cut with extensions: reserve selection, looks, and round_cut's plan / evaluate / decide steps on an in-memory
store. Cascade: round 1 (IF) keeps 8, round 2 (maths) keeps 2; each round reads its own stage's pool only; the boss is
evaluated on every extension but never cut."""

from types import SimpleNamespace

import numpy as np
import pytest

import validator.db.sql.side_tournament as side_sql
from validator.side_tournament import advance
from validator.side_tournament import evals
from validator.side_tournament import extensions
from validator.side_tournament import round_terms


TID = "tourn-x"


def _pool(spare=1500, final=2000, stage="if", split="r1", prefix=""):
    rows = [dict(question_id=f"{prefix}{split}-{i:04d}", split=split) for i in range(500)]
    rows += [dict(question_id=f"{prefix}s-{i:04d}", split="spare") for i in reversed(range(spare))]
    rows += [dict(question_id=f"{prefix}f-{i:04d}", split="final") for i in range(final)]
    return [dict(row, build_id=None, stage=stage, source_ref=f"side-{stage}:v1") for row in rows]


def _cascade_pool(spare=1500):
    """The IF pool (round 1) and the maths pool (round 2) of one tournament: their ids are disjoint."""
    return _pool(spare=spare, final=0) + _pool(spare=spare, final=0, stage="maths", split="r2", prefix="m")


def test_reserve_is_spare_then_final_only_when_available():
    rows = _pool(spare=3, final=2)
    assert extensions.reserve_ids(rows, final_split_available=False) == ["s-0000", "s-0001", "s-0002"]
    assert extensions.reserve_ids(rows, final_split_available=True) == ["s-0000", "s-0001", "s-0002", "f-0000", "f-0001"]


def test_next_extension_skips_used_questions_in_stored_order():
    reserve = extensions.reserve_ids(_pool(), final_split_available=False)
    first = extensions.next_extension_ids(reserve, set())
    assert first == [f"s-{i:04d}" for i in range(500)]
    second = extensions.next_extension_ids(reserve, set(first) | {"s-0700"})
    assert second[0] == "s-0500" and "s-0700" not in second and len(second) == 500
    assert extensions.next_extension_ids(reserve, set(reserve)) == []
    full = extensions.reserve_ids(_pool(), final_split_available=True)
    assert extensions.next_extension_ids(full, set(reserve))[0] == "f-0000"


def test_max_looks_counts_only_the_reserve_left_by_earlier_rounds():
    reserve = extensions.reserve_ids(_pool(), final_split_available=False)
    assert extensions.max_looks(reserve, set()) == 4  # 1500 spare: the round's own set + 3 extensions
    assert extensions.max_looks(extensions.reserve_ids(_pool(), True), set()) == 8
    assert extensions.max_looks(reserve, set(reserve[:500])) == 3
    assert extensions.max_looks(reserve, set(reserve[:1250])) == 2  # a partial block is one more look
    assert extensions.max_looks([], set()) == 1


def test_extension_keys_do_not_meet_round_numbers():
    assert extensions.extension_key(1, 1) == 101 and extensions.extension_key(2, 7) == 207
    with pytest.raises(ValueError):
        extensions.extension_key(3, 1)  # the cascade has no round 3
    with pytest.raises(ValueError):
        extensions.extension_key(4, 1)  # the final has no cut
    with pytest.raises(ValueError):
        extensions.extension_key(1, 0)


# --- round_cut on an in-memory store ---------------------------------------------------------------------------------------


def _bits(p, seed, n):
    return (np.random.default_rng(seed).random(n) < p).astype(float).tolist()


R1_KEEP = advance.ROUND_KEEP[1]  # 8
R2_KEEP = advance.ROUND_KEEP[2]  # 2


def _near_tie(n=500, field=R1_KEEP + 3):
    """The last kept (cut) and the first dropped (next) by mean one answer apart; round 1 keeps R1_KEEP."""
    base = np.random.default_rng(5).random(n) < 0.6
    vecs = {f"top{i}": _bits(0.97, i, n) for i in range(R1_KEEP - 1)}
    vecs["cut"] = base.astype(float).tolist()
    v = base.copy()
    v[np.flatnonzero(base)[:1]] = False
    vecs["next"] = v.astype(float).tolist()
    for i in range(field - R1_KEEP - 1):
        vecs[f"low{i}"] = _bits(0.1, 50 + i, n)
    return vecs


@pytest.fixture
def store(monkeypatch):
    s = SimpleNamespace(
        pool=_cascade_pool(), eval_sets={}, vectors={}, evaluated=[], ext_scores=None, stages=[], terms={}
    )  # terms: round -> {hotkey: term total}

    async def get_pool(tid, db, split=None, stage=None):
        s.stages.append(stage)
        return [dict(r) for r in s.pool if (split is None or r["split"] == split) and (stage is None or r["stage"] == stage)]

    async def get_sets(tid, key, db):
        return [dict(shard=i, question_ids=ids) for i, ids in enumerate(s.eval_sets.get(key, []))]

    async def replace_sets(tid, key, plan, set_hash, db, task_id=None):
        s.eval_sets[key] = plan

    async def vectors(tid, key, db):
        return {h: list(v) for h, v in s.vectors.get(key, {}).items()}

    async def evaluate(tid, n, key, plan, task_id, hotkeys, config, load_records):
        s.evaluated.append((key, sorted(hotkeys)))
        n_q = sum(len(shard) for shard in plan)
        for h in hotkeys:
            s.vectors.setdefault(key, {})[h] = s.ext_scores(h, n_q)

    async def benchmarks(tid, db, benchmark=None, round_number=None):
        return [
            dict(hotkey=h, round_number=n, benchmark=round_terms.SCORE_TERMS_BENCHMARK, details={"term_total": c})
            for n, totals in s.terms.items()
            if round_number in (None, n)
            for h, c in totals.items()
        ]

    monkeypatch.setattr(side_sql, "get_side_benchmarks", benchmarks)
    monkeypatch.setattr(side_sql, "get_side_pool", get_pool)
    monkeypatch.setattr(side_sql, "get_side_eval_sets", get_sets)
    monkeypatch.setattr(side_sql, "replace_side_eval_sets", replace_sets)
    monkeypatch.setattr(evals, "get_round_vectors", vectors)
    monkeypatch.setattr(extensions, "_evaluate_extension", evaluate)
    return s


async def _cut(n=1, final_split_available=False, ignore=frozenset()):
    config = SimpleNamespace(psql_db=object())
    return await extensions.round_cut(
        TID, n, "task-1", config, load_records=None, final_split_available=final_split_available, ignore_hotkeys=ignore
    )


async def test_undecided_cut_plans_an_extension_evaluates_it_and_then_decides(store):
    store.vectors[1] = _near_tie()
    store.ext_scores = lambda h, n: [0.0 if h == "next" or h.startswith("low") else 1.0] * n
    assert await _cut() is None  # undecided: extension 101 planned
    assert store.eval_sets[101] == [[f"s-{i:04d}" for i in range(500)]]
    assert store.evaluated == []
    assert await _cut() is None  # evaluated
    assert store.evaluated == [(101, sorted(store.vectors[1]))]
    cut = await _cut()
    assert cut.status == "decided" and cut.n_questions == 1000
    assert cut.confidence == pytest.approx(advance.look_confidence(4))
    assert "cut" in cut.advanced and "next" not in cut.advanced and len(cut.advanced) == R1_KEEP
    assert await _cut() == cut  # idempotent: nothing more is planned or run
    assert list(store.eval_sets) == [101] and len(store.evaluated) == 1
    assert set(store.stages) == {"if"}  # round 1 reads the IF pool only


async def test_a_miner_missing_on_an_extension_is_evaluated_alone(store):
    store.vectors[1] = _near_tie()
    store.eval_sets[101] = [[f"s-{i:04d}" for i in range(500)]]
    store.vectors[101] = {h: [1.0] * 500 for h in store.vectors[1] if h != "low0"}
    store.ext_scores = lambda h, n: [0.0] * n
    assert await _cut() is None
    assert store.evaluated == [(101, ["low0"])]


async def test_reserve_exhausted_cuts_by_mean(store):
    store.vectors[1] = _near_tie()
    store.ext_scores = lambda h, n: [1.0] * n  # extensions never separate anyone
    for _ in range(3):  # 3 extensions of 500: the spare split
        assert await _cut() is None
        assert await _cut() is None
    assert sorted(store.eval_sets) == [101, 102, 103]
    cut = await _cut()
    assert cut.status == "by_mean" and cut.n_questions == 2000 and len(cut.advanced) == R1_KEEP
    assert not set(store.eval_sets[101][0]) & set(store.eval_sets[103][0])


async def test_no_reserve_cuts_by_mean_at_once(store):
    store.pool = _pool(spare=0, final=2000)
    store.vectors[1] = _near_tie()
    cut = await _cut()
    assert cut.status == "by_mean" and cut.confidence == pytest.approx(0.99)
    cut = await _cut(final_split_available=True)  # the final split is reserve too when allowed
    assert cut is None and store.eval_sets[101][0][0] == "f-0000"


async def test_a_later_round_reads_its_own_stage_pool_not_the_reserve_an_earlier_stage_used(store):
    store.eval_sets[101] = [[f"s-{i:04d}" for i in range(500)]]  # round 1 used 500 IF spare questions
    store.vectors[2] = {f"m{i}": _bits(0.5, i, 500) for i in range(5)}  # 5 near-equal: undecided at R2_KEEP
    assert await _cut(n=2) is None
    assert store.eval_sets[201] == [[f"ms-{i:04d}" for i in range(500)]]  # the maths spare, from its start
    assert store.stages and set(store.stages) == {"maths"}
    store.vectors[201] = {h: [1.0] * 500 for h in store.vectors[2]}
    assert await _cut(n=2) is None  # still undecided: extension 202
    assert store.eval_sets[202] == [[f"ms-{i:04d}" for i in range(500, 1000)]]
    store.vectors[202] = {h: [1.0] * 500 for h in store.vectors[2]}
    store.vectors[203] = {}
    assert await _cut(n=2) is None  # looks allowed: 1 + 1500 / 500 = 4, so a third extension
    store.vectors[203] = {h: [1.0] * 500 for h in store.vectors[2]}
    cut = await _cut(n=2)
    assert cut.status == "by_mean" and cut.confidence == pytest.approx(advance.look_confidence(4))
    assert len(cut.advanced) == R2_KEEP and cut.runner_up is None  # runner_up is only named when keep is 1


async def test_the_boss_is_evaluated_on_each_extension_but_never_in_the_cut(store):
    boss = "boss"
    store.vectors[1] = {**_near_tie(), boss: [1.0] * 500}
    store.ext_scores = lambda h, n: [0.0 if h == "next" or h.startswith("low") else 1.0] * n
    ignore = frozenset({boss})
    assert await _cut(ignore=ignore) is None
    assert await _cut(ignore=ignore) is None
    assert boss in store.evaluated[0][1]
    cut = await _cut(ignore=ignore)
    assert cut.status == "decided" and boss not in cut.advanced and boss not in {m.hotkey for m in cut.miners}
    combined = await extensions.combined_round_vectors(TID, 1, object())
    assert len(combined[boss]) == 1000 and len(combined["cut"]) == 1000


async def test_field_at_most_keep_needs_no_store(store):
    store.vectors[2] = {"a": [1.0]}
    cut = await _cut(n=2)
    assert cut.status == "no_test" and cut.advanced == ["a"] and not store.eval_sets


async def test_empty_field_advances_nobody(store):
    cut = await _cut(n=2)
    assert cut.advanced == [] and cut.decided


# --- the extension eval names its stage's question id key (IF rows: extra.id) ----------------------------------------------


async def test_an_if_extension_eval_shards_if_records_by_extra_id(monkeypatch):
    """The R1 (IF) extension's records carry the question id under extra.id: the eval must be given the extension's key, so
    sharding reads extra.id, not the maths default extra.task_id ("planned questions are not in the test file")."""
    import json

    from validator.side_tournament import sharded_eval

    key = extensions.extension_key(1, 1)
    plan = [[f"s-{i:04d}" for i in range(5)]]
    records = [{"prompt": f"q {qid}", "extra_data": json.dumps({"id": qid})} for qid in plan[0]]
    calls = []

    async def run_eval(task, repo, plan_, records_, seed_key, ledger=None, eval_key=None, **_):
        shards = sharded_eval.shard_records(records_, plan_, eval_key)  # the real sharding, keyed as the caller says
        assert [[sharded_eval.record_question_id(r, eval_key) for r in shard] for shard in shards] == plan_
        calls.append(eval_key)  # only reached when every planned question was found (the caller swallows errors)
        return "combined"

    async def store_eval(*_):
        return None

    async def get_pool(tid, db, split=None, stage=None):
        return [dict(question_id="x", stage="if", source_ref="side-if:v1")]

    async def get_task(task_id, db):
        return SimpleNamespace(task_id=task_id)

    async def repo_name(task_id, hotkey, db):
        return f"out-{hotkey}"

    async def load_records(config, task, question_ids, stage):
        return records

    monkeypatch.setattr(side_sql, "get_side_pool", get_pool)
    monkeypatch.setattr(extensions.task_sql, "get_task", get_task)
    monkeypatch.setattr(extensions.task_sql, "get_expected_repo_name", repo_name)
    monkeypatch.setattr(sharded_eval, "run_sharded_grpo_eval", run_eval)
    monkeypatch.setattr(sharded_eval, "store_sharded_eval", store_eval)
    monkeypatch.setattr(sharded_eval, "ShardLedger", lambda *a: SimpleNamespace(round_number=a[1]))
    with pytest.raises(evals.SideEvalError):
        sharded_eval.shard_records(records, plan)  # the default (maths) key finds none of them
    config = SimpleNamespace(psql_db=object())
    task_id = "00000000-0000-0000-0000-000000000001"
    await extensions._evaluate_extension(TID, 1, key, plan, task_id, ["h1"], config, load_records)
    assert calls == [key]


# --- the score terms shift each model's vector by its term total ----------------------------------------------------------


async def test_the_cut_ranks_by_test_score_plus_the_term_total_so_a_test_loser_can_advance(store):
    """A model that loses on the test split but wins on its terms advances; the paired test runs on the shifted vectors."""
    n = 200
    store.vectors[1] = {f"top{i}": [0.9] * n for i in range(R1_KEEP - 1)}
    store.vectors[1]["a"] = [0.6] * n  # the best test score of the last two...
    store.vectors[1]["b"] = [0.5] * n  # ...and the one it loses to on test
    store.terms[1] = {"b": 0.25 * 0.8, "a": 0.25 * 0.1}  # b: +0.20, a: +0.025; a 0.625 against b 0.70
    cut = await extensions.round_cut(TID, 1, "task-1", SimpleNamespace(psql_db=object()), load_records=None)
    assert cut is not None and cut.decided
    assert "b" in cut.advanced and "a" not in cut.advanced
    means = {m.hotkey: m.mean for m in cut.miners}
    assert means["b"] == pytest.approx(0.70) and means["a"] == pytest.approx(0.625)


async def test_the_shifted_vectors_keep_the_paired_differences_on_the_test_split(store):
    """Adding a constant per model leaves the per-question differences between two equal-term models untouched, and moves
    them by the terms' difference otherwise: an undecided gap of 1 answer is decided by a term gap."""
    store.vectors[1] = _near_tie()
    store.ext_scores = lambda h, n: [0.0 if h == "next" or h.startswith("low") else 1.0] * n
    store.terms[1] = {"cut": 0.10}  # the last kept model now leads the first dropped one by 10 points on every question
    cut = await extensions.round_cut(TID, 1, "task-1", SimpleNamespace(psql_db=object()), load_records=None)
    assert cut is not None and cut.status == "decided" and "cut" in cut.advanced


async def test_combined_round_vectors_carry_the_term_total_in_every_entry(store):
    store.vectors[1] = {"a": [0.5, 1.0], "b": [0.0, 0.5]}
    store.terms[1] = {"a": 0.1}
    combined = await extensions.combined_round_vectors(TID, 1, object())
    assert combined == {"a": pytest.approx([0.6, 1.1]), "b": [0.0, 0.5]}  # no row: a total of 0; nothing clips to [0, 1]

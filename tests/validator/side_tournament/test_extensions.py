"""The round cut with extensions: reserve selection, looks, and round_cut's plan / evaluate / decide steps on an in-memory
store."""

from types import SimpleNamespace

import numpy as np
import pytest

import validator.db.sql.side_tournament as side_sql
from validator.side_tournament import advance
from validator.side_tournament import evals
from validator.side_tournament import extensions


TID = "tourn-x"


def _pool(spare=1500, final=2000):
    rows = [dict(question_id=f"r1-{i:04d}", split="r1", build_id=7) for i in range(500)]
    rows += [dict(question_id=f"s-{i:04d}", split="spare", build_id=7) for i in reversed(range(spare))]
    rows += [dict(question_id=f"f-{i:04d}", split="final", build_id=7) for i in range(final)]
    return rows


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
    assert extensions.extension_key(1, 1) == 101 and extensions.extension_key(3, 7) == 307
    with pytest.raises(ValueError):
        extensions.extension_key(4, 1)
    with pytest.raises(ValueError):
        extensions.extension_key(1, 0)


# --- round_cut on an in-memory store ---------------------------------------------------------------------------------------


def _bits(p, seed, n):
    return (np.random.default_rng(seed).random(n) < p).astype(float).tolist()


def _near_tie(n=500, field=10):
    base = np.random.default_rng(5).random(n) < 0.6
    vecs = {f"top{i}": _bits(0.97, i, n) for i in range(7)}
    vecs["cut"] = base.astype(float).tolist()
    v = base.copy()
    v[np.flatnonzero(base)[:1]] = False
    vecs["next"] = v.astype(float).tolist()
    for i in range(field - 9):
        vecs[f"low{i}"] = _bits(0.1, 50 + i, n)
    return vecs


@pytest.fixture
def store(monkeypatch):
    s = SimpleNamespace(pool=_pool(), eval_sets={}, vectors={}, evaluated=[], ext_scores=None)

    async def get_pool(tid, db, split=None):
        return [dict(r) for r in s.pool if split is None or r["split"] == split]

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

    monkeypatch.setattr(side_sql, "get_side_pool", get_pool)
    monkeypatch.setattr(side_sql, "get_side_eval_sets", get_sets)
    monkeypatch.setattr(side_sql, "replace_side_eval_sets", replace_sets)
    monkeypatch.setattr(evals, "get_round_vectors", vectors)
    monkeypatch.setattr(extensions, "_evaluate_extension", evaluate)
    return s


async def _cut(n=1, final_split_available=False):
    config = SimpleNamespace(psql_db=object())
    return await extensions.round_cut(TID, n, "task-1", config, load_records=None, final_split_available=final_split_available)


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
    assert "cut" in cut.advanced and "next" not in cut.advanced and len(cut.advanced) == 8
    assert await _cut() == cut  # idempotent: nothing more is planned or run
    assert list(store.eval_sets) == [101] and len(store.evaluated) == 1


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
    assert cut.status == "by_mean" and cut.n_questions == 2000 and len(cut.advanced) == 8
    assert not set(store.eval_sets[101][0]) & set(store.eval_sets[103][0])


async def test_no_reserve_cuts_by_mean_at_once(store):
    store.pool = _pool(spare=0, final=2000)
    store.vectors[1] = _near_tie()
    cut = await _cut()
    assert cut.status == "by_mean" and cut.confidence == pytest.approx(0.99)
    cut = await _cut(final_split_available=True)  # week 1: the final split is reserve too
    assert cut is None and store.eval_sets[101][0][0] == "f-0000"


async def test_later_round_level_counts_reserve_used_by_earlier_rounds(store):
    store.eval_sets[101] = [[f"s-{i:04d}" for i in range(500)]]
    store.vectors[2] = {f"m{i}": _bits(0.5, i, 500) for i in range(5)}  # 5 near-equal: undecided at 4
    assert await _cut(n=2) is None
    assert store.eval_sets[201] == [[f"s-{i:04d}" for i in range(500, 1000)]]
    store.vectors[201] = {h: [1.0] * 500 for h in store.vectors[2]}
    store.ext_scores = None
    assert await _cut(n=2) is None  # still undecided: extension 202
    store.vectors[202] = {h: [1.0] * 500 for h in store.vectors[2]}
    cut = await _cut(n=2)  # looks allowed: 1 + 1000 left / 500 = 3
    assert cut.status == "by_mean" and cut.confidence == pytest.approx(advance.look_confidence(3))


async def test_field_at_most_keep_needs_no_store(store):
    store.vectors[2] = {"a": [1.0], "b": [0.0]}
    cut = await _cut(n=2)
    assert cut.status == "no_test" and cut.advanced == ["a", "b"] and not store.eval_sets


async def test_empty_field_advances_nobody(store):
    cut = await _cut(n=3)
    assert cut.advanced == [] and cut.decided

import pytest

from validator.side_tournament import pool


def _cands(n):
    return [pool.Candidate(id=f"q{i}", prompt=f"p{i}", answer=f"a{i}") for i in range(n)]


def test_sizes_and_disjoint():
    splits = pool.draw_pool(_cands(6000), "seed")
    assert {k: len(v) for k, v in splits.items()} == {"r1": 500, "r2": 500, "r3": 500, "final": 2000, "spare": 1500}
    all_ids = [i for ids in splits.values() for i in ids]
    assert len(all_ids) == len(set(all_ids)) == pool.POOL_SIZE
    assert pool.pool_ids(splits) == set(all_ids)


def test_deterministic_and_seed_sensitive():
    a = pool.draw_pool(_cands(6000), "s1")
    assert a == pool.draw_pool(list(reversed(_cands(6000))), "s1")
    assert a != pool.draw_pool(_cands(6000), "s2")


def test_insufficient_candidates():
    with pytest.raises(pool.InsufficientCandidatesError):
        pool.draw_pool(_cands(4999), "s")
    with pytest.raises(pool.InsufficientCandidatesError):
        pool.draw_pool(_cands(10) * 600, "s")  # duplicates do not count


def test_pool_size_below_fixed_splits():
    with pytest.raises(ValueError):
        pool.draw_pool(_cands(6000), "s", pool_size=100)


def test_rows_match_check_values():
    rows = pool.pool_rows(pool.draw_pool(_cands(5000), "s"))
    assert len(rows) == 5000
    assert {s for _, s in rows} <= {"r1", "r2", "r3", "final", "spare"}
    assert sum(1 for _, s in rows if s == "spare") == 1500


def test_seed_helpers():
    assert pool.make_seed() != pool.make_seed()
    assert pool.derive_seed("x", "t1") == pool.derive_seed("x", "t1") != pool.derive_seed("x", "t2")
    assert pool.derive_rng("a").random() == pool.derive_rng("a").random()


def test_splits_match_db_helper():
    from validator.db.sql import side_tournament as sql

    assert tuple(pool.POOL_SPLITS) == tuple(sql.POOL_SPLITS)

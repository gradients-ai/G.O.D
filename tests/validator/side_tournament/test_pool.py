import hashlib

import pytest

from validator.side_tournament import pool
from validator.side_tournament import stages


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

    assert tuple(pool.POOL_SPLITS) == tuple(sql.POOL_SPLITS) == tuple(stages.POOL_SPLITS)


# --- Cascade: one pool per stage, each with its own seed ----------------------------------------------------------------


@pytest.fixture
def no_split_overrides(monkeypatch):
    for stage in stages.Stage:
        monkeypatch.delenv(f"SIDE_POOL_SPLITS_{stage.value.upper()}", raising=False)


def test_per_stage_seeds_differ_and_the_legacy_seed_is_unchanged():
    seeds = {stage: pool.derive_seed("secret", "t1", stage) for stage in stages.STAGE_NAMES}
    assert len(set(seeds.values())) == 3
    assert pool.derive_seed("secret", "t1", stages.Stage.IF) == seeds["if"] == pool.derive_seed("secret", "t1", "IF")
    assert pool.derive_seed("secret", "t2", "if") != seeds["if"]
    assert pool.derive_seed("other", "t1", "if") != seeds["if"]
    legacy = pool.derive_seed("secret", "t1")
    assert legacy not in seeds.values()
    assert legacy == hashlib.sha256(b"secret:t1").hexdigest()
    with pytest.raises(stages.UnknownStageError):
        pool.derive_seed("secret", "t1", "r3")


def test_stage_pools_have_their_stage_sizes_and_disjoint_splits(no_split_overrides):
    for stage in stages.STAGE_NAMES:
        splits = pool.draw_stage_pool(_cands(3000), pool.derive_seed("s", "t", stage), stage)
        assert {k: len(v) for k, v in splits.items()} == stages.stage_split_sizes(stage)
        assert list(splits)[0] == stages.spec(stage).split
        ids = [i for v in splits.values() for i in v]
        assert len(ids) == len(set(ids)) == stages.spec(stage).pool_size
    assert {k: len(v) for k, v in pool.draw_stage_pool(_cands(3000), "s", "code").items()} == {"final": 500, "spare": 500}
    assert {k: len(v) for k, v in pool.draw_stage_pool(_cands(3000), "s", "if").items()} == {
        "r1": 500,
        "spare": 1500,
        "gate_r2": 300,
        "gate_final": 300,
    }
    maths = pool.draw_stage_pool(_cands(3000), "s", "maths")
    assert {k: len(v) for k, v in maths.items()} == {"r2": 500, "spare": 1500, "gate_final": 300}


def test_stage_draw_is_deterministic_and_differs_per_stage_seed(no_split_overrides):
    cands = _cands(3000)
    seed_if, seed_code = pool.derive_seed("x", "t", "if"), pool.derive_seed("x", "t", "code")
    a = pool.draw_stage_pool(cands, seed_if, "if")
    assert a == pool.draw_stage_pool(list(reversed(cands)), seed_if, "if")
    # Same candidates, another stage's seed: another draw.
    assert set(pool.draw_stage_pool(cands, seed_code, "if")["r1"]) != set(a["r1"])


def test_stage_sizes_follow_the_override(monkeypatch):
    monkeypatch.setenv("SIDE_POOL_SPLITS_CODE", "final=100,spare=20")
    splits = pool.draw_stage_pool(_cands(120), "s", "code")
    assert {k: len(v) for k, v in splits.items()} == {"final": 100, "spare": 20}
    with pytest.raises(pool.InsufficientCandidatesError):
        pool.draw_stage_pool(_cands(119), "s", "code")


def test_explicit_sizes_are_checked():
    assert {k: len(v) for k, v in pool.draw_pool(_cands(10), "s", sizes={"r2": 3, "spare": 0}).items()} == {"r2": 3, "spare": 0}
    with pytest.raises(ValueError):
        pool.draw_pool(_cands(10), "s", sizes={"r9": 3})
    with pytest.raises(ValueError):
        pool.draw_pool(_cands(10), "s", sizes={"r1": -1})


def test_excluded_ids_are_never_drawn_and_the_draw_stays_deterministic():
    cands = _cands(1500)
    exclude = {f"q{i}" for i in range(0, 1500, 5)}
    splits = pool.draw_stage_pool(cands, "s", stages.Stage.CODE, exclude=exclude)
    assert not pool.pool_ids(splits) & exclude
    assert splits == pool.draw_stage_pool(list(reversed(cands)), "s", stages.Stage.CODE, exclude=exclude)
    assert pool.draw_stage_pool(cands, "s", stages.Stage.CODE) == pool.draw_stage_pool(cands, "s", stages.Stage.CODE, exclude=())
    with pytest.raises(pool.InsufficientCandidatesError):
        pool.draw_stage_pool(cands, "s", stages.Stage.CODE, exclude={f"q{i}" for i in range(600)})


def test_the_published_id_hashes_are_of_the_distinct_sorted_ids():
    cands = _cands(3)
    expected = hashlib.sha256(b"q0\nq1\nq2").hexdigest()
    assert pool.candidate_ids_sha256(cands) == pool.candidate_ids_sha256(list(reversed(cands)) + cands[:1]) == expected
    assert pool.excluded_ids_sha256(["q2", "q0", "q1", "q1"]) == expected
    assert pool.candidate_ids_sha256(cands[:2]) != expected


def test_audit_excluded_ids_needs_a_complete_audit_of_this_questions_file():
    audit = {"questions_sha256": "a" * 64, "complete": True, "pool_excluded": {"q1": ["echo"], "q2": ["clustered"]}}
    assert pool.audit_excluded_ids(audit, "a" * 64) == frozenset({"q1", "q2"})
    with pytest.raises(ValueError, match="not"):
        pool.audit_excluded_ids(audit, "b" * 64)
    with pytest.raises(ValueError, match="every question"):
        pool.audit_excluded_ids({**audit, "complete": False}, "a" * 64)
    with pytest.raises(ValueError, match="no pool exclusions"):
        pool.audit_excluded_ids({k: v for k, v in audit.items() if k != "pool_excluded"}, "a" * 64)

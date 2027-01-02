import dataclasses
import hashlib
import json

import pytest

from validator.side_tournament import pool
from validator.side_tournament import stages


def _cands(n):
    """Half tagged checkable: the IF stage's draw needs them (pool.CHECKABLE_STAGES); the other draws ignore the tag."""
    return [pool.Candidate(id=f"q{i}", prompt=f"p{i}", answer=f"a{i}", checkable=True if i % 2 else None) for i in range(n)]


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
    assert {k: len(v) for k, v in pool.draw_stage_pool(_cands(3000), "s", "code").items()} == {"final": 500}
    assert {k: len(v) for k, v in pool.draw_stage_pool(_cands(3000), "s", "if").items()} == {
        "r1": 300,
        "gate_r2": 200,  # section 12: 200 standard IF questions in each held-out split
        "gate_final": 200,
    }
    maths = pool.draw_stage_pool(_cands(3000), "s", "maths")
    assert {k: len(v) for k, v in maths.items()} == {"r2": 500, "gate_final": 500}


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
        pool.draw_stage_pool(cands, "s", stages.Stage.CODE, exclude={f"q{i}" for i in range(1001)})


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


# --- Code: stratified by test strength, train-only questions never drawn ------------------------------------------------


def _tagged(n_strong, n_weak, n_train_only=0):
    out = [pool.Candidate(id=f"s{i}", prompt="", answer="", test_strength="strong", tier="main") for i in range(n_strong)]
    out += [pool.Candidate(id=f"w{i}", prompt="", answer="", test_strength="weak", tier="main") for i in range(n_weak)]
    out += [
        pool.Candidate(id=f"t{i}", prompt="", answer="", test_strength="strong", tier="train_only") for i in range(n_train_only)
    ]
    return out


def _strong_counts(splits):
    return {name: sum(i.startswith("s") for i in ids) for name, ids in splits.items()}


def test_code_draw_takes_a_third_strong_per_split(no_split_overrides):
    cands = _tagged(700, 5000)  # 12% strong: the one-third floor binds
    splits = pool.draw_stage_pool(cands, "seed", "code")
    assert {k: len(v) for k, v in splits.items()} == {"final": 500}
    assert _strong_counts(splits) == {"final": 167}
    assert splits == pool.draw_stage_pool(list(reversed(cands)), "seed", "code")
    assert splits != pool.draw_stage_pool(cands, "other", "code")
    ids = pool.pool_ids(splits)
    assert len(ids) == 500


def test_a_spare_split_the_override_adds_takes_its_own_strong_share(monkeypatch):
    monkeypatch.setenv("SIDE_POOL_SPLITS_CODE", "final=500,spare=500")
    splits = pool.draw_stage_pool(_tagged(700, 5000), "seed", "code")
    assert _strong_counts(splits) == {"final": 167, "spare": 167}
    splits = pool.draw_stage_pool(_tagged(1500, 500), "seed", "code")  # 75% strong would be 750 each; the cap is 750
    assert _strong_counts(splits) == {"final": 375, "spare": 375}


def test_code_draw_follows_a_larger_strong_share_up_to_half_of_the_strong(no_split_overrides):
    splits = pool.draw_stage_pool(_tagged(3000, 3000), "seed", "code")  # 50% strong, cap 1,500: proportional
    assert _strong_counts(splits) == {"final": 250}
    splits = pool.draw_stage_pool(_tagged(1500, 500), "seed", "code")  # 75% strong, cap 750: proportional
    assert _strong_counts(splits) == {"final": 375}
    splits = pool.draw_stage_pool(_tagged(400, 400), "seed", "code")  # 50% would be 250; the cap is 200
    assert sum(_strong_counts(splits).values()) == 200


def test_code_draw_fails_loudly_when_the_cap_cannot_be_met(no_split_overrides):
    with pytest.raises(pool.StratifiedDrawError, match="at most 166"):
        pool.draw_stage_pool(_tagged(333, 5000), "seed", "code")  # needs 167, half of 333 is 166
    assert sum(_strong_counts(pool.draw_stage_pool(_tagged(334, 5000), "seed", "code")).values()) == 167
    with pytest.raises(pool.InsufficientCandidatesError):  # too few questions at all
        pool.draw_stage_pool(_tagged(400, 50), "seed", "code")


def test_code_draw_takes_more_strong_when_weak_ones_run_short(monkeypatch):
    monkeypatch.setenv("SIDE_POOL_SPLITS_CODE", "final=60,spare=0")
    splits = pool.draw_stage_pool(_tagged(200, 30), "seed", "code")  # 87% strong -> 52, cap 100; weak 30 -> 30 strong min
    assert len(splits["final"]) == 60 and _strong_counts(splits)["final"] >= 30


def test_train_only_questions_are_never_drawn(no_split_overrides):
    cands = _tagged(700, 5000, n_train_only=20000)
    checkable = [dataclasses.replace(c, checkable=True if n % 2 else None) for n, c in enumerate(cands)]  # IF needs them
    for stage, drawn_from in (("code", cands), ("if", checkable)):
        assert not any(i.startswith("t") for i in pool.pool_ids(pool.draw_stage_pool(drawn_from, "seed", stage)))
    # excluded ids and train-only ones do not count towards the strong cap
    pool.draw_stage_pool(_tagged(340, 5000, n_train_only=1000), "seed", "code")
    with pytest.raises(pool.StratifiedDrawError):
        pool.draw_stage_pool(_tagged(340, 5000, n_train_only=1000), "seed", "code", exclude={f"s{i}" for i in range(10)})


def test_untagged_code_sets_and_other_stages_keep_the_plain_draw(no_split_overrides):
    plain = pool.draw_pool(_cands(3000), "seed", sizes=stages.stage_split_sizes("code"))
    assert pool.draw_stage_pool(_cands(3000), "seed", "code") == plain
    cands = _tagged(100, 3000)
    assert pool.draw_stage_pool(cands, "seed", "maths") == pool.draw_pool(cands, "seed", sizes=stages.stage_split_sizes("maths"))


def test_candidate_tags_read_the_question_row_extra():
    extra = {"task_id": "q", "test_strength": "strong", "tier": "train_only", "tests": []}
    assert pool.candidate_tags(extra) == {"test_strength": "strong", "tier": "train_only", "checkable": None, "tail": None}
    assert pool.candidate_tags(json.dumps(extra)) == pool.candidate_tags(extra)
    assert pool.candidate_tags({"answer": "4"}) == {"test_strength": None, "tier": None, "checkable": None, "tail": None}
    assert pool.candidate_tags("not json") == {"test_strength": None, "tier": None, "checkable": None, "tail": None}
    tagged = pool.Candidate(id="q", prompt="p", answer="a", **pool.candidate_tags(extra))
    assert tagged == pool.Candidate(id="q", prompt="p", answer="a")  # tags do not change a candidate's identity


def test_strong_quotas_round_up_and_split_the_cap():
    assert pool.strong_quotas({"final": 300, "spare": 0}, 1000, 10000) == {"final": 100, "spare": 0}
    assert pool.strong_quotas({"final": 500, "spare": 500}, 2000, 3000) == {"final": 333, "spare": 333}
    assert pool.strong_quotas({"final": 7, "spare": 5}, 100, 1000) == {"final": 3, "spare": 2}


def test_min_strong_needed_is_the_least_strong_count_the_quotas_accept():
    for sizes in ({"final": 500, "spare": 500}, {"final": 7, "spare": 3}, {"final": 1, "spare": 0}, {"final": 300}):
        need = pool.min_strong_needed(sizes)
        pool.strong_quotas(sizes, need, 100_000)
        with pytest.raises(pool.StratifiedDrawError, match=f"at least {need} drawable strong-test"):
            pool.strong_quotas(sizes, need - 1, 100_000)
    assert pool.min_strong_needed({"final": 500, "spare": 500}) == 668
    assert pool.min_strong_needed(stages.stage_split_sizes("code")) == 334


def test_stage_draw_check_gives_the_numbers_and_fails_exactly_when_the_draw_does(monkeypatch):
    monkeypatch.setenv("SIDE_POOL_SPLITS_CODE", "final=30,spare=15")
    strong = [pool.Candidate(id=f"s{i}", prompt="", answer="", test_strength="strong", tier="main") for i in range(40)]
    weak = [pool.Candidate(id=f"w{i}", prompt="", answer="", test_strength="weak", tier="main") for i in range(100)]
    synthetic = [
        pool.Candidate(id=f"r{i}", prompt="", answer="", test_strength="strong", tier=pool.TIER_TRAIN_ONLY) for i in range(50)
    ]
    check = pool.stage_draw_check(strong + weak + synthetic, "code")
    assert check == {"ok": True, "error": None, "sizes": {"final": 30, "spare": 15}, "stratified": True,
                     "drawable": 140, "strong": 40, "weak": 100, "strong_needed": 30,
                     "checkable_quota": False, "checkable": None, "checkable_needed": None}  # fmt: skip
    pool.draw_stage_pool(strong + weak + synthetic, "seed", "code")
    short = pool.stage_draw_check(strong + weak + synthetic, "code", exclude={f"s{i}" for i in range(11)})
    assert not short["ok"] and short["strong"] == 29 and "at least 30 drawable strong-test" in short["error"]
    with pytest.raises(pool.StratifiedDrawError):  # the train_only strong ones never count
        pool.draw_stage_pool(strong + weak + synthetic, "seed", "code", exclude={f"s{i}" for i in range(11)})
    plain = pool.stage_draw_check([pool.Candidate(id=f"c{i}", prompt="", answer="") for i in range(44)], "code")
    assert not plain["ok"] and not plain["stratified"] and plain["strong"] is None and "Need 45" in plain["error"]

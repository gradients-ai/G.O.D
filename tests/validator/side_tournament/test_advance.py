import numpy as np
import pytest

from validator.side_tournament.advance import ROUND_KEEP
from validator.side_tournament.advance import cut_round
from validator.side_tournament.advance import final_beats_boss
from validator.side_tournament.advance import look_confidence


N = 1000


def _vec(p: float, seed: int, n: int = N) -> list[float]:
    return (np.random.default_rng(seed).random(n) < p).astype(float).tolist()


def _near_tie(n: int = N, field: int = 10) -> dict[str, list[float]]:
    """A field where the 8th and 9th are one answer apart: no test separates them."""
    base = np.random.default_rng(5).random(n) < 0.6
    ones = np.flatnonzero(base)
    vecs = {f"top{i}": _vec(0.95 - 0.01 * i, i, n) for i in range(7)}
    vecs["cut"] = base.astype(float).tolist()
    v = base.copy()
    v[ones[:1]] = False
    vecs["next"] = v.astype(float).tolist()
    for i in range(field - 9):
        vecs[f"low{i}"] = _vec(0.1, 50 + i, n)
    return vecs


def test_round_keep_is_the_cascade_cut_8_4_1():
    # round 1 (IF) keeps 4 of the field, round 2 (maths) 1 (the final's challenger); the final (round 4) has no cut
    assert ROUND_KEEP == {1: 4, 2: 1}


def test_clear_cut_is_decided_and_keeps_the_top_k():
    vecs = {f"m{i:02d}": _vec(0.95 - 0.08 * i, i) for i in range(10)}
    res = cut_round(vecs, 8, 0.99, last_look=False)
    assert res.status == "decided" and res.decided
    assert res.advanced == [f"m{i:02d}" for i in range(8)]
    assert res.lower_bound > 0 and res.confidence == 0.99 and res.n_questions == N
    assert [m.advanced for m in res.miners] == [True] * 8 + [False] * 2


def test_undecided_cut_advances_nobody_until_the_last_look():
    vecs = _near_tie()
    res = cut_round(vecs, 8, 0.99, last_look=False)
    assert res.status == "undecided" and not res.decided
    assert res.advanced == [] and res.lower_bound <= 0
    by_mean = cut_round(vecs, 8, 0.99, last_look=True)
    assert by_mean.status == "by_mean" and by_mean.decided
    assert len(by_mean.advanced) == 8 and "cut" in by_mean.advanced and "next" not in by_mean.advanced


def test_more_questions_decide_a_cut_one_look_could_not():
    small = {"a": _vec(0.62, 1, 300), "b": _vec(0.55, 2, 300), "c": _vec(0.2, 3, 300)}
    assert cut_round(small, 1, look_confidence(4), last_look=False).status == "undecided"
    big = {"a": _vec(0.62, 1, 2000), "b": _vec(0.55, 2, 2000), "c": _vec(0.2, 3, 2000)}
    res = cut_round(big, 1, look_confidence(4), last_look=False)
    assert res.status == "decided" and res.advanced == ["a"] and res.runner_up == "b"


def test_field_at_most_k_advances_everyone_without_a_test():
    vecs = {f"m{i}": _vec(0.5, i) for i in range(4)}
    res = cut_round(vecs, 4, 0.99, last_look=False)
    assert res.status == "no_test" and sorted(res.advanced) == sorted(vecs)
    assert res.lower_bound is None and res.confidence is None
    solo = cut_round({"only": _vec(0.3, 1)}, 1, 0.99, last_look=False)
    assert solo.advanced == ["only"] and solo.status == "no_test" and solo.runner_up is None


def test_round_three_records_the_runner_up():
    vecs = {"a": _vec(0.9, 1), "b": _vec(0.5, 2), "c": _vec(0.1, 3)}
    res = cut_round(vecs, 1, 0.99, last_look=False)
    assert res.advanced == ["a"] and res.runner_up == "b"
    assert [m.rank for m in res.miners] == [1, 2, 3]


def test_identical_vectors_never_separate():
    v = _vec(0.5, 3)
    res = cut_round({f"m{i}": list(v) for i in range(6)}, 4, 0.99, last_look=False)
    assert res.status == "undecided" and res.lower_bound == 0.0
    res = cut_round({f"m{i}": list(v) for i in range(6)}, 4, 0.99, last_look=True)
    assert res.advanced == ["m0", "m1", "m2", "m3"]  # ties by hotkey
    assert not final_beats_boss(v, list(v)).passed


def test_look_confidence_is_bonferroni_over_the_looks():
    assert look_confidence(1) == pytest.approx(0.99)
    assert look_confidence(4) == pytest.approx(0.9975)
    assert look_confidence(8, family_error=0.02) == pytest.approx(0.9975)
    assert look_confidence(2) > look_confidence(1)
    with pytest.raises(ValueError):
        look_confidence(0)
    with pytest.raises(ValueError):
        look_confidence(2, family_error=0.0)


def test_a_stricter_level_needs_a_wider_gap():
    vecs = {"a": _vec(0.60, 11, 2000), "b": _vec(0.565, 12, 2000)}
    loose = cut_round(vecs, 1, 0.9, last_look=False)
    strict = cut_round(vecs, 1, look_confidence(8), last_look=False)
    assert loose.lower_bound > strict.lower_bound


def test_final_pass_and_fail():
    boss = _vec(0.5, 1)
    better = _vec(0.7, 2)
    worse = _vec(0.3, 3)
    p = final_beats_boss(better, boss)
    assert p.passed and p.lower_bound > 0 and p.mean_gap > 0.1
    f = final_beats_boss(worse, boss)
    assert not f.passed and f.mean_gap < 0
    # marginally better point estimate but not significant
    slight = list(boss)
    slight[0] = 1.0 - slight[0] if slight[0] == 0 else slight[0]
    assert not final_beats_boss(slight, boss).passed


def test_bad_input_rejected():
    with pytest.raises(ValueError):
        cut_round({"a": [1.0, 0.0], "b": [1.0]}, 1, 0.99, last_look=True)
    with pytest.raises(ValueError):
        cut_round({}, 1, 0.99, last_look=True)
    with pytest.raises(ValueError):
        cut_round({"a": [1.0]}, 0, 0.99, last_look=True)

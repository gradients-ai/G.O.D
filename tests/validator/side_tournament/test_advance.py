import numpy as np
import pytest

from validator.side_tournament.advance import advance_round
from validator.side_tournament.advance import final_beats_boss


N = 1000


def _vec(p: float, seed: int) -> list[float]:
    return (np.random.default_rng(seed).random(N) < p).astype(float).tolist()


def test_clear_field_advances_exactly_top_half():
    vecs = {f"m{i}": _vec(0.9 - 0.1 * i, i) for i in range(6)}
    res = advance_round(vecs)
    assert res.advanced == ["m0", "m1", "m2"]
    assert res.cut_hotkey == "m2"
    assert res.miners[3].reason == "separated" and res.miners[3].lower_bound_vs_cut > 0
    assert res.miners[0].lower_bound_vs_cut is None and res.miners[0].reason == "top_half"


def test_odd_field_uses_ceil():
    vecs = {f"m{i}": _vec(0.9 - 0.15 * i, i) for i in range(5)}
    assert len(advance_round(vecs).advanced) == 3


def test_near_tie_with_cut_advances():
    base = _vec(0.6, 1)
    vecs = {"a": _vec(0.9, 2), "b": base, "c": list(base), "d": _vec(0.1, 4)}
    vecs["c"][0] = 1 - vecs["c"][0]
    res = advance_round(vecs)
    assert res.cut_hotkey in ("b", "c")
    assert {"a", "b", "c"} <= set(res.advanced)
    assert "d" not in res.advanced


def test_extras_capped_at_two_chosen_by_mean():
    base = np.random.default_rng(5).random(N) < 0.6
    vecs = {"top": _vec(0.95, 1), "s2": _vec(0.9, 2), "s3": _vec(0.85, 3), "cut": base.astype(float).tolist()}
    ones = np.flatnonzero(base)
    for i in range(3):  # runners-up a few answers below the cut, with means 2, 4 and 6 answers lower
        v = base.copy()
        v[ones[: 2 * (i + 1)]] = False
        vecs[f"x{i}"] = v.astype(float).tolist()
    vecs["far"] = _vec(0.1, 9)
    res = advance_round(vecs)
    assert res.cut_hotkey == "cut"
    by = {m.hotkey: m for m in res.miners}
    assert by["x0"].reason == "not_separable" and by["x1"].reason == "not_separable"
    assert by["x2"].reason == "not_separable_cap" and not by["x2"].advanced
    assert by["x2"].lower_bound_vs_cut <= 0
    assert by["far"].reason == "separated"
    assert len(res.advanced) == 6


def test_aa_identical_vectors_never_separate():
    v = _vec(0.5, 3)
    res = advance_round({f"m{i}": list(v) for i in range(4)})
    assert all(m.lower_bound_vs_cut == 0.0 for m in res.miners[2:])
    assert len(res.advanced) == 4  # 2 top half + 2 extras (cap)
    assert not final_beats_boss(v, list(v)).passed


def test_aa_six_identical_hits_cap():
    v = _vec(0.5, 3)
    res = advance_round({f"m{i}": list(v) for i in range(6)})
    assert len(res.advanced) == 5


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


def test_unequal_lengths_rejected():
    with pytest.raises(ValueError):
        advance_round({"a": [1.0, 0.0], "b": [1.0]})

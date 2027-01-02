import numpy as np
import pytest

from validator.side_tournament.advance import ROUND_KEEP
from validator.side_tournament.advance import cut_round
from validator.side_tournament.advance import final_beats_boss
from validator.side_tournament.advance import rank
from validator.side_tournament.advance import tie_draw


N = 1000


def _vec(p: float, seed: int, n: int = N) -> list[float]:
    return (np.random.default_rng(seed).random(n) < p).astype(float).tolist()


def test_round_keep_is_the_cascade_cut_9_3():
    # round 1 (IF) keeps 9 of the field, round 2 (maths) 3 (the code round's three); the final (round 4) has no cut
    assert ROUND_KEEP == {1: 9, 2: 3}


def test_the_cut_keeps_the_top_k_by_score_alone_however_close():
    scores = {f"m{i}": 0.80 - 0.0001 * i for i in range(12)}  # one answer in 10,000 apart: still cut, no test
    cut = cut_round(scores, scores, 9, "seed")
    assert cut.advanced == [f"m{i}" for i in range(9)] and cut.keep == 9
    assert [m.rank for m in cut.miners] == list(range(1, 13)) and [m.advanced for m in cut.miners] == [True] * 9 + [False] * 3
    assert cut.runner_up is None


def test_a_field_of_at_most_keep_all_advance():
    cut = cut_round({"a": 0.1, "b": 0.2}, {"a": 0.1, "b": 0.2}, 3, "seed", n_questions=500)
    assert cut.advanced == ["b", "a"] and cut.n_questions == 500
    solo = cut_round({"only": 0.3}, {"only": 0.3}, 1, "seed")
    assert solo.advanced == ["only"] and solo.runner_up is None


def test_ties_go_to_the_higher_test_mean_then_a_draw_seeded_by_the_week():
    scores = {"a": 0.5, "b": 0.5, "c": 0.5, "d": 0.6}
    test_means = {"a": 0.40, "b": 0.45, "c": 0.45, "d": 0.1}
    order = rank(scores, test_means, "week-seed")
    assert order[0] == "d" and order[3] == "a"  # score first, then the IF part / test mean
    b_first = tie_draw("week-seed", "b") < tie_draw("week-seed", "c")
    assert order[1:3] == (["b", "c"] if b_first else ["c", "b"])
    assert rank(scores, test_means, "week-seed") == order  # deterministic
    draws = {tuple(rank({"x": 0.5, "y": 0.5}, {"x": 0.5, "y": 0.5}, f"s{i}")) for i in range(20)}
    assert draws == {("x", "y"), ("y", "x")}  # the seed decides, not the hotkey


def test_equal_scores_reached_by_different_sums_tie():
    scores = {"a": 0.1 + 0.2, "b": 0.3}
    assert scores["a"] != scores["b"]
    order = rank(scores, {"a": 0.5, "b": 0.6}, "s")
    assert order == ["b", "a"]  # a tie on the score, the test mean decides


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
        cut_round({}, {}, 1, "s")
    with pytest.raises(ValueError):
        cut_round({"a": 1.0}, {"a": 1.0}, 0, "s")

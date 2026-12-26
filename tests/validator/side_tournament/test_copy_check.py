import random
import time
from datetime import datetime
from datetime import timedelta

from validator.side_tournament.copy_check import check_against_rollouts
from validator.side_tournament.copy_check import find_copy_pairs


VOCAB = [f"w{i}" for i in range(3000)]
T0 = datetime(2026, 1, 1)


def _text(rng: random.Random, n: int = 60) -> str:
    return " ".join(rng.choice(VOCAB) for _ in range(n))


def _answers(seed: int, n: int = 200) -> list[dict]:
    rng = random.Random(seed)
    return [{"id": str(i), "completion": _text(rng)} for i in range(n)]


def _tweak(rows: list[dict]) -> list[dict]:
    # change the last word and add punctuation/case: still a near-copy after normalisation
    return [{"id": r["id"], "completion": r["completion"].upper() + "!! extra"} for r in rows]


def test_planted_copy_detected_earliest_wins():
    a, c = _answers(1), _answers(3)
    answers = {"a": a, "b": _tweak(a), "c": c}
    committed = {"a": T0 + timedelta(hours=5), "b": T0 + timedelta(hours=9), "c": T0}
    flags = find_copy_pairs(answers, committed)
    assert len(flags) == 1
    f = flags[0]
    assert (f.earlier, f.later) == ("a", "b")
    assert f.share == 1.0 and f.shared_ids == 200 and f.mean_similarity > 0.9


def test_copier_committing_first_is_reported_as_earlier():
    a = _answers(1)
    flags = find_copy_pairs({"a": a, "b": a}, {"a": T0 + timedelta(hours=1), "b": T0})
    assert (flags[0].earlier, flags[0].later) == ("b", "a")


def test_unrelated_answers_not_flagged():
    answers = {h: _answers(s) for h, s in [("a", 1), ("b", 2), ("c", 3), ("d", 4)]}
    assert find_copy_pairs(answers, {}) == []


def test_partial_copy_below_share_not_flagged():
    a = _answers(1)
    b = _answers(2)
    mixed = a[:20] + b[20:]  # 10% copied
    assert find_copy_pairs({"a": a, "b": mixed}, {}) == []


def test_short_answers_and_few_shared_ids_ignored():
    rows = [{"id": str(i), "completion": "42"} for i in range(200)]
    assert find_copy_pairs({"a": rows, "b": rows}, {}) == []
    a = _answers(1, n=10)
    assert find_copy_pairs({"a": a, "b": a}, {}) == []


def test_scales_to_many_miners():
    base = _answers(7, n=300)
    answers = {f"m{i}": _answers(100 + i, n=300) for i in range(19)}
    answers["copier"] = _tweak(base)
    answers["orig"] = base
    flags = find_copy_pairs(answers, {"orig": T0})
    assert [(f.earlier, f.later) for f in flags] == [("orig", "copier")]


def test_rollout_copy_share():
    rng = random.Random(9)
    rollouts = {str(i): [_text(rng), _text(rng)] for i in range(100)}
    copier = [{"id": str(i), "completion": rollouts[str(i)][1]} for i in range(60)]
    copier += [{"id": str(i), "completion": _text(rng)} for i in range(60, 100)]
    clean = [{"id": str(i), "completion": _text(rng)} for i in range(100)]
    res = {r.hotkey: r for r in check_against_rollouts({"copier": copier, "clean": clean}, rollouts)}
    assert res["copier"].near_copy_rows == 60 and res["copier"].comparable_rows == 100
    assert res["copier"].share == 0.6 and res["copier"].flagged
    assert res["clean"].near_copy_rows == 0 and not res["clean"].flagged


def test_several_rows_per_id_best_pair_counts():
    a, b = _answers(1), _answers(2)
    rng = random.Random(9)
    # b gives an honest row first and a copy of a's row second for every id: still a copy
    padded = [row for pair in zip(b, _tweak(a)) for row in pair]
    flags = find_copy_pairs({"a": a, "b": padded}, {"a": T0, "b": T0 + timedelta(hours=1)})
    assert len(flags) == 1 and (flags[0].earlier, flags[0].later) == ("a", "b") and flags[0].shared_ids == 200
    # several honest solutions per id are not a copy
    honest = [{"id": r["id"], "completion": _text(rng)} for r in a for _ in range(3)]
    assert find_copy_pairs({"a": a, "c": honest}, {}) == []


def test_copy_hidden_behind_many_padding_rows_found():
    a = _answers(1, n=60)
    rng = random.Random(5)
    rows = []
    for r in a:
        rows += [{"id": r["id"], "completion": _text(rng, 30)} for _ in range(50)]
        rows += _tweak([r])
        rows += [{"id": r["id"], "completion": _text(rng, 30)} for _ in range(50)]
    flags = find_copy_pairs({"a": a, "b": rows}, {"a": T0})
    assert len(flags) == 1 and (flags[0].earlier, flags[0].later) == ("a", "b")
    assert flags[0].shared_ids == 60 and flags[0].near_copy_ids == 60 and flags[0].mean_similarity > 0.9


def test_honest_multi_row_answers_not_flagged():
    rng = random.Random(11)
    answers = {h: [{"id": str(i), "completion": _text(rng)} for i in range(100) for _ in range(5)] for h in "abcd"}
    assert find_copy_pairs(answers, {}) == []


def test_near_copy_share_and_best_pair_similarity():
    a = _answers(1, n=100)
    rng = random.Random(3)
    # b copies 40 ids: a weaker copy (half the words changed) and a close copy; the close one sets the similarity
    b = []
    for i, r in enumerate(a):
        b.append({"id": r["id"], "completion": _text(rng)})
        if i < 40:
            words = r["completion"].split()
            b.append({"id": r["id"], "completion": " ".join(words[:30] + [_text(rng, 30)])})
            b.append({"id": r["id"], "completion": r["completion"]})
    flags = find_copy_pairs({"a": a, "b": b}, {})
    assert len(flags) == 1
    assert flags[0].shared_ids == 100 and flags[0].near_copy_ids == 40 and flags[0].mean_similarity == 1.0


def test_scales_to_many_rows_and_a_flooding_miner():
    rng = random.Random(21)
    n_ids = 200
    answers = {f"m{i}": [{"id": str(j % n_ids), "completion": _text(rng, 30)} for j in range(2000)] for i in range(20)}
    # one miner floods one id with 20k near-identical rows (one word changed each), on top of copying m0
    base = _text(rng, 30).split()
    flood = [{"id": "0", "completion": " ".join(base[:-1] + [f"x{k}"])} for k in range(20000)]
    answers["flood"] = flood + _tweak(answers["m0"])
    answers["m1"] += [{"id": "0", "completion": " ".join(base)}]  # m1 shares one bucket with all flood rows
    t = time.perf_counter()
    flags = find_copy_pairs(answers, {"m0": T0})
    elapsed = time.perf_counter() - t
    assert [(f.earlier, f.later) for f in flags] == [("m0", "flood")]
    assert elapsed < 10, elapsed

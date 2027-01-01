import random
import time
from datetime import datetime
from datetime import timedelta

import pytest

from validator.side_tournament import copy_check
from validator.side_tournament import copy_stage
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


# --- Per stage (cascade): small planted sets -----------------------------------------------------------------------


def test_every_stage_has_copy_constants_and_only_maths_checks_rollouts():
    assert set(copy_check.STAGE_COPY) == set(copy_check.stages.Stage)
    assert copy_check.stage_copy_config("maths") == copy_check.stage_copy_config(None)  # the single-stage values
    assert [s.value for s, c in copy_check.STAGE_COPY.items() if c.rollout_check] == ["maths"]
    for stage in ("if", "code"):
        with pytest.raises(ValueError):
            check_against_rollouts({"a": _answers(1)}, {"0": ["x"]}, stage=stage)


def test_if_short_responses_copied_are_caught_and_honest_ones_are_not():
    copied = _answers(1, n=100)
    short = [{"id": r["id"], "completion": " ".join(r["completion"].split()[:14])} for r in copied]  # 14-word responses
    other = [{"id": r["id"], "completion": " ".join(r["completion"].split()[:14])} for r in _answers(2, n=100)]
    answers = {"a": short, "b": _tweak(short), "c": other}
    assert find_copy_pairs(answers, {}) == []  # the single-stage check skips them (MIN_WORDS 20)
    flags = find_copy_pairs(answers, {"a": T0}, stage="if")
    assert [(f.earlier, f.later) for f in flags] == [("a", "b")]


def test_if_repeat_the_request_answers_do_not_look_like_copies():
    rng = random.Random(4)
    prompts = {str(i): _text(rng, 60) for i in range(100)}
    # every honest miner repeats the request first (an IF constraint), then answers in its own words
    answers = {h: [{"id": q, "completion": f"{p} {_text(rng, 5)}"} for q, p in prompts.items()] for h in "abc"}
    assert find_copy_pairs(answers, {}, stage="if", question_texts=prompts) == []
    assert find_copy_pairs(answers, {}, stage="if") != []  # without the question's shingles removed they would


def test_code_honest_solutions_of_easy_problems_are_not_a_copy_and_a_copier_is():
    rng = random.Random(8)
    n = 100
    canonical = {str(i): "n = int(input()) " + _text(rng, 40) for i in range(n)}  # the one natural solution
    honest = {}
    for h, seed in (("a", 10), ("b", 11), ("c", 12)):
        r = random.Random(seed)
        # 40% of the problems are easy: every honest miner writes the same solution; the rest are their own
        honest[h] = [{"id": q, "completion": canonical[q] if int(q) < 40 else _text(r, 60)} for q in canonical]
    assert find_copy_pairs(honest, {}) != []  # the single-stage constants would flag honest code miners
    assert find_copy_pairs(honest, {}, stage="code") == []
    answers = {**honest, "copier": _tweak(honest["b"])}
    flags = find_copy_pairs(answers, {"b": T0, "copier": T0 + timedelta(hours=2)}, stage="code")
    assert [(f.earlier, f.later) for f in flags] == [("b", "copier")]


class _StageStore:
    def __init__(self, monkeypatch):
        self.recorded = []
        self.sent = []

        async def record(tid, stage, results, holds, db):
            self.recorded.append((stage, results, holds))

        async def notify(*a, **k):
            self.sent.append((a, k))

        monkeypatch.setattr(copy_stage, "record_side_answers_copy_check", record)
        monkeypatch.setattr(copy_stage.review, "_notify", notify)


def _entries(*hotkeys, status="clean"):
    return [{"hotkey": h, "code_review": status, "committed_at": T0 + timedelta(hours=i)} for i, h in enumerate(hotkeys)]


def _rows(*hotkeys, **extra):
    return [{"hotkey": h, "scanned_at": T0, **extra} for h in hotkeys]


async def test_stage_copy_check_holds_the_later_copier_and_names_the_round(monkeypatch):
    store = _StageStore(monkeypatch)
    short = [{"id": r["id"], "completion": " ".join(r["completion"].split()[:14])} for r in _answers(1, n=100)]
    files = {"a": short, "b": _tweak(short), "c": _answers(2, n=100)}

    async def load(hotkey):
        return files[hotkey]

    async def rollouts(ids):
        raise AssertionError("no rollouts outside maths")

    holds = await copy_stage.run_stage_copy_check(
        "t1", "if", _entries("a", "b", "c"), _rows("a", "b", "c"), object(), load, rollouts
    )

    assert list(holds) == ["b"] and "near-copies of a" in holds["b"]
    ((stage, results, stored_holds),) = store.recorded
    assert stage == "if" and set(results) == {"a", "b", "c"} and results["b"]["stage"] == "if"
    assert stored_holds == holds
    ((args, kwargs),) = store.sent
    # the hold is on the entry, before round 1 (the code review runs after round 1): no --round in the command
    assert "round_number" not in kwargs and kwargs["when"] == "before round 1" and args[3].startswith("if: copy check")


async def test_stage_copy_check_runs_once_and_skips_unscanned_or_excluded(monkeypatch):
    store = _StageStore(monkeypatch)
    loaded = []

    async def load(hotkey):
        loaded.append(hotkey)
        return _answers(1)

    done = _rows("a", "b", copy_checked_at=T0)
    assert await copy_stage.run_stage_copy_check("t1", "code", _entries("a", "b"), done, object(), load) is None
    entries = _entries("a", "b") + [{"hotkey": "x", "code_review": "accepted"}]
    rows = _rows("a", "x") + [{"hotkey": "b", "scanned_at": None}]
    assert await copy_stage.run_stage_copy_check("t1", "code", entries, rows, object(), load) == {}
    assert loaded == ["a"] and store.recorded[0][0] == "code"


async def test_maths_stage_copy_check_compares_rollouts(monkeypatch):
    store = _StageStore(monkeypatch)
    rng = random.Random(9)
    refs = {str(i): [_text(rng)] for i in range(100)}
    files = {"a": [{"id": q, "completion": t[0]} for q, t in refs.items()], "b": _answers(2, n=100)}

    async def load(hotkey):
        return files[hotkey]

    async def rollouts(ids):
        return iter([refs])

    holds = await copy_stage.run_stage_copy_check("t1", "maths", _entries("a", "b"), _rows("a", "b"), object(), load, rollouts)
    assert list(holds) == ["a"] and "public Affine rollouts" in holds["a"]
    assert store.recorded[0][1]["a"]["rollouts"]["flagged"] is True


def test_compacted_rows_keep_no_text_and_give_the_same_flags():
    """copy_stage.compact_rows keeps only signatures (memory per row is fixed, whatever the completion's length)."""
    a, c = _answers(1), _answers(3)
    answers = {"a": a, "b": _tweak(a), "c": c}
    committed = {"a": T0, "b": T0 + timedelta(hours=1), "c": T0}
    compact = {h: copy_stage.compact_rows(iter(rows), rollout_check=True) for h, rows in answers.items()}
    assert all(set(row) == {"id", "sig", "rollout_sig"} for rows in compact.values() for row in rows)
    assert find_copy_pairs(compact, committed) == find_copy_pairs(answers, committed)
    rng = random.Random(9)
    rollouts = {str(i): [a[i]["completion"], _text(rng)] for i in range(100)}
    assert check_against_rollouts(compact, rollouts) == check_against_rollouts(answers, rollouts)


def test_compacting_a_file_over_the_row_cap_fails():
    with pytest.raises(ValueError, match="over the cap of 5 rows per stage"):
        copy_stage.compact_rows(iter(_answers(1, n=6)), max_rows=5)


# --- Bounds on one row and one file -------------------------------------------------------------------------------------


def test_the_signature_is_the_same_minimum_a_chunk_of_shingles_at_a_time():
    import numpy as np

    rng = random.Random(3)
    text = " ".join(f"w{rng.randint(0, 9999)}" for _ in range(3 * copy_check._SIGNATURE_CHUNK))
    grams = copy_check._shingle_hashes(copy_check.normalise(text))
    assert len(grams) > 2 * copy_check._SIGNATURE_CHUNK
    hashes = np.fromiter(grams, dtype=np.uint64, count=len(grams))
    with np.errstate(over="ignore"):
        whole = (hashes[:, None] * copy_check._A[None, :] + copy_check._B[None, :]).min(axis=0)
    assert (copy_check.signature(text) == whole).all()


def test_a_row_over_the_row_cap_is_refused_before_it_is_signed(monkeypatch, tmp_path):
    import json

    from validator.side_tournament import clean
    from validator.side_tournament import scan

    signed = []
    real = copy_check.signature
    monkeypatch.setattr(copy_check, "signature", lambda text, *a, **k: signed.append(len(text)) or real(text, *a, **k))
    huge = " ".join(f"w{i}" for i in range(clean.MAX_ANSWERS_ROW_CHARS // 6))[: clean.MAX_ANSWERS_ROW_CHARS + 10]
    rows = [{"id": "q1", "completion": " ".join(f"a{i}" for i in range(40))}, {"id": "q2", "completion": huge}]
    with pytest.raises(clean.AnswersFormatError, match="characters of JSON text per row"):
        copy_stage.compact_rows(rows)  # a list: the completion's length is checked before signature
    assert signed == [len(rows[0]["completion"])]
    path = tmp_path / "cleaned.json"
    path.write_text(json.dumps(rows))
    signed.clear()
    with pytest.raises(clean.AnswersFormatError, match="characters of JSON text per row"):
        copy_stage.compact_rows(scan.RowsFile(str(path)))  # a file on disk: refused while it is read
    assert all(n < clean.MAX_ANSWERS_ROW_CHARS for n in signed)


def test_compacting_a_file_stops_at_its_deadline():
    from validator.side_tournament import clean

    rows = [{"id": f"q{i}", "completion": " ".join(f"a{i}x{k}" for k in range(40))} for i in range(50)]
    with pytest.raises(clean.AnswersTooSlow, match="time budget"):
        copy_stage.compact_rows(rows, deadline=time.monotonic() - 1)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure, permanent",
    [(OSError("bucket read failed"), False), (MemoryError(), False), ("huge", True)],
)
async def test_a_file_the_check_cannot_read_raises_for_that_file_only(monkeypatch, failure, permanent):
    from datetime import timezone

    rows = {h: [{"id": f"q{i}", "completion": " ".join(f"{h}{i}x{k}" for k in range(40))} for i in range(5)] for h in "ab"}
    entries = [{"hotkey": h, "committed_at": datetime(2027, 1, 1, tzinfo=timezone.utc)} for h in "ab"]
    stage_rows = [{"hotkey": h, "scanned_at": datetime(2027, 1, 1), "rejected_at": None} for h in "ab"]

    async def load(hotkey):
        if hotkey == "b":
            if failure == "huge":
                return [{"id": "q1", "completion": "x " * 600_000}]
            raise failure
        return rows[hotkey]

    recorded = []

    async def record(*args):
        recorded.append(args)

    monkeypatch.setattr(copy_stage, "record_side_answers_copy_check", record)
    with pytest.raises(copy_stage.CopyFileFailed) as raised:
        await copy_stage.run_stage_copy_check("t", "if", entries, stage_rows, None, load, file_budget_s=60)
    assert raised.value.hotkey == "b" and raised.value.permanent is permanent
    assert not recorded  # nothing is stored as checked while a file is missing from the check

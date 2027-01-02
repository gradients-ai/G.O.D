"""Rules inside the maths and code stages (validator/side_tournament/stage_rules.py): which questions of a split are
ruled, what a ruled row holds, the records_hash, the round's plain / ruled parts, and that every other row and the
train file stay as they were."""

import json
import random

import pytest
from datasets import Dataset

from ops.tools.side_tournament import recompute_pool_draw
from ops.tools.side_tournament import stage_item_rules as sir
from validator.side_tournament import stage_rules
from validator.side_tournament import stages
from validator.side_tournament.round_test_set import SideRoundTestSetError
from validator.side_tournament.round_test_set import side_round_split


SEED = "maths-pool-seed"


def _rows(n=500, prefix="q", as_text=True):
    out = []
    for i in range(n):
        extra = {"task_id": f"{prefix}{i:03d}", "answer": str(i)}
        out.append((f"{prefix}{i:03d}", f"What is {i} + 0?", json.dumps(extra) if as_text else extra))
    return out


def test_a_fifth_of_a_500_split_is_ruled_and_the_rest_is_unchanged():
    rows = _rows()
    out, drawn = stage_rules.rule_rows("maths", SEED, "r2", rows)
    assert len(drawn.ruled_ids) == 100 and stage_rules.ruled_count(500, 0.2) == 100
    assert drawn.ruled_ids == stage_rules.ruled_ids(SEED, "r2", [qid for qid, _, _ in rows], 0.2)
    for (qid, prompt, extra), (new_prompt, new_extra) in zip(rows, out):
        assert isinstance(new_extra, str)  # JSON text stays text
        if qid not in drawn.ruled_ids:
            assert (new_prompt, new_extra) == (prompt, extra)  # a plain row is the row, byte for byte
            continue
        parsed = json.loads(new_extra)
        assert new_prompt.startswith(prompt.rstrip() + "\n\n") and parsed["stem"] == prompt and parsed["ruled"] is True
        assert parsed["answer"] == json.loads(extra)["answer"] and parsed["answer_only"] == sir.STAGE_ANSWER_ONLY
        assert parsed["tail"] == (qid in drawn.tail_ids) == stage_rules.tail_of("maths", SEED, qid)
    assert drawn.record() == {"split": "r2", "ruled_n": 100, "records_hash": drawn.records_hash,
                              "ruled_ids": sorted(drawn.ruled_ids)}  # fmt: skip


def test_the_draw_depends_on_the_seed_and_the_split_alone_not_on_the_row_order():
    rows = _rows()
    out, drawn = stage_rules.rule_rows("maths", SEED, "r2", rows)
    shuffled = rows[:]
    random.Random(1).shuffle(shuffled)
    out2, drawn2 = stage_rules.rule_rows("maths", SEED, "r2", shuffled)
    assert drawn2 == drawn and drawn2.records_hash == drawn.records_hash
    assert dict(zip([r[0] for r in shuffled], out2)) == dict(zip([r[0] for r in rows], out))
    _, other_split = stage_rules.rule_rows("maths", SEED, "gate_final", rows)
    _, other_seed = stage_rules.rule_rows("maths", "another-seed", "r2", rows)
    assert other_split.ruled_ids != drawn.ruled_ids and other_seed.ruled_ids != drawn.ruled_ids
    assert other_seed.records_hash != drawn.records_hash
    # an item's rules follow its id and the seed: the same question ruled in two draws gets the same rules
    _, one = stage_rules.rule_rows("maths", SEED, "r2", rows[:250])
    both = one.ruled_ids & drawn.ruled_ids
    entries = {e["id"]: e for e in drawn.entries}
    assert both and all(e == entries[e["id"]] for e in one.entries if e["id"] in both)


def test_a_dict_extra_stays_a_dict_and_a_code_row_starts_with_its_one_block_rule():
    rows = [(qid, prompt, {"task_id": qid, "tests": [{"input": "1", "output": "1"}]}) for qid, prompt, _ in _rows(50, "c")]
    out, drawn = stage_rules.rule_rows("code", SEED, "final", rows)
    assert len(drawn.ruled_ids) == 10
    for (qid, _, _), (prompt, extra) in zip(rows, out):
        assert isinstance(extra, dict)
        if qid in drawn.ruled_ids:
            assert extra["instruction_ids"][0] == "own:single_code_block" and sir.CODE_BLOCK_SENTENCE in prompt
            assert extra["tests"] == [{"input": "1", "output": "1"}]


def test_only_the_cascade_splits_of_maths_and_code_take_rules():
    assert stage_rules.ruled_splits("maths") == {"r2", "gate_final"}
    assert stage_rules.ruled_splits("code") == {"final"}
    assert stage_rules.ruled_splits("if") == frozenset()
    rows = _rows(20)
    for stage, split in (("maths", "r1"), ("maths", "spare"), ("if", "r1")):
        out, drawn = stage_rules.rule_rows(stage, SEED, split, rows)
        assert out == [(p, e) for _, p, e in rows] and drawn.ruled_ids == frozenset() and drawn.records_hash is None
    with pytest.raises(stage_rules.StageRulesError, match="no seed"):
        stage_rules.rule_rows("maths", None, "r2", rows)
    with pytest.raises(stage_rules.StageRulesError, match="repeats"):
        stage_rules.rule_rows("maths", SEED, "r2", rows + rows[:1])


def test_records_hash_is_the_sorted_canonical_json_of_the_ruled_entries():
    entries = [{"id": "b", "instruction_ids": ["x"], "kwargs": [{}]}, {"id": "a", "instruction_ids": ["y"], "kwargs": [{"n": 1}]}]
    assert stage_rules.records_hash(entries) == stage_rules.records_hash(entries[::-1])
    assert stage_rules.records_hash(entries) != stage_rules.records_hash(entries[:1])


def test_pool_seed_reads_the_stages_one_seed():
    pool = [{"stage": "maths", "seed": "s1"}, {"stage": "maths", "seed": "s1"}, {"stage": "if", "seed": "s2"}]
    assert stage_rules.pool_seed(pool, "maths") == "s1" and stage_rules.pool_seed(pool, "code") is None
    with pytest.raises(stage_rules.StageRulesError, match="2 seeds"):
        stage_rules.pool_seed(pool + [{"stage": "maths", "seed": "s3"}], "maths")


def test_split_parts_are_the_plain_ruled_and_tail_means_in_plan_order():
    parts = stage_rules.split_parts(["a", "b", "c", "d"], [1.0, 0.5, 0.0, 1.0], {"b", "c"}, {"c"})
    assert parts == {"plain_mean": 1.0, "plain_n": 2, "ruled_mean": 0.25, "ruled_n": 2, "tail_mean": 0.0, "tail_n": 1}
    assert stage_rules.split_parts(["a"], [1.0], set())["ruled_mean"] is None
    with pytest.raises(ValueError):
        stage_rules.split_parts(["a"], [1.0, 0.0], set())


# ---- the round's test split


def _questions(n=30) -> Dataset:
    rows = [{"prompt": f"What is {i} + 0?", "extra": json.dumps({"task_id": f"q{i:03d}", "answer": str(i)}),
             "rollouts": None, "sft": None} for i in range(n)]  # fmt: skip
    return Dataset.from_list(rows)


def _pool(r2=range(20), seed=SEED) -> list[dict]:
    return [{"question_id": f"q{i:03d}", "split": "r2", "build_id": 1, "stage": "maths", "seed": seed} for i in r2]


def test_the_round_2_test_split_carries_its_ruled_share_and_the_train_file_none():
    train, test = side_round_split(_questions(), 2, _pool(), 1, stage="maths")
    extras = [json.loads(e) for e in test["extra"]]
    ruled = [e for e in extras if e.get("ruled")]
    assert len(extras) == 20 and len(ruled) == 4  # round(0.2 x 20)
    rows = [(e["task_id"], f"What is {int(e['task_id'][1:])} + 0?", json.dumps({"task_id": e["task_id"], "answer": e["answer"]}))
            for e in extras]  # fmt: skip
    expected, drawn = stage_rules.rule_rows("maths", SEED, "r2", rows)
    assert list(zip(test["prompt"], test["extra"])) == expected and {e["task_id"] for e in ruled} == drawn.ruled_ids
    assert not any("ruled" in json.loads(e) for e in train["extra"]) and len(train) == 10
    with pytest.raises(SideRoundTestSetError, match="no seed"):
        side_round_split(_questions(), 2, _pool(seed=None), 1, stage="maths")


def test_the_published_seed_recomputes_the_ruled_ids_and_records_hash():
    rows = _rows(40)
    _, drawn = stage_rules.rule_rows("maths", SEED, "r2", rows)
    questions = [(prompt, extra) for _, prompt, extra in rows]
    again = recompute_pool_draw.stage_rules_draw("maths", SEED, {"r2": [r[0] for r in rows], "r1": ["q000"]}, questions)
    assert set(again) == {"r2"}
    assert again["r2"]["ruled_ids"] == sorted(drawn.ruled_ids) and again["r2"]["records_hash"] == drawn.records_hash
    assert recompute_pool_draw.stage_rules_draw("if", SEED, {"r1": ["x"]}, []) == {}


# ---- the round record's parts


class _Db:
    pass


async def test_round_test_parts_read_the_split_draw_and_the_eval_plan(monkeypatch):
    import validator.db.sql.side_tournament as side_sql

    stage_rules._DRAWS.clear()
    drawn = stage_rules.RuledSplit("maths", "r2", frozenset({"b"}), frozenset(), "h")
    calls = []

    async def split_draw(tid, stage, split, db):
        calls.append((tid, stage, split))
        return drawn

    async def eval_sets(tid, round_number, db):
        return [{"question_ids": ["a", "b"]}, {"question_ids": ["c"]}]

    monkeypatch.setattr(stage_rules, "split_draw", split_draw)
    monkeypatch.setattr(side_sql, "get_side_eval_sets", eval_sets)
    parts = await stage_rules.round_test_parts("t1", 2, {"hk": [1.0, 0.5, 0.0]}, _Db())
    assert parts == {"hk": {"plain_mean": 0.5, "plain_n": 2, "ruled_mean": 0.5, "ruled_n": 1, "tail_mean": None,
                            "tail_n": 0, "records_hash": "h", "split": "r2"}}  # fmt: skip
    await stage_rules.round_test_parts("t1", 2, {"hk": [1.0, 0.5, 0.0]}, _Db())
    assert calls == [("t1", stages.Stage.MATHS, "r2")]  # the draw is read once per tournament and split
    assert await stage_rules.round_test_parts("t1", 1, {"hk": [1.0]}, _Db()) is None  # the IF round has no rules
    # information only: an error is logged and gives no parts
    assert await stage_rules.logged_round_test_parts("t1", 2, {"hk": [1.0]}, _Db()) is None
    stage_rules._DRAWS.clear()
